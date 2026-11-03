"""Entrena y evalúa SVM usando únicamente el 80 % de entrenamiento.

El 20 % de prueba final permanece reservado para la comparación posterior de
KNN, SVM y Random Forest. Las métricas aquí provienen de validación cruzada.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

from src.data_loader import CATEGORIES, PROJECT_ROOT
from src.evaluation import evaluate_multiclass, make_stratified_cv, roc_curve_rows
from src.preprocessing import build_svm_preprocessor, select_predictors
from src.split_data import TRAIN_PATH, create_data_split


CV_FOLDS = 5
CALIBRATION_FOLDS = 3
PARAMETER_GRID = {
    "estimator__classifier__C": (0.1, 1.0, 10.0),
    "estimator__classifier__class_weight": (None, "balanced"),
}
PRIMARY_METRIC = "f1_macro"


def _implementation_hash() -> str:
    """Resume el código que determina la partición, el pipeline y las métricas."""

    digest = hashlib.sha256()
    for filename in ("split_data.py", "preprocessing.py", "evaluation.py", "train_svm.py"):
        source = Path(__file__).with_name(filename)
        digest.update(filename.encode("utf-8"))
        digest.update(source.read_bytes())
    return digest.hexdigest()


def _run_id(source_hash: str, training_hash: str, code_hash: str, random_state: int) -> str:
    """Identifica una configuración para conservar sus resultados experimentales."""

    configuration = {
        "algoritmo": "SVC",
        "kernel": "rbf",
        "gamma": "scale",
        "calibration": "sigmoid",
        "calibration_folds": CALIBRATION_FOLDS,
        "cv_folds": CV_FOLDS,
        "primary_metric": PRIMARY_METRIC,
        "parameter_grid": PARAMETER_GRID,
        "random_state": random_state,
        "source_hash": source_hash,
        "training_hash": training_hash,
        "implementation_hash": code_hash,
        "sklearn_version": sklearn.__version__,
    }
    config_hash = hashlib.sha256(
        json.dumps(configuration, sort_keys=True).encode("utf-8")
    ).hexdigest()[:8]
    return f"svm_{source_hash[:8]}_{config_hash}"


def _out_of_fold_predictions(
    pipeline: CalibratedClassifierCV,
    predictors: pd.DataFrame,
    target: pd.Series,
    classes: list[str],
    random_state: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Predice cada fila desde un modelo ajustado en los otros pliegues."""

    predicted = np.empty(len(target), dtype=object)
    probabilities = np.empty((len(target), len(classes)), dtype=float)
    covered = np.zeros(len(target), dtype=bool)
    cv = make_stratified_cv(random_state=random_state, n_splits=CV_FOLDS)
    for train_indices, validation_indices in cv.split(predictors, target):
        fold_model = clone(pipeline)
        fold_model.fit(predictors.iloc[train_indices], target.iloc[train_indices])
        if list(fold_model.classes_) != classes:
            raise RuntimeError("Las clases cambiaron entre pliegues de validación")
        predicted[validation_indices] = fold_model.predict(predictors.iloc[validation_indices])
        probabilities[validation_indices] = fold_model.predict_proba(
            predictors.iloc[validation_indices]
        )
        covered[validation_indices] = True
    if not covered.all():
        raise RuntimeError("La validación cruzada dejó observaciones sin evaluar")
    return predicted, probabilities


def _write_confusion(path: Path, classes: list[str], matrix: list[list[int]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as target:
        writer = csv.writer(target, delimiter=";")
        writer.writerow(["clase_real"] + [f"predicho_{category}" for category in classes])
        for category, counts in zip(classes, matrix, strict=True):
            writer.writerow([category] + counts)


def _write_roc(path: Path, rows: list[dict[str, object]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as target:
        writer = csv.DictWriter(
            target,
            fieldnames=("categoria", "fpr", "tpr", "umbral"),
            delimiter=";",
        )
        writer.writeheader()
        writer.writerows(rows)


def train_svm(project_root: Path = PROJECT_ROOT) -> dict[str, object]:
    """Ajusta SVM, conserva el pipeline y reporta validación dentro del 80 %."""

    split_metadata = create_data_split(project_root)
    random_state = int(split_metadata["semilla"])
    training = pd.read_csv(
        project_root / TRAIN_PATH,
        sep=";",
        encoding="utf-8",
        dtype={"seqn": "string", "categoria_riesgo": "string", "sexo": "string"},
    )
    if len(training) != split_metadata["entrenamiento"]:
        raise ValueError("El conjunto de entrenamiento no coincide con el manifiesto")
    predictors = select_predictors(training)
    target = training["categoria_riesgo"].astype(str)
    counts = Counter(target)
    if set(counts) != set(CATEGORIES) or min(counts.values()) < CV_FOLDS:
        raise ValueError("Se requieren las tres clases y al menos cinco filas por clase")

    base_pipeline = Pipeline(
        steps=[
            ("preprocessing", build_svm_preprocessor()),
            (
                "classifier",
                SVC(kernel="rbf", gamma="scale"),
            ),
        ]
    )
    calibrated_pipeline = CalibratedClassifierCV(
        estimator=base_pipeline,
        method="sigmoid",
        cv=make_stratified_cv(random_state=random_state, n_splits=CALIBRATION_FOLDS),
        ensemble=False,
    )
    search = GridSearchCV(
        estimator=calibrated_pipeline,
        param_grid=PARAMETER_GRID,
        scoring={PRIMARY_METRIC: PRIMARY_METRIC, "balanced_accuracy": "balanced_accuracy"},
        refit=PRIMARY_METRIC,
        cv=make_stratified_cv(random_state=random_state, n_splits=CV_FOLDS),
        n_jobs=1,
        error_score="raise",
        return_train_score=False,
    )
    search.fit(predictors, target)

    classes = list(search.best_estimator_.classes_)
    predicted, probabilities = _out_of_fold_predictions(
        search.best_estimator_, predictors, target, classes, random_state
    )
    metrics = evaluate_multiclass(target.to_numpy(), predicted, probabilities, classes)
    curves = roc_curve_rows(target.to_numpy(), probabilities, classes)

    training_hash = split_metadata["sha256_artefactos"][TRAIN_PATH.as_posix()]
    code_hash = _implementation_hash()
    run_id = _run_id(split_metadata["sha256_origen"], training_hash, code_hash, random_state)
    metrics_dir = project_root / "results/metrics"
    candidates_dir = project_root / "models/candidates"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    candidates_dir.mkdir(parents=True, exist_ok=True)
    results_path = metrics_dir / f"{run_id}_grid.csv"
    metrics_path = metrics_dir / f"{run_id}_validation.json"
    confusion_path = metrics_dir / f"{run_id}_confusion.csv"
    roc_path = metrics_dir / f"{run_id}_roc.csv"
    model_path = candidates_dir / f"{run_id}.joblib"
    model_metadata_path = candidates_dir / f"{run_id}_metadata.json"

    grid_results = pd.DataFrame(search.cv_results_)[
        [
            "param_estimator__classifier__C",
            "param_estimator__classifier__class_weight",
            "mean_test_f1_macro",
            "std_test_f1_macro",
            "mean_test_balanced_accuracy",
            "rank_test_f1_macro",
        ]
    ]
    grid_results.to_csv(results_path, sep=";", index=False, encoding="utf-8")
    metrics_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    _write_confusion(confusion_path, classes, metrics["matriz_confusion"])
    _write_roc(roc_path, curves)
    joblib.dump(search.best_estimator_, model_path)

    metadata: dict[str, object] = {
        "id_experimento": run_id,
        "algoritmo": "SVC",
        "estado": "candidato",
        "modelo": model_path.relative_to(project_root).as_posix(),
        "sha256_conjunto_elegible": split_metadata["sha256_origen"],
        "sha256_entrenamiento": training_hash,
        "sha256_implementacion": code_hash,
        "semilla": random_state,
        "filas_entrenamiento": len(training),
        "conteos_clase_entrenamiento": dict(counts),
        "pliegues_validacion": CV_FOLDS,
        "pliegues_calibracion": CALIBRATION_FOLDS,
        "metrica_seleccion": PRIMARY_METRIC,
        "mejores_parametros": search.best_params_,
        "mejor_f1_macro_cv": float(search.best_score_),
        "probabilidades": (
            "CalibratedClassifierCV con método sigmoid y pliegues internos "
            "solo del entrenamiento; ensemble=False"
        ),
        "evaluacion": (
            "Predicciones fuera de pliegue con parámetros elegidos sobre el mismo 80 %. "
            "Pueden ser optimistas; no constituyen evaluación final."
        ),
        "conjunto_prueba_evaluado": False,
        "resultados": {
            "busqueda_cv": results_path.relative_to(project_root).as_posix(),
            "metricas_validacion": metrics_path.relative_to(project_root).as_posix(),
            "matriz_confusion": confusion_path.relative_to(project_root).as_posix(),
            "curvas_roc": roc_path.relative_to(project_root).as_posix(),
        },
        "versiones": {
            "python": platform.python_version(),
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
        },
    }
    model_metadata_path.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description="Entrena SVM sin consultar el conjunto de prueba")
    parser.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    args = parser.parse_args()
    metadata = train_svm(args.project_root)
    print(json.dumps(metadata, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
