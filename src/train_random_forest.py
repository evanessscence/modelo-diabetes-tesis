"""Entrena y evalúa Random Forest usando solo el 80 % de entrenamiento.

Comparte la partición, el preprocesamiento y la validación de SVM. El 20 % de
prueba final permanece reservado para la evaluación posterior a la selección.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
from pathlib import Path

import joblib
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline

from src.candidates import file_sha256
from src.data_loader import PROJECT_ROOT
from src.dataset_config import DATASETS, DEFAULT_DATASET, DatasetSpec
from src.evaluation import (
    evaluate_multiclass,
    make_stratified_cv,
    out_of_fold_predictions,
    roc_curve_rows,
    write_confusion_csv,
    write_roc_csv,
)
from src.preprocessing import build_svm_preprocessor
from src.split_data import load_training_partition


CV_FOLDS = 5
PRIMARY_METRIC = "f1_macro"
PARAMETER_GRID = {
    "classifier__n_estimators": (100, 200),
    "classifier__max_depth": (None, 16),
    "classifier__min_samples_split": (2, 8),
    "classifier__min_samples_leaf": (1, 4),
}


def _implementation_hash() -> str:
    """Resume el código que determina partición, pipeline y métricas."""

    digest = hashlib.sha256()
    for filename in (
        "dataset_config.py",
        "split_data.py",
        "preprocessing.py",
        "evaluation.py",
        "train_random_forest.py",
    ):
        source = Path(__file__).with_name(filename)
        digest.update(filename.encode("utf-8"))
        digest.update(source.read_bytes())
    return digest.hexdigest()


def _run_id(source_hash: str, training_hash: str, code_hash: str, random_state: int) -> str:
    """Identifica la configuración y los datos del experimento."""

    configuration = {
        "algoritmo": "RandomForestClassifier",
        "class_weight": "balanced_subsample",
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
    return f"random_forest_{source_hash[:8]}_{config_hash}"


def train_random_forest(
    project_root: Path = PROJECT_ROOT, dataset: str | DatasetSpec = DEFAULT_DATASET
) -> dict[str, object]:
    """Ajusta el bosque y reporta validación sin consultar la prueba final."""

    partition = load_training_partition(project_root, dataset, min_rows_per_class=CV_FOLDS)
    spec, split_metadata = partition.dataset, partition.split_metadata
    random_state = int(split_metadata["semilla"])
    predictors, target = partition.predictors, partition.target

    # El mismo preprocesamiento de SVM mantiene comparable la entrada. Se ajusta
    # dentro de cada pliegue; el bosque no necesita la escala para dividir.
    pipeline = Pipeline(
        steps=[
            ("preprocessing", build_svm_preprocessor(spec)),
            (
                "classifier",
                RandomForestClassifier(
                    class_weight="balanced_subsample",
                    random_state=random_state,
                    n_jobs=1,
                ),
            ),
        ]
    )
    search = GridSearchCV(
        estimator=pipeline,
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
    predicted, probabilities, _ = out_of_fold_predictions(
        search.best_estimator_,
        predictors,
        target,
        classes,
        make_stratified_cv(random_state=random_state, n_splits=CV_FOLDS),
    )
    metrics = evaluate_multiclass(target.to_numpy(), predicted, probabilities, classes)
    curves = roc_curve_rows(target.to_numpy(), probabilities, classes)

    training_hash = split_metadata["sha256_artefactos"][spec.train_path.as_posix()]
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
            "param_classifier__n_estimators",
            "param_classifier__max_depth",
            "param_classifier__min_samples_split",
            "param_classifier__min_samples_leaf",
            "mean_test_f1_macro",
            "std_test_f1_macro",
            "mean_test_balanced_accuracy",
            "rank_test_f1_macro",
        ]
    ]
    grid_results.to_csv(results_path, sep=";", index=False, encoding="utf-8")
    metrics_path.write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    write_confusion_csv(confusion_path, classes, metrics["matriz_confusion"])
    write_roc_csv(roc_path, curves)
    joblib.dump(search.best_estimator_, model_path, compress=3)

    metadata: dict[str, object] = {
        "id_experimento": run_id,
        "algoritmo": "RandomForestClassifier",
        "estado": "candidato",
        "modelo": model_path.relative_to(project_root).as_posix(),
        "sha256_modelo": file_sha256(model_path),
        "conjunto_datos": spec.name,
        "origen": spec.source_path.as_posix(),
        "variable_objetivo": spec.target_column,
        "predictores": list(spec.predictor_columns),
        "variables_excluidas": list(spec.excluded_predictors),
        "sha256_conjunto_elegible": split_metadata["sha256_origen"],
        "sha256_entrenamiento": training_hash,
        "sha256_implementacion": code_hash,
        "semilla": random_state,
        "filas_entrenamiento": len(partition.frame),
        "conteos_clase_entrenamiento": partition.class_counts,
        "pliegues_validacion": CV_FOLDS,
        "metrica_seleccion": PRIMARY_METRIC,
        "mejores_parametros": search.best_params_,
        "mejor_f1_macro_cv": float(search.best_score_),
        "probabilidades": (
            "Frecuencias de clase de RandomForestClassifier; no calibradas. "
            "Brier y ROC/AUC se reportan para describirlas, no para afirmar "
            "calibración clínica."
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
    parser = argparse.ArgumentParser(
        description="Entrena Random Forest sin consultar el conjunto de prueba"
    )
    parser.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--dataset", choices=sorted(DATASETS), default=DEFAULT_DATASET)
    args = parser.parse_args()
    metadata = train_random_forest(args.project_root, args.dataset)
    print(json.dumps(metadata, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
