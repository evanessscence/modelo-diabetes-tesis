"""Calcula la validación de KNN sobre el 80 % de entrenamiento."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import f1_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline

from src.data_loader import CATEGORIES, PROJECT_ROOT
from src.evaluation import evaluate_multiclass, make_stratified_cv, roc_curve_rows
from src.preprocessing import select_predictors
from src.split_data import TRAIN_PATH


def _hash(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def evaluate_knn(root: Path = PROJECT_ROOT, metadata_file: Path | None = None) -> dict:
    """Guarda métricas fuera de pliegue sin usar la prueba final."""

    if metadata_file is None:
        available = sorted((root / "models/candidates").glob("knn_*_metadata.json"))
        if len(available) != 1:
            raise ValueError("Indique --metadata: hay cero o varios candidatos KNN")
        metadata_path = available[0]
    else:
        metadata_path = root / metadata_file
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if metadata.get("algoritmo") != "KNeighborsClassifier":
        raise ValueError("Los metadatos no corresponden a KNN")
    model_path = root / metadata["modelo"]
    if _hash(model_path) != metadata["sha256_modelo"]:
        raise ValueError("El modelo KNN cambió desde su entrenamiento")
    training_path = root / TRAIN_PATH
    if _hash(training_path) != metadata["sha256_entrenamiento"]:
        raise ValueError("El conjunto de entrenamiento cambió")

    model = joblib.load(model_path)
    if not isinstance(model, Pipeline) or not isinstance(
        model.named_steps.get("classifier"), KNeighborsClassifier
    ):
        raise ValueError("El artefacto no contiene un pipeline KNN")
    training = pd.read_csv(
        training_path,
        sep=";",
        encoding="utf-8",
        dtype={"seqn": "string", "categoria_riesgo": "string", "sexo": "string"},
    )
    predictors = select_predictors(training)
    target = training["categoria_riesgo"].astype(str)
    classes = list(model.classes_)
    if (
        len(training) != metadata["filas_entrenamiento"]
        or dict(Counter(target)) != metadata["conteos_clase_entrenamiento"]
        or set(classes) != set(CATEGORIES)
    ):
        raise ValueError("Los datos no coinciden con los metadatos KNN")

    predicted = np.empty(len(target), dtype=object)
    probabilities = np.empty((len(target), len(classes)), dtype=float)
    covered = np.zeros(len(target), dtype=bool)
    fold_scores = []
    cv = make_stratified_cv(metadata["semilla"], metadata["pliegues_validacion"])
    for train_index, validation_index in cv.split(predictors, target):
        fold_model = clone(model)
        fold_model.fit(predictors.iloc[train_index], target.iloc[train_index])
        if list(fold_model.classes_) != classes:
            raise ValueError("Las clases cambiaron entre pliegues")
        fold_predictions = fold_model.predict(predictors.iloc[validation_index])
        predicted[validation_index] = fold_predictions
        probabilities[validation_index] = fold_model.predict_proba(
            predictors.iloc[validation_index]
        )
        fold_scores.append(f1_score(target.iloc[validation_index], fold_predictions, average="macro"))
        covered[validation_index] = True
    if not covered.all():
        raise RuntimeError("Quedaron filas sin predicción fuera de pliegue")

    truth = target.to_numpy()
    metrics = evaluate_multiclass(truth, predicted, probabilities, classes)
    curves = roc_curve_rows(truth, probabilities, classes)
    result_dir = root / "results/metrics"
    result_dir.mkdir(parents=True, exist_ok=True)
    run_id = metadata["id_experimento"]
    metrics_path = result_dir / f"{run_id}_validation.json"
    confusion_path = result_dir / f"{run_id}_confusion.csv"
    roc_path = result_dir / f"{run_id}_roc.csv"
    metrics_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with confusion_path.open("w", encoding="utf-8", newline="") as target_file:
        writer = csv.writer(target_file, delimiter=";")
        writer.writerow(["clase_real"] + [f"predicho_{item}" for item in classes])
        for item, counts in zip(classes, metrics["matriz_confusion"], strict=True):
            writer.writerow([item] + counts)
    with roc_path.open("w", encoding="utf-8", newline="") as target_file:
        writer = csv.DictWriter(
            target_file, fieldnames=("categoria", "fpr", "tpr", "umbral"), delimiter=";"
        )
        writer.writeheader()
        writer.writerows(curves)

    metadata["mejor_f1_macro_cv"] = float(np.mean(fold_scores))
    metadata["probabilidades"] = "KNeighborsClassifier.predict_proba; sin calibración"
    metadata["evaluacion_realizada"] = True
    metadata["resultados"] = {
        "metricas_validacion": metrics_path.relative_to(root).as_posix(),
        "matriz_confusion": confusion_path.relative_to(root).as_posix(),
        "curvas_roc": roc_path.relative_to(root).as_posix(),
    }
    metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description="Evalúa KNN sin consultar la prueba final")
    parser.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--metadata", type=Path)
    args = parser.parse_args()
    result = evaluate_knn(args.project_root, args.metadata)
    print(f"Métricas guardadas: {result['resultados']['metricas_validacion']}")


if __name__ == "__main__":
    main()
