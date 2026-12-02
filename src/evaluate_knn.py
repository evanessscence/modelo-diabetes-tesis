"""Calcula la validación de KNN sobre el 80 % de entrenamiento."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from src.candidates import file_sha256, find_candidate_metadata, load_verified_model
from src.data_loader import CATEGORIES, PROJECT_ROOT
from src.dataset_config import DATASETS, DEFAULT_DATASET, DatasetSpec, get_dataset
from src.evaluation import (
    evaluate_multiclass,
    make_stratified_cv,
    out_of_fold_predictions,
    roc_curve_rows,
    write_confusion_csv,
    write_roc_csv,
)
from src.split_data import load_training_partition


def evaluate_knn(
    root: Path = PROJECT_ROOT,
    metadata_file: Path | None = None,
    dataset: str | DatasetSpec = DEFAULT_DATASET,
) -> dict:
    """Guarda métricas fuera de pliegue sin usar la prueba final."""

    spec = get_dataset(dataset)
    metadata_path = find_candidate_metadata(root, "knn", spec, metadata_file)
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if metadata.get("conjunto_datos", spec.name) != spec.name:
        raise ValueError("Los metadatos KNN corresponden a otro conjunto de datos")
    model = load_verified_model(root, metadata, "knn")

    partition = load_training_partition(root, spec)
    if file_sha256(root / spec.train_path) != metadata["sha256_entrenamiento"]:
        raise ValueError("El conjunto de entrenamiento cambió")
    classes = list(model.classes_)
    if (
        len(partition.frame) != metadata["filas_entrenamiento"]
        or partition.class_counts != metadata["conteos_clase_entrenamiento"]
        or set(classes) != set(CATEGORIES)
    ):
        raise ValueError("Los datos no coinciden con los metadatos KNN")

    cv = make_stratified_cv(metadata["semilla"], metadata["pliegues_validacion"])
    predicted, probabilities, fold_scores = out_of_fold_predictions(
        model, partition.predictors, partition.target, classes, cv
    )

    truth = partition.target.to_numpy()
    metrics = evaluate_multiclass(truth, predicted, probabilities, classes)
    curves = roc_curve_rows(truth, probabilities, classes)
    result_dir = root / "results/metrics"
    result_dir.mkdir(parents=True, exist_ok=True)
    run_id = metadata["id_experimento"]
    metrics_path = result_dir / f"{run_id}_validation.json"
    confusion_path = result_dir / f"{run_id}_confusion.csv"
    roc_path = result_dir / f"{run_id}_roc.csv"
    metrics_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    write_confusion_csv(confusion_path, classes, metrics["matriz_confusion"])
    write_roc_csv(roc_path, curves)

    metadata["mejor_f1_macro_cv"] = float(np.mean(fold_scores))
    metadata["probabilidades"] = "KNeighborsClassifier.predict_proba; sin calibración"
    metadata["evaluacion"] = (
        "Predicciones fuera de pliegue con parámetros elegidos sobre el mismo 80 %. "
        "Pueden ser optimistas; no constituyen evaluación final."
    )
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
    parser.add_argument("--dataset", choices=sorted(DATASETS), default=DEFAULT_DATASET)
    parser.add_argument("--metadata", type=Path)
    args = parser.parse_args()
    result = evaluate_knn(args.project_root, args.metadata, args.dataset)
    print(f"Métricas guardadas: {result['resultados']['metricas_validacion']}")


if __name__ == "__main__":
    main()
