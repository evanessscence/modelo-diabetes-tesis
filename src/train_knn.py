"""Entrena KNN con el conjunto compartido, sin evaluar el modelo.

La validación fuera de pliegue se calcula después con ``src.evaluate_knn``.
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
from sklearn.model_selection import GridSearchCV
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline

from src.candidates import file_sha256
from src.data_loader import PROJECT_ROOT
from src.dataset_config import DATASETS, DEFAULT_DATASET, DatasetSpec
from src.evaluation import make_stratified_cv
from src.preprocessing import build_svm_preprocessor as build_scaled_preprocessor
from src.split_data import load_training_partition


CV_FOLDS = 5
PARAMETER_GRID = {
    "classifier__n_neighbors": (3, 7, 15),
    "classifier__weights": ("uniform", "distance"),
    "classifier__metric": ("euclidean", "manhattan"),
}


def _code_hash() -> str:
    digest = hashlib.sha256()
    for name in (
        "dataset_config.py",
        "split_data.py",
        "preprocessing.py",
        "evaluation.py",
        "train_knn.py",
    ):
        digest.update(name.encode("utf-8"))
        digest.update(Path(__file__).with_name(name).read_bytes())
    return digest.hexdigest()


def train_knn(
    project_root: Path = PROJECT_ROOT, dataset: str | DatasetSpec = DEFAULT_DATASET
) -> dict[str, object]:
    """Ajusta y guarda el pipeline; la prueba final permanece reservada."""

    partition = load_training_partition(project_root, dataset, min_rows_per_class=CV_FOLDS)
    spec, split = partition.dataset, partition.split_metadata
    seed = int(split["semilla"])

    pipeline = Pipeline(
        [
            ("preprocessing", build_scaled_preprocessor(spec)),
            ("classifier", KNeighborsClassifier(n_jobs=1)),
        ]
    )
    search = GridSearchCV(
        pipeline,
        PARAMETER_GRID,
        scoring="f1_macro",
        cv=make_stratified_cv(random_state=seed, n_splits=CV_FOLDS),
        refit=True,
        n_jobs=1,
        error_score="raise",
        return_train_score=False,
    )
    search.fit(partition.predictors, partition.target)

    training_hash = split["sha256_artefactos"][spec.train_path.as_posix()]
    code_hash = _code_hash()
    configuration = {
        "grid": PARAMETER_GRID,
        "seed": seed,
        "source_hash": split["sha256_origen"],
        "training_hash": training_hash,
        "code_hash": code_hash,
        "sklearn": sklearn.__version__,
    }
    config_hash = hashlib.sha256(
        json.dumps(configuration, sort_keys=True).encode("utf-8")
    ).hexdigest()[:8]
    run_id = f"knn_{split['sha256_origen'][:8]}_{config_hash}"
    candidates = project_root / "models/candidates"
    candidates.mkdir(parents=True, exist_ok=True)
    model_path = candidates / f"{run_id}.joblib"
    joblib.dump(search.best_estimator_, model_path, compress=3)

    metadata: dict[str, object] = {
        "id_experimento": run_id,
        "algoritmo": "KNeighborsClassifier",
        "estado": "candidato",
        "modelo": model_path.relative_to(project_root).as_posix(),
        "sha256_modelo": file_sha256(model_path),
        "conjunto_datos": spec.name,
        "origen": spec.source_path.as_posix(),
        "variable_objetivo": spec.target_column,
        "predictores": list(spec.predictor_columns),
        "variables_excluidas": list(spec.excluded_predictors),
        "sha256_conjunto_elegible": split["sha256_origen"],
        "sha256_entrenamiento": training_hash,
        "sha256_implementacion": code_hash,
        "semilla": seed,
        "filas_entrenamiento": len(partition.frame),
        "conteos_clase_entrenamiento": partition.class_counts,
        "pliegues_validacion": CV_FOLDS,
        "metrica_seleccion": "f1_macro",
        "mejores_parametros": search.best_params_,
        "evaluacion_realizada": False,
        "conjunto_prueba_evaluado": False,
        "versiones": {
            "python": platform.python_version(),
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
        },
    }
    (candidates / f"{run_id}_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description="Entrena y guarda KNN sin evaluarlo")
    parser.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--dataset", choices=sorted(DATASETS), default=DEFAULT_DATASET)
    args = parser.parse_args()
    metadata = train_knn(args.project_root, args.dataset)
    print(f"Modelo guardado: {metadata['modelo']}")
    print(f"Hiperparámetros: {metadata['mejores_parametros']}")


if __name__ == "__main__":
    main()
