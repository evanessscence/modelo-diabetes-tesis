"""Procedimiento común de entrenamiento de la versión 2.

Cada algoritmo define su pipeline y su rejilla en su propio archivo
(``train_knn_v2.py``, ``train_svm_v2.py``, ``train_random_forest_v2.py``).
Este módulo solo usa la partición de entrenamiento: la selección de
hiperparámetros se hace con validación cruzada estratificada de 5 pliegues
y el conjunto de prueba no se lee aquí.
"""

from __future__ import annotations

import hashlib
import json
import platform
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import joblib
import pandas as pd
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline

from src.data_loader import V2_DATASET_PATH, V2_REQUIRED_COLUMNS
from src.evaluation import make_stratified_cv
from src.preprocessing import select_predictors_v2
from src.split_data import V2_PARTITION_METADATA_PATH, V2_PARTITION_PATH


PROJECT_ROOT = Path(__file__).resolve().parents[1]
V2_MODEL_DIR = Path("models/candidates/v2")
V2_RESULTS_DIR = Path("results/v2")
TARGET = "etiqueta_modelo"
CV_SEED = 42
VERSION_PREFIX = "v2"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_partition(project_root: Path, partition: str) -> pd.DataFrame:
    """Devuelve una partición v2 tras verificar la huella del conjunto."""

    metadata = json.loads((project_root / V2_PARTITION_METADATA_PATH).read_text(encoding="utf-8"))
    if _sha256(project_root / V2_DATASET_PATH) != metadata["sha256_conjunto"]:
        raise ValueError("El conjunto v2 cambió después de generar la partición")
    data = pd.read_csv(project_root / V2_DATASET_PATH, sep=";")
    ids = pd.read_csv(project_root / V2_PARTITION_PATH, sep=";")
    selected = set(ids.loc[ids["particion"] == partition, "seqn"])
    return data[data["seqn"].isin(selected)].reset_index(drop=True)


def versions() -> dict[str, str]:
    """Versiones de ejecución registradas junto con cada artefacto."""

    return {"python": platform.python_version()} | {
        package: version(package)
        for package in ("scikit-learn", "pandas", "numpy", "scipy", "joblib")
    }


def cv_search(pipeline: Pipeline, param_grid: dict, X: pd.DataFrame, y: pd.Series) -> GridSearchCV:
    """Búsqueda de hiperparámetros con CV estratificada de 5 pliegues (semilla 42)."""

    search = GridSearchCV(
        pipeline,
        param_grid,
        scoring={"f1_macro": "f1_macro", "balanced_accuracy": "balanced_accuracy"},
        refit="f1_macro",
        cv=make_stratified_cv(random_state=CV_SEED, n_splits=5),
        n_jobs=-1,
        return_train_score=False,
    )
    search.fit(X, y)
    return search


def train_candidate(
    name: str,
    pipeline: Pipeline,
    param_grid: dict,
    imbalance_note: str,
    project_root: Path = PROJECT_ROOT,
    *,
    features: tuple[str, ...] = V2_REQUIRED_COLUMNS,
    model_dir: Path = V2_MODEL_DIR,
    results_dir: Path = V2_RESULTS_DIR,
    version_prefix: str = VERSION_PREFIX,
    extra_metadata: dict | None = None,
) -> dict:
    """Ajusta la rejilla con CV estratificada y guarda artefacto y metadatos.

    Por defecto usa las nueve variables v2; ``features`` permite el análisis
    complementario con un subconjunto (sin cambiar el objetivo ni la partición).
    """

    train = load_partition(project_root, "entrenamiento")
    X = select_predictors_v2(train)[list(features)]
    y = train[TARGET]
    search = cv_search(pipeline, param_grid, X, y)
    best = search.best_estimator_

    model_dir = project_root / model_dir
    model_dir.mkdir(parents=True, exist_ok=True)
    model_path = model_dir / f"{name}_v2.joblib"
    joblib.dump(best, model_path)

    results_dir = project_root / results_dir / name
    results_dir.mkdir(parents=True, exist_ok=True)
    grid = pd.DataFrame(search.cv_results_)
    grid = grid[[c for c in grid.columns if c.startswith(("param_", "mean_test", "std_test", "rank_test"))]]
    grid.to_csv(results_dir / "busqueda_hiperparametros.csv", sep=";", index=False)

    best_index = search.best_index_
    metadata = {
        "version_modelo": f"{version_prefix}-{name}",
        "algoritmo": type(best.named_steps["classifier"]).__name__,
        "modelo": str(model_path.relative_to(project_root)),
        "sha256_modelo": _sha256(model_path),
        "variables": list(features),
        "objetivo": TARGET,
        "clases": list(best.classes_),
        "mejores_parametros": {k: (v if isinstance(v, (int, float, str, type(None))) else str(v))
                               for k, v in search.best_params_.items()},
        "cv": {
            "pliegues": 5,
            "semilla": CV_SEED,
            "f1_macro_media": float(search.cv_results_["mean_test_f1_macro"][best_index]),
            "f1_macro_desviacion": float(search.cv_results_["std_test_f1_macro"][best_index]),
            "exactitud_balanceada_media": float(search.cv_results_["mean_test_balanced_accuracy"][best_index]),
        },
        "manejo_desbalance": imbalance_note,
        "n_entrenamiento": int(len(y)),
        "conteo_entrenamiento": y.value_counts().to_dict(),
        "sha256_conjunto": _sha256(project_root / V2_DATASET_PATH),
        "sha256_particion": _sha256(project_root / V2_PARTITION_PATH),
        "fecha_entrenamiento": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "versiones": versions(),
        "evaluado_en_prueba": False,
    } | (extra_metadata or {})
    (model_dir / f"{name}_v2_metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return metadata
