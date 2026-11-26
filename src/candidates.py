"""Ubicación y carga verificada de modelos candidatos.

Centraliza la búsqueda de candidatos por algoritmo y conjunto de datos, y la
comprobación de integridad (SHA-256) antes de deserializar un ``.joblib``.
Solo se cargan artefactos de ``models/candidates`` con metadatos que registran
su hash; así se evita cargar modelos de procedencia desconocida.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import joblib
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

from src.dataset_config import DATASETS, DatasetSpec, get_dataset


CANDIDATES_DIR = Path("models/candidates")


def file_sha256(path: Path) -> str:
    """Calcula SHA-256 de un archivo sin cargarlo entero en memoria."""

    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _classifier_step(model: object, expected: type) -> bool:
    return isinstance(model, Pipeline) and isinstance(model.named_steps.get("classifier"), expected)


def _is_knn(model: object) -> bool:
    return _classifier_step(model, KNeighborsClassifier)


def _is_svm(model: object) -> bool:
    return isinstance(model, CalibratedClassifierCV) and _classifier_step(model.estimator, SVC)


def _is_random_forest(model: object) -> bool:
    return _classifier_step(model, RandomForestClassifier)


@dataclass(frozen=True)
class AlgorithmInfo:
    """Identifica cómo se nombran y validan los artefactos de un algoritmo."""

    key: str
    label: str
    estimator_name: str
    prefix: str
    is_valid_model: Callable[[object], bool]


ALGORITHMS: dict[str, AlgorithmInfo] = {
    "knn": AlgorithmInfo("knn", "KNN", "KNeighborsClassifier", "knn_", _is_knn),
    "svm": AlgorithmInfo("svm", "SVM", "SVC", "svm_", _is_svm),
    "random_forest": AlgorithmInfo(
        "random_forest", "Random Forest", "RandomForestClassifier", "random_forest_", _is_random_forest
    ),
}


def matches_dataset(metadata: dict, spec: DatasetSpec, source_hash: str) -> bool:
    """Indica si un candidato se entrenó con el origen actual del conjunto."""

    declared = metadata.get("conjunto_datos")
    if declared is not None and declared != spec.name:
        return False
    return metadata.get("sha256_conjunto_elegible") == source_hash


def dataset_of(project_root: Path, metadata: dict) -> DatasetSpec:
    """Determina el conjunto de un candidato, también para metadatos previos a v4.

    Los metadatos antiguos no declaran ``conjunto_datos``; en ese caso se
    identifica el conjunto cuyo archivo de origen coincide con el hash guardado.
    """

    declared = metadata.get("conjunto_datos")
    if declared is not None:
        return get_dataset(declared)
    for spec in DATASETS.values():
        source = project_root / spec.source_path
        if source.is_file() and file_sha256(source) == metadata.get("sha256_conjunto_elegible"):
            return spec
    raise ValueError("No se pudo identificar el conjunto de datos del candidato")


def find_candidate_metadata(
    project_root: Path,
    algorithm: str,
    dataset: str | DatasetSpec,
    requested: Path | None = None,
) -> Path:
    """Devuelve los metadatos de un candidato inequívoco del conjunto indicado.

    Si ``requested`` se omite, debe existir exactamente un candidato del
    algoritmo, entrenado con el origen actual del conjunto y con su modelo.
    """

    info = ALGORITHMS[algorithm]
    spec = get_dataset(dataset)
    if requested is not None:
        path = project_root / requested
        if not path.is_file():
            raise FileNotFoundError(f"No existen los metadatos: {path}")
        return path

    source_hash = file_sha256(project_root / spec.source_path)
    available = []
    for path in sorted((project_root / CANDIDATES_DIR).glob(f"{info.prefix}*_metadata.json")):
        metadata = json.loads(path.read_text(encoding="utf-8"))
        if (
            metadata.get("algoritmo") == info.estimator_name
            and matches_dataset(metadata, spec, source_hash)
            and (project_root / metadata.get("modelo", "")).is_file()
        ):
            available.append(path)
    if len(available) != 1:
        raise ValueError(
            f"Se esperaba un candidato {info.label} del conjunto {spec.name} con modelo "
            f"disponible; se encontraron {len(available)}. Indique sus metadatos o modelo."
        )
    return available[0]


def model_feature_names(model: object) -> tuple[str, ...]:
    """Obtiene las columnas con que se ajustó el modelo (o su pipeline interno)."""

    names = getattr(model, "feature_names_in_", None)
    if names is None and isinstance(model, CalibratedClassifierCV):
        names = getattr(model.calibrated_classifiers_[0].estimator, "feature_names_in_", None)
    if names is None:
        raise ValueError("El modelo no registra los nombres de sus predictores")
    return tuple(str(name) for name in names)


def load_verified_model(project_root: Path, metadata: dict, algorithm: str) -> object:
    """Carga un candidato solo si su ruta, hash, tipo y predictores son válidos."""

    info = ALGORITHMS[algorithm]
    if metadata.get("algoritmo") != info.estimator_name or metadata.get("estado") != "candidato":
        raise ValueError(f"Los metadatos no corresponden a un candidato {info.label}")
    candidates_dir = (project_root / CANDIDATES_DIR).resolve()
    path = (project_root / metadata.get("modelo", "")).resolve()
    if path.parent != candidates_dir or not path.name.startswith(info.prefix) or path.suffix != ".joblib":
        raise ValueError(f"El modelo debe ser un candidato {info.label} de {CANDIDATES_DIR.as_posix()}")
    if not path.is_file():
        raise FileNotFoundError(f"No existe el modelo: {path}")
    expected_hash = metadata.get("sha256_modelo")
    if not isinstance(expected_hash, str):
        raise ValueError(
            "Los metadatos no registran el SHA-256 del modelo, por lo que su integridad no "
            "puede verificarse y no se carga (ocurre con el SVM v3, entrenado antes de "
            "registrar ese hash). Reentrénelo para generar metadatos verificables."
        )
    if file_sha256(path) != expected_hash:
        raise ValueError("El modelo difiere del hash registrado en sus metadatos")

    model = joblib.load(path)
    if not info.is_valid_model(model):
        raise ValueError(f"El artefacto no contiene un modelo {info.label} válido")
    spec = dataset_of(project_root, metadata)
    if model_feature_names(model) != spec.predictor_columns:
        raise ValueError("Los predictores del modelo no coinciden con su conjunto de datos")
    return model
