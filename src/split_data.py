"""Crea una partición 80/20 fija y estratificada de un conjunto etiquetado.

Los CSV conservan ``seqn`` para trazabilidad. Ninguna transformación se ajusta
en este módulo; los algoritmos deben excluir ``seqn`` y usar el 20 % de prueba
solamente después de la selección del modelo mediante validación en el 80 %.

El conjunto se elige con ``--dataset`` (por defecto, v4). Las rutas de cada
partición están definidas en ``src.dataset_config``.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
from collections import Counter
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from src.data_loader import (
    CATEGORIES,
    PROJECT_ROOT,
    assess_reference,
    read_csv,
    validate_data,
)
from src.dataset_config import DATASETS, DEFAULT_DATASET, DatasetSpec, get_dataset
from src.preprocessing import select_predictors


TEST_SIZE = 0.20


def _csv_bytes(columns: tuple[str, ...], rows: list[dict[str, str]]) -> bytes:
    """Serializa un CSV UTF-8 estable para comparar artefactos entre ejecuciones."""

    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=columns, delimiter=";", lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return output.getvalue().encode("utf-8")


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _validate_rows(rows: list[dict[str, str]], spec: DatasetSpec) -> None:
    """Comprueba identificadores, etiquetas y variables de etiquetado."""

    validate_data(rows, classified=True, target_column=spec.target_column)

    # Las formas textuales 1, 01 y 1.0 representan el mismo identificador.
    identifiers = [int(Decimal(row["seqn"].strip())) for row in rows]
    if len(set(identifiers)) != len(identifiers):
        raise ValueError("El conjunto elegible contiene identificadores seqn duplicados")

    if spec.validate_reference_rules and any(
        (assessment := assess_reference(row)).category != row[spec.target_column]
        or assessment.confidence != "DEFINITIVA"
        for row in rows
    ):
        raise ValueError("El conjunto elegible contiene etiquetas inconsistentes o provisionales")

    # Una etiqueta definida por variables ausentes no sería verificable.
    for row_number, row in enumerate(rows, start=2):
        for column in spec.excluded_predictors:
            if not row[column].strip():
                raise ValueError(
                    f"Falta la variable de etiquetado {column} en la fila {row_number}"
                )


def create_data_split(
    project_root: Path = PROJECT_ROOT,
    random_state: int = 42,
    *,
    regenerate: bool = False,
    dataset: str | DatasetSpec = DEFAULT_DATASET,
) -> dict:
    """Separa los registros etiquetados y guarda conjuntos reutilizables.

    Si existen artefactos, se aceptan únicamente cuando coinciden byte por byte
    con el origen y la configuración actuales. ``regenerate=True`` permite
    reemplazar expresamente una partición anterior.
    """

    spec = get_dataset(dataset)
    source_path = project_root / spec.source_path
    if not source_path.is_file():
        raise FileNotFoundError(f"No existe el archivo: {source_path}")
    source_sha256 = _sha256(source_path.read_bytes())
    rows = read_csv(project_root, spec.source_path, spec.source_columns)
    _validate_rows(rows, spec)

    labels = [row[spec.target_column] for row in rows]
    class_counts = Counter(labels)
    if any(class_counts[category] < 2 for category in CATEGORIES):
        raise ValueError("Cada categoría requiere al menos dos registros para estratificar")

    train_indices, test_indices = train_test_split(
        range(len(rows)),
        test_size=TEST_SIZE,
        random_state=random_state,
        stratify=labels,
    )
    train_set = set(train_indices)
    test_set = set(test_indices)
    if train_set & test_set or train_set | test_set != set(range(len(rows))):
        raise RuntimeError("La partición no es disjunta y exhaustiva")

    train_rows = [row for index, row in enumerate(rows) if index in train_set]
    test_rows = [row for index, row in enumerate(rows) if index in test_set]
    train_counts = Counter(row[spec.target_column] for row in train_rows)
    test_counts = Counter(row[spec.target_column] for row in test_rows)
    if any(train_counts[category] == 0 or test_counts[category] == 0 for category in CATEGORIES):
        raise ValueError("Una categoría quedó ausente en entrenamiento o prueba")

    manifest_rows = [
        {"seqn": row["seqn"], "conjunto": "entrenamiento" if index in train_set else "prueba"}
        for index, row in enumerate(rows)
    ]
    artifacts = {
        spec.train_path: _csv_bytes(spec.source_columns, train_rows),
        spec.test_path: _csv_bytes(spec.source_columns, test_rows),
        spec.manifest_path: _csv_bytes(("seqn", "conjunto"), manifest_rows),
    }
    metadata: dict[str, object] = {
        "version": spec.metadata_version,
        "origen": spec.source_path.as_posix(),
        "sha256_origen": source_sha256,
        "semilla": random_state,
        "proporcion_prueba": TEST_SIZE,
        "total": len(rows),
        "entrenamiento": len(train_rows),
        "prueba": len(test_rows),
        "conteos_clase": {
            "total": {category: class_counts[category] for category in CATEGORIES},
            "entrenamiento": {category: train_counts[category] for category in CATEGORIES},
            "prueba": {category: test_counts[category] for category in CATEGORIES},
        },
        "sha256_artefactos": {path.as_posix(): _sha256(content) for path, content in artifacts.items()},
    }
    if spec.metadata_version >= 2:
        # La versión 1 se mantiene intacta para verificar la partición v3 existente.
        metadata.update(
            {
                "conjunto_datos": spec.name,
                "variable_objetivo": spec.target_column,
                "predictores": list(spec.predictor_columns),
                "variables_excluidas": list(spec.excluded_predictors),
            }
        )
    metadata_bytes = (json.dumps(metadata, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    artifacts[spec.metadata_path] = metadata_bytes

    existing = [path for path in artifacts if (project_root / path).exists()]
    if existing and not regenerate:
        if len(existing) != len(artifacts) or any(
            (project_root / path).read_bytes() != content for path, content in artifacts.items()
        ):
            raise ValueError(
                "La partición existente difiere del origen o de la configuración; "
                "revise el cambio y ejecute con --regenerate si desea reemplazarla"
            )
        return metadata

    for path, content in artifacts.items():
        destination = project_root / path
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(content)
    return metadata


@dataclass(frozen=True)
class TrainingPartition:
    """Datos del 80 % de entrenamiento listos para un pipeline."""

    dataset: DatasetSpec
    split_metadata: dict
    frame: pd.DataFrame
    predictors: pd.DataFrame
    target: pd.Series
    class_counts: dict[str, int]


def load_training_partition(
    project_root: Path = PROJECT_ROOT,
    dataset: str | DatasetSpec = DEFAULT_DATASET,
    *,
    min_rows_per_class: int = 2,
) -> TrainingPartition:
    """Verifica la partición y carga solo el entrenamiento, nunca la prueba.

    Comprueba el hash del archivo de entrenamiento contra los metadatos y que
    ninguna variable de etiquetado haya quedado entre los predictores.
    """

    spec = get_dataset(dataset)
    split_metadata = create_data_split(project_root, dataset=spec)
    training_path = project_root / spec.train_path
    expected_hash = split_metadata["sha256_artefactos"][spec.train_path.as_posix()]
    if _sha256(training_path.read_bytes()) != expected_hash:
        raise ValueError("El conjunto de entrenamiento no coincide con sus metadatos")
    frame = pd.read_csv(
        training_path,
        sep=";",
        encoding="utf-8",
        dtype={"seqn": "string", spec.target_column: "string", "sexo": "string"},
    )
    if len(frame) != split_metadata["entrenamiento"]:
        raise ValueError("El conjunto de entrenamiento no coincide con el manifiesto")
    predictors = select_predictors(frame, spec)
    leaked = set(predictors.columns) & (set(spec.excluded_predictors) | {"seqn", spec.target_column})
    if leaked:
        raise RuntimeError(f"Columnas no permitidas entre los predictores: {sorted(leaked)}")
    target = frame[spec.target_column].astype(str)
    counts = dict(Counter(target))
    if set(counts) != set(CATEGORIES) or min(counts.values()) < min_rows_per_class:
        raise ValueError(
            f"Se requieren las tres clases y al menos {min_rows_per_class} filas por clase"
        )
    return TrainingPartition(spec, split_metadata, frame, predictors, target, counts)


def main() -> None:
    parser = argparse.ArgumentParser(description="Crea particiones 80/20 de un conjunto NHANES")
    parser.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--dataset", choices=sorted(DATASETS), default=DEFAULT_DATASET)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--regenerate", action="store_true")
    args = parser.parse_args()
    result = create_data_split(
        args.project_root, args.random_state, regenerate=args.regenerate, dataset=args.dataset
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
