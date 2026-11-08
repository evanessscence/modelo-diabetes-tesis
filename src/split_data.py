"""Crea una partición 80/20 fija y estratificada del conjunto elegible.

Los CSV conservan ``seqn`` para trazabilidad. Ninguna transformación se ajusta
en este módulo; los algoritmos deben excluir ``seqn`` y usar el 20 % de prueba
solamente después de la selección del modelo mediante validación en el 80 %.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
from collections import Counter
from decimal import Decimal
from pathlib import Path

from sklearn.model_selection import train_test_split

from src.data_loader import (
    CATEGORIES,
    CLASSIFIED_COLUMNS,
    ELIGIBLE_PATH,
    PROJECT_ROOT,
    assess_reference,
    read_csv,
    validate_data,
)


TRAIN_PATH = Path("data/processed/dataset_NHANES_entrenamiento.csv")
TEST_PATH = Path("data/processed/dataset_NHANES_prueba.csv")
MANIFEST_PATH = Path("data/processed/dataset_NHANES_particiones.csv")
METADATA_PATH = Path("data/processed/dataset_NHANES_particiones_metadata.json")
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


def create_data_split(
    project_root: Path = PROJECT_ROOT,
    random_state: int = 42,
    *,
    regenerate: bool = False,
) -> dict:
    """Separa los registros definitivos y guarda conjuntos reutilizables.

    Si existen artefactos, se aceptan únicamente cuando coinciden byte por byte
    con el origen y la configuración actuales. ``regenerate=True`` permite
    reemplazar expresamente una partición anterior.
    """

    source_path = project_root / ELIGIBLE_PATH
    source_sha256 = _sha256(source_path.read_bytes())
    rows = read_csv(project_root, ELIGIBLE_PATH, CLASSIFIED_COLUMNS)
    validate_data(rows, classified=True)

    # Las formas textuales 1, 01 y 1.0 representan el mismo identificador.
    identifiers = [int(Decimal(row["seqn"].strip())) for row in rows]
    if len(set(identifiers)) != len(identifiers):
        raise ValueError("El conjunto elegible contiene identificadores seqn duplicados")
    if any(
        (assessment := assess_reference(row)).category != row["categoria_riesgo"]
        or assessment.confidence != "DEFINITIVA"
        for row in rows
    ):
        raise ValueError("El conjunto elegible contiene etiquetas inconsistentes o provisionales")

    labels = [row["categoria_riesgo"] for row in rows]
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
    train_counts = Counter(row["categoria_riesgo"] for row in train_rows)
    test_counts = Counter(row["categoria_riesgo"] for row in test_rows)
    if any(train_counts[category] == 0 or test_counts[category] == 0 for category in CATEGORIES):
        raise ValueError("Una categoría quedó ausente en entrenamiento o prueba")

    manifest_rows = [
        {"seqn": row["seqn"], "conjunto": "entrenamiento" if index in train_set else "prueba"}
        for index, row in enumerate(rows)
    ]
    artifacts = {
        TRAIN_PATH: _csv_bytes(CLASSIFIED_COLUMNS, train_rows),
        TEST_PATH: _csv_bytes(CLASSIFIED_COLUMNS, test_rows),
        MANIFEST_PATH: _csv_bytes(("seqn", "conjunto"), manifest_rows),
    }
    metadata = {
        "version": 1,
        "origen": ELIGIBLE_PATH.as_posix(),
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
    metadata_bytes = (json.dumps(metadata, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    artifacts[METADATA_PATH] = metadata_bytes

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


def main() -> None:
    parser = argparse.ArgumentParser(description="Crea particiones 80/20 del conjunto NHANES elegible")
    parser.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--regenerate", action="store_true")
    args = parser.parse_args()
    result = create_data_split(args.project_root, args.random_state, regenerate=args.regenerate)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()


# ---------------------------------------------------------------------------
# Partición de la versión 2 (independiente de la partición v1)
# ---------------------------------------------------------------------------

V2_PARTITION_PATH = Path("data/processed/v2/particiones_v2.csv")
V2_PARTITION_METADATA_PATH = Path("data/processed/v2/particiones_v2_metadata.json")
V2_SPLIT_SEED = 2026


def split_v2(project_root: Path | None = None, test_size: float = 0.20,
             random_state: int = V2_SPLIT_SEED) -> dict:
    """Divide el conjunto v2 80/20, estratificando por la combinación de etiquetas.

    El estrato combina ``etiqueta_modelo`` y ``etiqueta_con_ptog`` para que los
    registros reclasificados por PTOG queden repartidos en ambas particiones.
    Se guardan los ``seqn`` de cada partición y la huella SHA-256 del conjunto.
    """

    import hashlib
    import json

    import numpy as np
    import pandas as pd

    from src.data_loader import V2_DATASET_PATH

    root = project_root or Path(__file__).resolve().parents[1]
    dataset_path = root / V2_DATASET_PATH
    data = pd.read_csv(dataset_path, sep=";")
    strata = data["etiqueta_modelo"] + "|" + data["etiqueta_con_ptog"]
    train_ids, test_ids = train_test_split(
        data["seqn"], test_size=test_size, random_state=random_state, stratify=strata
    )
    partition = pd.DataFrame({"seqn": data["seqn"]})
    partition["particion"] = np.where(partition["seqn"].isin(set(test_ids)), "prueba", "entrenamiento")
    (root / V2_PARTITION_PATH).parent.mkdir(parents=True, exist_ok=True)
    partition.to_csv(root / V2_PARTITION_PATH, sep=";", index=False)
    joined = data.merge(partition, on="seqn")
    metadata = {
        "conjunto": str(V2_DATASET_PATH),
        "sha256_conjunto": hashlib.sha256(dataset_path.read_bytes()).hexdigest(),
        "semilla": random_state,
        "proporcion_prueba": test_size,
        "estratificacion": "etiqueta_modelo|etiqueta_con_ptog",
        "conteos": {
            name: {
                "total": int(len(group)),
                "etiqueta_modelo": group["etiqueta_modelo"].value_counts().to_dict(),
                "etiqueta_con_ptog": group["etiqueta_con_ptog"].value_counts().to_dict(),
            }
            for name, group in joined.groupby("particion")
        },
    }
    (root / V2_PARTITION_METADATA_PATH).write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return metadata
