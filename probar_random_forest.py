"""Prueba manualmente un candidato Random Forest entrenado en este proyecto.

Esta predicción de una entrada controlada no mide desempeño ni es diagnóstico.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline

from src.data_loader import PREDICTOR_COLUMNS, PROJECT_ROOT
from src.preprocessing import select_predictors


def _model_path(requested: Path | None) -> Path:
    """Ubica un artefacto local de Random Forest sin elegir entre candidatos."""

    candidates_dir = (PROJECT_ROOT / "models/candidates").resolve()
    if requested is None:
        available = sorted(candidates_dir.glob("random_forest_*.joblib"))
        if not available:
            raise FileNotFoundError(
                "No hay un modelo Random Forest. Ejecute python -m src.train_random_forest."
            )
        if len(available) > 1:
            raise ValueError(
                "Hay varios candidatos Random Forest. Indique uno con "
                "--modelo models/candidates/<archivo>.joblib."
            )
        return available[0]

    path = (PROJECT_ROOT / requested).resolve()
    if (
        path.parent != candidates_dir
        or not path.name.startswith("random_forest_")
        or path.suffix != ".joblib"
    ):
        raise ValueError("El modelo debe ser un candidato Random Forest de models/candidates")
    if not path.is_file():
        raise FileNotFoundError(f"No existe el modelo: {path}")
    return path


def _read_record() -> dict[str, float | int | str]:
    """Solicita los diez predictores con validación básica de tipo y finitud."""

    record: dict[str, float | int | str] = {}
    for name in PREDICTOR_COLUMNS:
        value = input(f"{name}: ").strip()
        if name == "sexo":
            parsed: float | int | str = value.upper()
            if parsed not in {"F", "M"}:
                raise ValueError("sexo debe ser F o M")
        elif name == "edad_anios":
            parsed = int(value)
            if parsed < 0:
                raise ValueError("edad_anios no puede ser negativa")
        else:
            parsed = float(value)
            if not math.isfinite(parsed) or parsed < 0:
                raise ValueError(f"{name} debe ser un número finito no negativo")
        record[name] = parsed
    return record


def _verify_artifact(path: Path) -> None:
    """Comprueba los metadatos y la integridad antes de deserializar."""

    metadata_path = path.with_name(f"{path.stem}_metadata.json")
    if not metadata_path.is_file():
        raise ValueError("Faltan los metadatos del modelo candidato")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    expected_path = path.relative_to(PROJECT_ROOT).as_posix()
    expected_hash = metadata.get("sha256_modelo")
    if (
        metadata.get("algoritmo") != "RandomForestClassifier"
        or metadata.get("estado") != "candidato"
        or metadata.get("modelo") != expected_path
        or not isinstance(expected_hash, str)
    ):
        raise ValueError("Los metadatos no corresponden al candidato Random Forest")

    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != expected_hash:
        raise ValueError("El modelo difiere del hash registrado en sus metadatos")


def main() -> None:
    parser = argparse.ArgumentParser(description="Prueba un candidato Random Forest")
    parser.add_argument(
        "--modelo",
        type=Path,
        help="Ruta de un candidato en models/candidates; necesaria si hay varios",
    )
    args = parser.parse_args()

    path = _model_path(args.modelo)
    _verify_artifact(path)
    model = joblib.load(path)
    if not isinstance(model, Pipeline) or not isinstance(
        model.named_steps.get("classifier"), RandomForestClassifier
    ):
        raise ValueError("El artefacto no contiene un pipeline Random Forest")

    print(f"Modelo candidato: {path.name}")
    print("Ingrese los diez predictores. Esta estimación no es un diagnóstico médico.")
    predictors = select_predictors(pd.DataFrame([_read_record()]))
    category = model.predict(predictors)[0]
    print(f"Categoría operativa estimada: {category}")


if __name__ == "__main__":
    main()
