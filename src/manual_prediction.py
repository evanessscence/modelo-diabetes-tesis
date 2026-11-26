"""Prueba manual de un candidato con una entrada controlada por consola.

Lo usan ``probar_knn.py``, ``probar_svm.py`` y ``probar_random_forest.py``.
Una predicción individual verifica la inferencia, pero no mide desempeño ni
constituye un diagnóstico médico.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Callable
from pathlib import Path

import pandas as pd

from src.candidates import ALGORITHMS, CANDIDATES_DIR, dataset_of, find_candidate_metadata, load_verified_model
from src.data_loader import PROJECT_ROOT
from src.dataset_config import DATASETS, DEFAULT_DATASET, DatasetSpec
from src.preprocessing import select_predictors


CATEGORY_LABELS = {"AR": "riesgo alto", "MR": "riesgo medio", "BR": "riesgo bajo"}


def parse_value(name: str, text: str, spec: DatasetSpec) -> float | int | str | None:
    """Convierte un valor escrito por consola según el tipo del predictor.

    Un valor vacío solo se admite en predictores opcionales del conjunto;
    en ese caso el pipeline lo imputa con la mediana del entrenamiento.
    """

    # El BOM aparece al redirigir la entrada desde Windows PowerShell 5.1.
    text = text.replace("﻿", "").strip()
    if not text:
        if name in spec.optional_predictors:
            return None
        raise ValueError(f"{name} es obligatorio")
    if name == "sexo":
        value = text.upper()
        if value not in {"F", "M"}:
            raise ValueError("sexo debe ser F o M")
        return value
    if name == "edad_anios":
        try:
            age = int(text)
        except ValueError as error:
            raise ValueError("edad_anios debe ser un número entero") from error
        if age < 0:
            raise ValueError("edad_anios no puede ser negativa")
        return age
    try:
        number = float(text)
    except ValueError as error:
        raise ValueError(f"{name} debe ser numérico") from error
    if not math.isfinite(number) or number < 0:
        raise ValueError(f"{name} debe ser un número finito no negativo")
    return number


def read_record(
    spec: DatasetSpec, input_fn: Callable[[str], str] = input
) -> dict[str, float | int | str | None]:
    """Solicita los predictores del conjunto en el orden de entrenamiento."""

    record: dict[str, float | int | str | None] = {}
    for name in spec.predictor_columns:
        if name == "sexo":
            hint = " (F/M)"
        elif name == "edad_anios":
            hint = " (años, entero)"
        else:
            hint = " (número, punto decimal)"
        if name in spec.optional_predictors:
            hint += " [opcional, Enter si no se realizó]"
        record[name] = parse_value(name, input_fn(f"{name}{hint}: "), spec)
    return record


def _metadata_for(
    project_root: Path, algorithm: str, dataset: str, requested_model: Path | None
) -> tuple[Path, dict]:
    """Localiza los metadatos del modelo indicado o del único candidato del conjunto."""

    if requested_model is None:
        metadata_path = find_candidate_metadata(project_root, algorithm, dataset)
    else:
        model_path = (project_root / requested_model).resolve()
        if model_path.parent != (project_root / CANDIDATES_DIR).resolve():
            raise ValueError(f"El modelo debe estar en {CANDIDATES_DIR.as_posix()}")
        metadata_path = model_path.with_name(f"{model_path.stem}_metadata.json")
        if not metadata_path.is_file():
            raise ValueError("Faltan los metadatos del modelo candidato")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if requested_model is not None:
        expected = (project_root / metadata.get("modelo", "")).resolve()
        if expected != (project_root / requested_model).resolve():
            raise ValueError("Los metadatos no corresponden al modelo indicado")
    return metadata_path, metadata


def predict_record(model: object, record: dict, spec: DatasetSpec) -> str:
    """Aplica el pipeline completo a un registro y devuelve la categoría."""

    predictors = select_predictors(pd.DataFrame([record]), spec)
    return str(model.predict(predictors)[0])


def run(
    algorithm: str,
    *,
    dataset: str = DEFAULT_DATASET,
    requested_model: Path | None = None,
    project_root: Path = PROJECT_ROOT,
    input_fn: Callable[[str], str] = input,
) -> str:
    """Carga un candidato verificado, solicita un registro e imprime la categoría."""

    info = ALGORITHMS[algorithm]
    metadata_path, metadata = _metadata_for(project_root, algorithm, dataset, requested_model)
    model = load_verified_model(project_root, metadata, algorithm)
    spec = dataset_of(project_root, metadata)

    print(f"MODELO {info.label.upper()} | candidato: {metadata['id_experimento']}")
    print(f"Conjunto: {spec.name} | Predictores: {len(spec.predictor_columns)}")
    if spec.excluded_predictors:
        print("No se solicitan (definen la etiqueta): " + ", ".join(spec.excluded_predictors))
    print("Esta estimación no es un diagnóstico médico.")
    category = predict_record(model, read_record(spec, input_fn), spec)
    print(f"Categoría operativa estimada: {category} ({CATEGORY_LABELS.get(category, '?')})")
    return category


def main(algorithm: str) -> None:
    """Punto de entrada común de los scripts ``probar_*.py``."""

    info = ALGORITHMS[algorithm]
    parser = argparse.ArgumentParser(description=f"Prueba manualmente un candidato {info.label}")
    parser.add_argument("--dataset", choices=sorted(DATASETS), default=DEFAULT_DATASET)
    parser.add_argument(
        "--modelo",
        type=Path,
        help="Ruta de un candidato en models/candidates; necesaria si hay varios",
    )
    args = parser.parse_args()
    if args.modelo is not None and args.dataset != DEFAULT_DATASET:
        print("Aviso: con --modelo, el conjunto se toma de los metadatos del modelo.")
    try:
        run(algorithm, dataset=args.dataset, requested_model=args.modelo)
    except (ValueError, FileNotFoundError) as error:
        # Errores de entrada o de verificación: mensaje claro, sin traceback.
        print(f"Error: {error}", file=sys.stderr)
        raise SystemExit(1) from None
