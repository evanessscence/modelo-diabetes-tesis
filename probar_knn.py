"""Permite probar manualmente un candidato KNN guardado."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import joblib
import pandas as pd
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline

from src.data_loader import PREDICTOR_COLUMNS, PROJECT_ROOT
from src.preprocessing import select_predictors


def _model_path(requested: Path | None) -> Path:
    candidates = (PROJECT_ROOT / "models/candidates").resolve()
    if requested is None:
        available = sorted(candidates.glob("knn_*.joblib"))
        if len(available) != 1:
            raise ValueError(
                f"Se encontró {len(available)} candidatos KNN. "
                "Entrene uno o indique --modelo models/candidates/<archivo>.joblib."
            )
        return available[0]
    path = (PROJECT_ROOT / requested).resolve()
    if path.parent != candidates or not path.name.startswith("knn_") or path.suffix != ".joblib":
        raise ValueError("El modelo debe ser un candidato KNN de models/candidates")
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def _verify_model(path: Path) -> None:
    metadata_path = path.with_name(f"{path.stem}_metadata.json")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    expected_path = path.relative_to(PROJECT_ROOT).as_posix()
    if (
        metadata.get("algoritmo") != "KNeighborsClassifier"
        or metadata.get("estado") != "candidato"
        or metadata.get("modelo") != expected_path
    ):
        raise ValueError("Los metadatos no corresponden al modelo KNN")
    with path.open("rb") as source:
        actual_hash = hashlib.file_digest(source, "sha256").hexdigest()
    if metadata.get("sha256_modelo") != actual_hash:
        raise ValueError("El modelo difiere del hash registrado")


def _read_record() -> dict[str, int | float | str]:
    record: dict[str, int | float | str] = {}
    for name in PREDICTOR_COLUMNS:
        text = input(f"{name}: ").strip()
        if name == "sexo":
            value: int | float | str = text.upper()
            if value not in {"F", "M"}:
                raise ValueError("sexo debe ser F o M")
        elif name == "edad_anios":
            value = int(text)
            if value < 0:
                raise ValueError("edad_anios no puede ser negativa")
        else:
            value = float(text)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} debe ser un número finito no negativo")
        record[name] = value
    return record


def main() -> None:
    parser = argparse.ArgumentParser(description="Prueba un candidato KNN")
    parser.add_argument("--modelo", type=Path)
    args = parser.parse_args()
    path = _model_path(args.modelo)
    _verify_model(path)
    model = joblib.load(path)
    if not isinstance(model, Pipeline) or not isinstance(
        model.named_steps.get("classifier"), KNeighborsClassifier
    ):
        raise ValueError("El artefacto no contiene un pipeline KNN")

    print(f"Modelo candidato: {path.name}")
    print("Esta estimación no es un diagnóstico médico.")
    predictors = select_predictors(pd.DataFrame([_read_record()]))
    print(f"Categoría operativa estimada: {model.predict(predictors)[0]}")


if __name__ == "__main__":
    main()
