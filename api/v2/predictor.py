"""Carga verificada del candidato v2 e inferencia con la regla clínica de PTOG.

El modelo recibe solo las nueve variables obligatorias. La PTOG, si llega,
se aplica después como regla de la especialista (PTOG ≥ 140 → AR).
"""

from __future__ import annotations

import hashlib
import io
import json
import platform
import uuid
import warnings
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.exceptions import InconsistentVersionWarning
from sklearn.pipeline import Pipeline

from api.v2.schemas import EstimateRequestV2, EstimateResponseV2
from src.data_loader import V2_REQUIRED_COLUMNS, apply_ptog_rule

API_CONFIG = Path("configs/v2/api_model.json")
TRAINING_RANGES = Path("models/candidates/v2/rangos_entrenamiento_v2.json")


class ModelLoadErrorV2(RuntimeError):
    """El artefacto v2 no es verificable o no corresponde a lo registrado."""


def _inside(root: Path, relative: str | Path) -> Path:
    path = (root / relative).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ModelLoadErrorV2("Ruta fuera del proyecto")
    return path


class PredictorV2:
    def __init__(self, model: Pipeline, model_version: str, training_ranges: dict[str, list[float]]):
        self.model = model
        self.version = model_version
        self.classes = list(model.classes_)
        self.training_ranges = training_ranges

    @classmethod
    def load(cls, root: Path, metadata_path: str | Path | None = None) -> "PredictorV2":
        """Carga el candidato de ``configs/v2/api_model.json`` (o el indicado)."""

        if metadata_path is None:
            config = json.loads(_inside(root, API_CONFIG).read_text(encoding="utf-8"))
            metadata_path = config["metadatos"]
            expected = config["sha256_modelo"]
        else:
            expected = None
        metadata = json.loads(_inside(root, metadata_path).read_text(encoding="utf-8"))
        if metadata.get("apto_para_api") is False:
            raise ModelLoadErrorV2("Modelo exploratorio; no apto para la API")
        content = _inside(root, metadata["modelo"]).read_bytes()
        digest = hashlib.sha256(content).hexdigest()
        if digest != metadata["sha256_modelo"] or (expected and digest != expected):
            raise ModelLoadErrorV2("SHA-256 del modelo incorrecto")
        runtime = {"python": platform.python_version()} | {
            p: version(p) for p in ("scikit-learn", "pandas", "numpy", "scipy", "joblib")}
        if runtime != metadata["versiones"]:
            raise ModelLoadErrorV2("Versiones distintas al entrenamiento")
        with warnings.catch_warnings():
            warnings.simplefilter("error", InconsistentVersionWarning)
            model = joblib.load(io.BytesIO(content))
        if not isinstance(model, Pipeline) or list(model.feature_names_in_) != list(V2_REQUIRED_COLUMNS):
            raise ModelLoadErrorV2("Pipeline o entradas inesperadas")
        if set(model.classes_) != {"AR", "MR", "BR"}:
            raise ModelLoadErrorV2("Clases inesperadas")
        ranges = json.loads(_inside(root, TRAINING_RANGES).read_text(encoding="utf-8"))["rangos"]
        return cls(model, metadata["version_modelo"], ranges)

    def estimate(self, request: EstimateRequestV2) -> EstimateResponseV2:
        values = request.model_dump()
        frame = pd.DataFrame([{c: values[c] for c in V2_REQUIRED_COLUMNS}], columns=list(V2_REQUIRED_COLUMNS))
        predicted = self.model.predict(frame)
        scores = np.asarray(self.model.predict_proba(frame), dtype=float)
        if (predicted.shape != (1,) or predicted[0] not in self.classes
                or scores.shape != (1, 3) or not np.isfinite(scores).all()
                or not np.allclose(scores.sum(), 1, atol=1e-6, rtol=0)):
            raise RuntimeError("Salida del modelo inválida")
        model_category = str(predicted[0])
        final, rule = apply_ptog_rule(model_category, values["ptog_2h_mg_dl"])
        warnings_out = [
            f"{field}: valor fuera del rango observado en entrenamiento [{low:g}, {high:g}] (extrapolación)"
            for field, (low, high) in self.training_ranges.items()
            if field != "ptog_2h_mg_dl" and not (low <= values[field] <= high)
        ]
        return EstimateResponseV2(
            id_solicitud=values["id_solicitud"] or str(uuid.uuid4()),
            score_estimado={c: float(s) for c, s in zip(self.classes, scores[0])},
            categoria_modelo=model_category,
            categoria_final=final,
            regla_aplicada=rule,
            version_modelo=self.version,
            fecha_estimacion=datetime.now(timezone.utc),
            advertencias=warnings_out,
        )
