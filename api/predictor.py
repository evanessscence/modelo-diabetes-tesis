"""Carga del único modelo registrado e inferencia sin acceso a los datasets."""

from __future__ import annotations

import hashlib
import io
import json
import platform
import warnings
from importlib.metadata import version
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.exceptions import InconsistentVersionWarning
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

from api.schemas import EstimateRequest, EstimateResponse
from src.candidates import model_feature_names
from src.dataset_config import V4


REGISTRY_PATH = Path("configs/model_registry.json")


class ModelLoadError(RuntimeError):
    """El modelo seleccionado o su evidencia no son verificables."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ModelLoadError(message)


def _inside(root: Path, relative: str | Path) -> Path:
    path = (root / relative).resolve()
    _require(path.is_relative_to(root.resolve()), "Ruta fuera del proyecto")
    return path


def _verified_bytes(root: Path, relative: str, expected: str) -> bytes:
    content = _inside(root, relative).read_bytes()
    _require(hashlib.sha256(content).hexdigest() == expected, "SHA-256 incorrecto")
    return content


class Predictor:
    """Mantiene en memoria el SVM calibrado seleccionado para este release."""

    def __init__(self, model: CalibratedClassifierCV, model_version: str):
        self.model = model
        self.version = model_version

    @classmethod
    def load(cls, root: Path) -> "Predictor":
        """Verifica registro, evidencia y versiones antes de deserializar.

        Solo necesita el registro, el artefacto y sus metadatos/evidencias.
        Los CSV de entrenamiento y prueba no se consultan durante el servicio.
        """

        registry = json.loads(_inside(root, REGISTRY_PATH).read_text(encoding="utf-8"))
        _require(
            registry["estado"] == "seleccionado_para_integracion"
            and registry["conjunto_datos"] == V4.name
            and registry["algoritmo"] == "SVC"
            and tuple(registry["predictores"]) == V4.predictor_columns,
            "Selección o esquema inesperados",
        )
        metadata_bytes = _verified_bytes(root, registry["metadatos"], registry["sha256_metadatos"])
        metadata = json.loads(metadata_bytes)
        _require(
            metadata["id_experimento"] == registry["id_experimento"]
            and registry["version_modelo"] == registry["id_experimento"]
            and metadata["algoritmo"] == "SVC"
            and metadata["estado"] == "candidato"
            and metadata["conjunto_datos"] == V4.name
            and metadata["modelo"] == registry["modelo"]
            and metadata["sha256_modelo"] == registry["sha256_modelo"]
            and tuple(metadata["predictores"]) == V4.predictor_columns
            and tuple(metadata["variables_excluidas"]) == V4.excluded_predictors,
            "Metadatos del candidato inconsistentes",
        )

        evidence = registry["evaluacion_prueba"]
        evaluation = json.loads(_verified_bytes(root, evidence["metadatos"], evidence["sha256_metadatos"]))
        report = json.loads(_verified_bytes(root, evidence["metricas"], evidence["sha256_metricas"]))
        _require(
            evaluation["estado_evaluacion_prueba"] == "completada"
            and evaluation["conjunto_prueba_evaluado"] is True
            and evaluation["id_experimento"] == registry["id_experimento"]
            and evaluation["sha256_modelo"] == registry["sha256_modelo"]
            and evaluation["verificaciones_prueba"]["sha256_metadatos_originales"]
            == registry["sha256_metadatos"]
            and evaluation["resultados_prueba"]["json"] == evidence["metricas"]
            and evaluation["sha256_resultados_prueba"]["json"] == evidence["sha256_metricas"]
            and report["conjunto_prueba_evaluado"] is True
            and report["id_experimento"] == registry["id_experimento"]
            and report["verificaciones"]["sha256_modelo"] == registry["sha256_modelo"]
            and tuple(report["verificaciones"]["predictores"]) == V4.predictor_columns,
            "La evaluación no corresponde al candidato seleccionado",
        )
        runtime = {"python": platform.python_version()} | {
            key: version(package) for key, package in (
                ("pandas", "pandas"), ("scikit_learn", "scikit-learn"),
                ("numpy", "numpy"), ("scipy", "scipy"), ("joblib", "joblib"),
            )
        }
        _require(runtime == registry["versiones"], "Versiones distintas del entorno registrado")
        for recorded in (metadata["versiones"], evaluation["versiones_evaluacion"], report["versiones"]):
            _require(
                all(runtime.get(key) == value for key, value in recorded.items()),
                "Versiones distintas al entrenamiento o evaluación",
            )
        content = _verified_bytes(root, registry["modelo"], registry["sha256_modelo"])
        with warnings.catch_warnings():
            warnings.simplefilter("error", InconsistentVersionWarning)
            model = joblib.load(io.BytesIO(content))
        _require(
            isinstance(model, CalibratedClassifierCV)
            and isinstance(model.estimator, Pipeline)
            and isinstance(model.estimator.named_steps.get("classifier"), SVC),
            "El artefacto no contiene un SVM con pipeline y calibración",
        )
        _require(model_feature_names(model) == V4.predictor_columns, "Predictores inesperados")
        _require(
            list(model.classes_) == evaluation["verificaciones_prueba"]["clases_modelo"]
            and set(model.classes_) == {"AR", "MR", "BR"},
            "Clases inesperadas",
        )
        parameters = model.get_params()
        _require(
            all(parameters.get(key) == value for key, value in metadata["mejores_parametros"].items()),
            "Hiperparámetros inesperados",
        )
        return cls(model, registry["version_modelo"])

    def estimate(self, request: EstimateRequest) -> EstimateResponse:
        """Aplica el modelo guardado sin reglas adicionales ni probabilidades públicas."""

        values = request.model_dump()
        if values["ptog_2h_mg_dl"] is None:
            values["ptog_2h_mg_dl"] = np.nan
        frame = pd.DataFrame([values], columns=list(V4.predictor_columns))
        predicted = np.asarray(self.model.predict(frame))
        if predicted.shape != (1,) or predicted[0] not in {"AR", "MR", "BR"}:
            raise RuntimeError("Salida del modelo inválida")
        return EstimateResponse(categoria_riesgo=str(predicted[0]), estado_procesamiento="exitoso")
