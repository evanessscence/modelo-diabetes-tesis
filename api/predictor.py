"""Carga verificada e inferencia del pipeline seleccionado, sin entrenamiento."""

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
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import InconsistentVersionWarning
from sklearn.pipeline import Pipeline

from api.schemas import EstimateRequest, EstimateResponse
from src.data_loader import PREDICTOR_COLUMNS
from src.preprocessing import NUMERIC_PREDICTORS


# Valor publicado en version_modelo (respuestas de /estimar y /health).
VERSION_MODELO_PUBLICADA = "SVM"

ADVERTENCIA_DIAGNOSTICO = "Estimación de riesgo; no constituye un diagnóstico médico."


def imputation_warning(missing: list[str]) -> str:
    """Advertencia para estimaciones con pruebas imputadas por el pipeline."""
    count = len(missing)
    noun = "prueba imputada" if count == 1 else "pruebas imputadas"
    return (f"La estimación se generó con {count} {noun} con la mediana del "
            f"entrenamiento: {', '.join(missing)}. Interprete el resultado con mayor cautela.")


class ModelLoadError(RuntimeError):
    """La procedencia o compatibilidad del modelo no es verificable."""


def _local_path(root: Path, relative: str) -> Path:
    path = (root / relative).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ModelLoadError("Ruta fuera del proyecto")
    return path


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


class Predictor:
    """Conserva una única instancia en memoria durante la vida del servicio."""

    def __init__(self, model: Pipeline, model_version: str):
        self.model = model
        self.experiment_id = model_version  # Identificador real del artefacto verificado.
        self.version = VERSION_MODELO_PUBLICADA
        self.classes = list(model.classes_)

    @classmethod
    def load(cls, root: Path) -> "Predictor":
        """Verifica bytes, evaluación y versiones antes de deserializar."""
        selection = _read_json(root / "configs/random_forest_selection.json")
        if (selection.get("estado") != "seleccionado_para_integracion"
                or selection.get("evaluado_en_prueba_final") is not True):
            raise ModelLoadError("Selección o evaluación final pendiente")
        metadata = _read_json(_local_path(root, selection["metadatos"]))
        expected = selection["sha256_modelo"]
        if (metadata["id_experimento"] != selection["id_experimento"]
                or metadata["algoritmo"] != "RandomForestClassifier"
                or metadata["sha256_modelo"] != expected):
            raise ModelLoadError("Metadatos inconsistentes")
        content = _local_path(root, metadata["modelo"]).read_bytes()
        if hashlib.sha256(content).hexdigest() != expected:
            raise ModelLoadError("SHA-256 del modelo incorrecto")
        evidence = selection["evaluacion_final"]
        report_path = evidence["evidencias"]["metricas"]
        report_bytes = _local_path(root, report_path).read_bytes()
        if hashlib.sha256(report_bytes).hexdigest() != evidence["sha256_evidencias"][report_path]:
            raise ModelLoadError("SHA-256 de evaluación incorrecto")
        report = json.loads(report_bytes)
        if (report.get("evaluado_en_prueba_final") is not True
                or report["sha256_modelo"] != expected
                or report["id_experimento"] != selection["id_experimento"]):
            raise ModelLoadError("La evaluación corresponde a otro artefacto")
        runtime = {"python": platform.python_version(), "pandas": version("pandas"),
                   "scikit_learn": version("scikit-learn")}
        if runtime != metadata["versiones"]:
            raise ModelLoadError("Versiones distintas al entrenamiento")
        for package in ("numpy", "scipy", "joblib"):
            if version(package) != report["versiones"][package]:
                raise ModelLoadError("Versiones distintas a la evaluación verificada")
        with warnings.catch_warnings():
            warnings.simplefilter("error", InconsistentVersionWarning)
            model = joblib.load(io.BytesIO(content))
        if (not isinstance(model, Pipeline)
                or not isinstance(model.named_steps.get("classifier"), RandomForestClassifier)):
            raise ModelLoadError("Pipeline inesperado")
        if list(model.feature_names_in_) != list(PREDICTOR_COLUMNS):
            raise ModelLoadError("Entradas inesperadas")
        if (list(model.classes_) != selection["clases"]
                or len(model.classes_) != 3 or set(model.classes_) != {"AR", "BR", "MR"}):
            raise ModelLoadError("Clases inesperadas")
        if any(model.get_params()[k] != v for k, v in metadata["mejores_parametros"].items()):
            raise ModelLoadError("Hiperparámetros inesperados")
        return cls(model, selection["id_experimento"])

    def estimate(self, request: EstimateRequest) -> EstimateResponse:
        """Construye el DataFrame en orden y utiliza el preprocesamiento guardado."""
        frame = pd.DataFrame([request.model_dump()], columns=list(PREDICTOR_COLUMNS))
        # null -> NaN numérico, como en el entrenamiento; la imputación la hace el pipeline.
        frame[list(NUMERIC_PREDICTORS)] = frame[list(NUMERIC_PREDICTORS)].astype(float)
        missing = request.missing_lab_fields()
        warnings_text = [ADVERTENCIA_DIAGNOSTICO]
        if missing:
            warnings_text.append(imputation_warning(missing))
        out_of_range = request.out_of_range_warnings()
        warnings_text.extend(out_of_range.values())
        predicted = self.model.predict(frame)
        probabilities = np.asarray(self.model.predict_proba(frame), dtype=float)
        if (np.asarray(predicted).shape != (1,) or predicted[0] not in self.classes
                or probabilities.shape != (1, len(self.classes))
                or not np.isfinite(probabilities).all()
                or ((probabilities < 0) | (probabilities > 1)).any()
                or not np.allclose(probabilities.sum(axis=1), 1, atol=1e-6, rtol=0)):
            raise RuntimeError("Salida del modelo inválida")
        return EstimateResponse(
            categoria=str(predicted[0]),
            probabilidades=dict(zip(self.classes, probabilities[0].tolist(), strict=True)),
            version_modelo=self.version,
            variables_imputadas=missing,
            advertencias=warnings_text,
            variables_fuera_de_rango=list(out_of_range),
        )
