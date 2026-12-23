"""Contrato JSON estricto para inferencia local, sin datos personales."""

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Annotated, Literal
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import BaseModel, ConfigDict, Field, StrictInt, field_validator, model_validator
from pydantic_core import PydanticCustomError

from src.data_loader import LAB_COLUMNS


Category = Literal["AR", "BR", "MR"]
FiniteNumber = Annotated[float, Field(strict=True, allow_inf_nan=False)]
OptionalLab = FiniteNumber | None

SIN_LABORATORIO = "sin_resultados_laboratorio"
try:
    ZONA_HORARIA = ZoneInfo("America/Managua")
except ZoneInfoNotFoundError:  # Sistemas sin base tz: Nicaragua usa UTC-06:00 sin horario de verano.
    ZONA_HORARIA = timezone(timedelta(hours=-6), "America/Managua")


def fecha_actual() -> datetime:
    """Fecha y hora de la estimación en America/Managua, con precisión de segundos."""
    return datetime.now(ZONA_HORARIA).replace(microsecond=0)


MENSAJE_SIN_LABORATORIO = (
    "Se requiere al menos un resultado de laboratorio para generar la estimación"
)
VALOR_NO_POSITIVO = "valor_no_positivo"
# Errores de regla cuyo mensaje se devuelve en "error" (no incluyen valores recibidos).
TIPOS_CON_MENSAJE = (SIN_LABORATORIO, VALOR_NO_POSITIVO)

# Rangos de referencia: Tabla 20 de la tesis (v4dataset_NHANES_entrenamiento.csv,
# 9 876 registros). Solo generan advertencias; ver configs/rangos_referencia_laboratorio.json.
RANGOS_PATH = Path(__file__).resolve().parents[1] / "configs/rangos_referencia_laboratorio.json"
RANGOS_REFERENCIA: dict[str, dict] = json.loads(
    RANGOS_PATH.read_text(encoding="utf-8"))["rangos"]
if set(RANGOS_REFERENCIA) != set(LAB_COLUMNS):
    raise RuntimeError("Los rangos de referencia no cubren exactamente las pruebas del contrato")


def _numero(value: float) -> str:
    """Formato compacto: 600.0 -> '600', 0.14 -> '0.14'."""
    return f"{value:g}"


class EstimateRequest(BaseModel):
    """Edad y sexo obligatorios; las pruebas de laboratorio admiten null.

    Las pruebas ausentes las imputa el pipeline guardado con la mediana del
    entrenamiento. Se exige al menos una prueba con valor.
    """

    model_config = ConfigDict(extra="forbid", strict=True)

    edad_anios: StrictInt = Field(description="Edad en años enteros")
    sexo: Literal["F", "M"] = Field(description="Codificación original F/M")
    glucemia_ayuno_mg_dl: OptionalLab = Field(None, description="Glucemia en ayunas, mg/dL")
    hba1c_porcentaje: OptionalLab = Field(None, description="HbA1c, porcentaje (%)")
    ptog_2h_mg_dl: OptionalLab = Field(None, description="Glucosa a las dos horas, mg/dL")
    insulina_ayuno_uU_ml: OptionalLab = Field(None, description="Insulina en ayunas, µU/mL")
    colesterol_total_mg_dl: OptionalLab = Field(None, description="Colesterol total, mg/dL")
    hdl_mg_dl: OptionalLab = Field(None, description="HDL, mg/dL")
    ldl_mg_dl: OptionalLab = Field(None, description="LDL, mg/dL")
    trigliceridos_mg_dl: OptionalLab = Field(None, description="Triglicéridos, mg/dL")

    @field_validator(*LAB_COLUMNS)
    @classmethod
    def require_positive_lab(cls, value: float | None, info) -> float | None:
        """Un resultado de laboratorio enviado debe ser mayor que 0; null se imputa."""
        if value is not None and value <= 0:
            raise PydanticCustomError(
                VALOR_NO_POSITIVO, "El valor de {prueba} debe ser mayor que 0",
                {"prueba": RANGOS_REFERENCIA[info.field_name]["nombre"]})
        return value

    @model_validator(mode="after")
    def require_one_lab_result(self) -> "EstimateRequest":
        """Rechaza solicitudes que solo contienen edad y sexo."""
        if all(getattr(self, name) is None for name in LAB_COLUMNS):
            raise PydanticCustomError(SIN_LABORATORIO, MENSAJE_SIN_LABORATORIO)
        return self

    def missing_lab_fields(self) -> list[str]:
        """Pruebas recibidas como null u omitidas, en el orden del contrato."""
        return [name for name in LAB_COLUMNS if getattr(self, name) is None]

    def out_of_range_warnings(self) -> dict[str, str]:
        """Pruebas con valor fuera del rango de referencia y su advertencia."""
        warnings: dict[str, str] = {}
        for name in LAB_COLUMNS:
            value = getattr(self, name)
            ref = RANGOS_REFERENCIA[name]
            if value is not None and not ref["minimo"] <= value <= ref["maximo"]:
                warnings[name] = (
                    f"{ref['nombre']} = {_numero(value)} {ref['unidad']} está fuera del rango "
                    f"observado en los datos de entrenamiento ({_numero(ref['minimo'])}–"
                    f"{_numero(ref['maximo'])} {ref['unidad']}). "
                    "Interprete el resultado con mayor cautela.")
        return warnings


class EstimateResponse(BaseModel):
    """Estimación operativa; las probabilidades no están calibradas."""

    categoria: Category
    probabilidades: dict[Category, FiniteNumber]
    version_modelo: str
    estado_procesamiento: Literal["exitoso"] = "exitoso"
    variables_imputadas: list[str] = Field(
        default_factory=list, description="Pruebas recibidas como null e imputadas")
    advertencias: list[str] = Field(
        min_length=1, description="La primera es siempre la advertencia de no diagnóstico")
    variables_fuera_de_rango: list[str] = Field(
        default_factory=list, description="Pruebas fuera del rango de referencia (Tabla 20)")
    fecha_estimacion: datetime = Field(
        default_factory=fecha_actual, description="ISO 8601, zona America/Managua (UTC-06:00)")


class ErrorDetail(BaseModel):
    campo: str
    tipo: str


class ErrorResponse(BaseModel):
    """Error sin estimación; nunca incluye los valores recibidos."""

    estado_procesamiento: Literal["error"] = "error"
    error: str
    detalles: list[ErrorDetail] | None = None
    fecha_estimacion: datetime = Field(
        default_factory=fecha_actual, description="ISO 8601, zona America/Managua (UTC-06:00)")


class HealthResponse(BaseModel):
    listo: bool
    version_modelo: str | None
    estado_procesamiento: Literal["listo", "no_disponible"]
