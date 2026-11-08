"""Contrato JSON de la API v2: nueve variables obligatorias y PTOG opcional.

Los límites de aceptación son LÍMITES TÉCNICOS DE PLAUSIBILIDAD, decididos por
el equipo: solo rechazan datos imposibles o mal digitados. No son criterios
clínicos ni umbrales de clasificación, y contienen todos los valores observados
en NHANES 2013–2023 (ver ``docs/v2/DECISIONES_V2.md``). Un valor dentro del
límite técnico pero fuera del rango de entrenamiento se acepta con advertencia
de extrapolación.
"""

from datetime import datetime
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StrictInt

Category = Literal["AR", "MR", "BR"]
RANGE_STATUS = "límite técnico de plausibilidad (decisión del equipo; no es criterio clínico)"

# (mínimo, máximo) inclusivos. HbA1c (2.5) e insulina (0.1) se bajaron respecto de
# la propuesta inicial (3 y 0.5) porque NHANES contiene 2.8 % y 0.14 µU/mL.
TECHNICAL_LIMITS: dict[str, tuple[float, float]] = {
    "edad_anios": (18, 120),
    "glucemia_ayuno_mg_dl": (20, 1000),
    "hba1c_porcentaje": (2.5, 20),
    "insulina_ayuno_uU_ml": (0.1, 500),
    "colesterol_total_mg_dl": (50, 1000),
    "hdl_mg_dl": (5, 250),
    "ldl_mg_dl": (10, 500),
    "trigliceridos_mg_dl": (10, 5000),
    "ptog_2h_mg_dl": (20, 1000),
}


def _number(field: str, description: str):
    low, high = TECHNICAL_LIMITS[field]
    return Annotated[float, Field(strict=True, allow_inf_nan=False, ge=low, le=high,
                                  description=f"{description}. Límite [{low}, {high}], {RANGE_STATUS}")]


class EstimateRequestV2(BaseModel):
    """Nueve variables obligatorias (sin null) y PTOG opcional."""

    model_config = ConfigDict(extra="forbid", strict=True)

    id_solicitud: str | None = Field(default=None, min_length=1, max_length=64, pattern=r"^[A-Za-z0-9_.:-]+$",
                                     description="Identificador de trazabilidad; si se omite, la API lo genera")
    edad_anios: Annotated[StrictInt, Field(ge=18, le=120, description=f"Edad en años. Límite [18, 120], {RANGE_STATUS}")]
    sexo: Literal["F", "M"]
    glucemia_ayuno_mg_dl: _number("glucemia_ayuno_mg_dl", "Glucemia en ayunas, mg/dL")
    hba1c_porcentaje: _number("hba1c_porcentaje", "HbA1c, %")
    insulina_ayuno_uU_ml: _number("insulina_ayuno_uU_ml", "Insulina en ayunas, µU/mL")
    colesterol_total_mg_dl: _number("colesterol_total_mg_dl", "Colesterol total, mg/dL")
    hdl_mg_dl: _number("hdl_mg_dl", "Colesterol HDL, mg/dL")
    ldl_mg_dl: _number("ldl_mg_dl", "Colesterol LDL, mg/dL")
    trigliceridos_mg_dl: _number("trigliceridos_mg_dl", "Triglicéridos, mg/dL")
    ptog_2h_mg_dl: _number("ptog_2h_mg_dl", "Glucosa 2 h PTOG, mg/dL; opcional, no es entrada del modelo") | None = None


class EstimateResponseV2(BaseModel):
    id_solicitud: str
    estado: Literal["completada"] = "completada"
    score_estimado: dict[Category, float] = Field(
        description="Score por clase del modelo (no es probabilidad clínica validada; no incorpora PTOG)")
    categoria_modelo: Category
    categoria_final: Category = Field(description="Mayor riesgo entre categoria_modelo y categoria_criterio_clinico")
    categoria_criterio_clinico: Category = Field(description="Categoría según la regla de la especialista (Tabla 1, con PTOG si existe)")
    regla_aplicada: str | None = Field(
        description="Criterios clínicos que elevaron la categoría del modelo, separados por coma; null si no la elevaron")
    version_modelo: str
    fecha_estimacion: datetime
    advertencias: list[str] = []
    aviso: str = "Estimación de riesgo; no constituye un diagnóstico."


class HealthResponseV2(BaseModel):
    listo: bool
    version_modelo: str | None
    estado: Literal["listo", "no_disponible"]
