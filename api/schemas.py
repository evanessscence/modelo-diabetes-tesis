"""Contrato de inferencia v4: ocho predictores, sin variables de etiquetado."""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StrictInt


Category = Literal["AR", "MR", "BR"]
FiniteNumber = Annotated[float, Field(strict=True, allow_inf_nan=False)]

# Límites técnicos ya documentados por el equipo en modelos-v2,
# docs/v2/DECISIONES_V2.md §6 (commit 4be47fb). No clasifican el riesgo.
TECHNICAL_LIMITS = {
    "edad_anios": (18, 120),
    "ptog_2h_mg_dl": (20, 1000),
    "insulina_ayuno_uU_ml": (0.1, 500),
    "colesterol_total_mg_dl": (50, 1000),
    "hdl_mg_dl": (5, 250),
    "ldl_mg_dl": (10, 500),
    "trigliceridos_mg_dl": (10, 5000),
}


def _limits(name: str, description: str):
    """Declara límites de aceptación, independientes de la clasificación."""

    low, high = TECHNICAL_LIMITS[name]
    return Field(ge=low, le=high, description=description)


class EstimateRequest(BaseModel):
    """PTOG puede omitirse: el pipeline guardado aplica su propia imputación."""

    model_config = ConfigDict(extra="forbid", strict=True)

    edad_anios: StrictInt = _limits("edad_anios", "Edad en años enteros")
    sexo: Literal["F", "M"]
    ptog_2h_mg_dl: FiniteNumber | None = Field(
        default=None, ge=TECHNICAL_LIMITS["ptog_2h_mg_dl"][0],
        le=TECHNICAL_LIMITS["ptog_2h_mg_dl"][1],
        description="Glucosa a las dos horas, mg/dL; opcional",
    )
    insulina_ayuno_uU_ml: FiniteNumber = _limits("insulina_ayuno_uU_ml", "Insulina, µU/mL")
    colesterol_total_mg_dl: FiniteNumber = _limits("colesterol_total_mg_dl", "Colesterol total, mg/dL")
    hdl_mg_dl: FiniteNumber = _limits("hdl_mg_dl", "Colesterol HDL, mg/dL")
    ldl_mg_dl: FiniteNumber = _limits("ldl_mg_dl", "Colesterol LDL, mg/dL")
    trigliceridos_mg_dl: FiniteNumber = _limits("trigliceridos_mg_dl", "Triglicéridos, mg/dL")


class EstimateResponse(BaseModel):
    """Categoría operativa del modelo; no constituye un diagnóstico."""

    categoria_riesgo: Category | None = None
    estado_procesamiento: Literal["exitoso", "error"]
    error: str | None = None


class HealthResponse(BaseModel):
    listo: bool
    version_modelo: str | None
    estado_procesamiento: Literal["listo", "no_disponible"]
