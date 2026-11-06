"""Contrato JSON estricto para inferencia local, sin datos personales."""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StrictInt


Category = Literal["AR", "BR", "MR"]
FiniteNumber = Annotated[float, Field(strict=True, allow_inf_nan=False)]


class EstimateRequest(BaseModel):
    """Exige diez valores completos; la imputación no autoriza faltantes."""

    model_config = ConfigDict(extra="forbid", strict=True)

    edad_anios: StrictInt = Field(description="Edad en años enteros")
    sexo: Literal["F", "M"] = Field(description="Codificación original F/M")
    glucemia_ayuno_mg_dl: FiniteNumber = Field(description="Glucemia en ayunas, mg/dL")
    hba1c_porcentaje: FiniteNumber = Field(description="HbA1c, porcentaje (%)")
    ptog_2h_mg_dl: FiniteNumber = Field(description="Glucosa a las dos horas, mg/dL")
    insulina_ayuno_uU_ml: FiniteNumber = Field(description="Insulina en ayunas, µU/mL")
    colesterol_total_mg_dl: FiniteNumber = Field(description="Colesterol total, mg/dL")
    hdl_mg_dl: FiniteNumber = Field(description="HDL, mg/dL")
    ldl_mg_dl: FiniteNumber = Field(description="LDL, mg/dL")
    trigliceridos_mg_dl: FiniteNumber = Field(description="Triglicéridos, mg/dL")


class EstimateResponse(BaseModel):
    """Estimación operativa; las probabilidades no están calibradas."""

    categoria: Category
    probabilidades: dict[Category, FiniteNumber]
    version_modelo: str
    estado_procesamiento: Literal["exitoso"] = "exitoso"


class HealthResponse(BaseModel):
    listo: bool
    version_modelo: str | None
    estado_procesamiento: Literal["listo", "no_disponible"]
