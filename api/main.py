"""Servicio local FastAPI para el modelo seleccionado y evaluado."""

import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from api.predictor import Predictor
from api.schemas import EstimateRequest, EstimateResponse, HealthResponse


PROJECT_ROOT = Path(__file__).resolve().parents[1]
logger = logging.getLogger(__name__)


def create_app(project_root: Path = PROJECT_ROOT) -> FastAPI:
    """Carga una vez por proceso; un fallo deja ambos endpoints no disponibles."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.predictor = None
        try:
            app.state.predictor = Predictor.load(project_root)
        except Exception:
            # Sin excepción ni contenido de archivos: no exponer información clínica.
            logger.error("Modelo no disponible: falló la carga o verificación de inicio")
        yield
        app.state.predictor = None

    app = FastAPI(title="LabDiabetes — inferencia local", version="1.0.0", lifespan=lifespan)

    @app.exception_handler(RequestValidationError)
    async def validation_error(request: Request, exc: RequestValidationError):
        # FastAPI incluye input en sus errores por defecto; aquí se omiten valores.
        errors = []
        fields = EstimateRequest.model_fields
        for item in exc.errors():
            field = next((x for x in item["loc"] if isinstance(x, str) and x in fields), None)
            errors.append({"campo": field or "solicitud", "tipo": item["type"]})
        return JSONResponse(status_code=422, content={
            "estado_procesamiento": "error", "error": "Solicitud inválida",
            "detalles": errors,
        })

    @app.get("/health", response_model=HealthResponse)
    def health(request: Request):
        predictor = getattr(request.app.state, "predictor", None)
        result = HealthResponse(
            listo=predictor is not None,
            version_modelo=predictor.version if predictor else None,
            estado_procesamiento="listo" if predictor else "no_disponible",
        )
        return JSONResponse(status_code=200 if predictor else 503, content=result.model_dump())

    @app.post("/estimar", response_model=EstimateResponse)
    def estimate(data: EstimateRequest, request: Request):
        predictor = getattr(request.app.state, "predictor", None)
        if predictor is None:
            return JSONResponse(status_code=503, content={
                "estado_procesamiento": "error", "error": "Modelo no disponible",
            })
        try:
            return predictor.estimate(data)
        except Exception:
            request.app.state.predictor = None
            logger.error("Fallo de inferencia; solicitud omitida del registro")
            return JSONResponse(status_code=500, content={
                "estado_procesamiento": "error", "error": "No se pudo procesar la solicitud",
            })

    return app


app = create_app()
