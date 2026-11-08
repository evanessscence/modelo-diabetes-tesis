"""Servicio FastAPI v2. No entrena ni ejecuta scripts de entrenamiento.

Arranque local: uvicorn api.v2.main:app --host 127.0.0.1 --port 8001 --workers 1
"""

import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from api.v2.predictor import PredictorV2
from api.v2.schemas import EstimateRequestV2, EstimateResponseV2, HealthResponseV2

PROJECT_ROOT = Path(__file__).resolve().parents[2]
logger = logging.getLogger(__name__)


def create_app(project_root: Path = PROJECT_ROOT) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.predictor = None
        try:
            app.state.predictor = PredictorV2.load(project_root)
        except Exception:
            logger.error("Modelo v2 no disponible: falló la carga o verificación")
        yield
        app.state.predictor = None

    app = FastAPI(title="LabDiabetes — inferencia v2", version="2.0.0", lifespan=lifespan)

    @app.exception_handler(RequestValidationError)
    async def validation_error(request: Request, exc: RequestValidationError):
        fields = EstimateRequestV2.model_fields
        if any(item["type"] == "json_invalid" for item in exc.errors()):
            # JSON sintácticamente inválido: 400 (Tabla 6); el contenido inválido es 422.
            return JSONResponse(status_code=400, content={"estado": "rechazada", "error": "JSON mal formado"})
        details = []
        for item in exc.errors():
            field = next((x for x in item["loc"] if isinstance(x, str) and x != "body"), None)
            details.append({"campo": field or "solicitud", "tipo": item["type"],
                            "conocido": field in fields if field else False})
        return JSONResponse(status_code=422, content={"estado": "rechazada", "error": "Solicitud inválida",
                                                      "detalles": details})

    @app.get("/api/v2/health", response_model=HealthResponseV2)
    def health(request: Request):
        p = request.app.state.predictor
        body = HealthResponseV2(listo=p is not None, version_modelo=p.version if p else None,
                                estado="listo" if p else "no_disponible")
        return JSONResponse(status_code=200 if p else 503, content=body.model_dump())

    @app.post("/api/v2/estimaciones", response_model=EstimateResponseV2)
    def estimate(data: EstimateRequestV2, request: Request):
        p = request.app.state.predictor
        if p is None:
            return JSONResponse(status_code=503, content={"estado": "fallida", "error": "Modelo no disponible"})
        try:
            return p.estimate(data)
        except Exception:
            logger.error("Fallo de inferencia v2; solicitud omitida del registro")
            return JSONResponse(status_code=500, content={"estado": "fallida",
                                                          "error": "No se pudo procesar la solicitud"})

    return app


# La variable LABDIABETES_V2_ROOT permite apuntar a otra raíz (pruebas de modelo no disponible).
app = create_app(Path(os.environ.get("LABDIABETES_V2_ROOT", PROJECT_ROOT)))
