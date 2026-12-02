"""API de inferencia v4. Arranque: python -m uvicorn api.main:app."""

import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from api.predictor import Predictor
from api.schemas import EstimateRequest, EstimateResponse, HealthResponse


PROJECT_ROOT = Path(__file__).resolve().parents[1]
logger = logging.getLogger(__name__)


def _error(status_code: int, message: str) -> JSONResponse:
    body = EstimateResponse(estado_procesamiento="error", error=message)
    return JSONResponse(status_code=status_code, content=body.model_dump())


def create_app(project_root: Path = PROJECT_ROOT) -> FastAPI:
    """Carga una vez por proceso y deja el servicio no disponible ante fallos."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.predictor = None
        try:
            app.state.predictor = Predictor.load(project_root)
        except Exception:
            logger.error("Modelo no disponible: falló la carga o verificación de inicio")
        yield
        app.state.predictor = None

    app = FastAPI(
        title="LabDiabetes", version="4.0.0", lifespan=lifespan,
        description="Estimación de categorías operativas; no constituye un diagnóstico médico.",
    )

    @app.exception_handler(RequestValidationError)
    async def validation_error(request: Request, exc: RequestValidationError):
        # No reflejar valores ni nombres de campos arbitrarios enviados por el cliente.
        if any(item["type"] == "json_invalid" for item in exc.errors()):
            return _error(400, "JSON mal formado")
        return _error(422, "Solicitud inválida; revise los campos y límites del contrato")

    @app.get("/health", response_model=HealthResponse)
    def health(request: Request):
        predictor = getattr(request.app.state, "predictor", None)
        body = HealthResponse(
            listo=predictor is not None,
            version_modelo=predictor.version if predictor else None,
            estado_procesamiento="listo" if predictor else "no_disponible",
        )
        headers = {"X-Model-Version": predictor.version} if predictor else None
        return JSONResponse(
            status_code=200 if predictor else 503, content=body.model_dump(), headers=headers,
        )

    @app.post(
        "/estimar", response_model=EstimateResponse,
        responses={
            code: {"model": EstimateResponse}
            for code in (400, 422, 500, 503)
        },
    )
    def estimate(data: EstimateRequest, request: Request, response: Response):
        predictor = getattr(request.app.state, "predictor", None)
        if predictor is None:
            return _error(503, "Modelo no disponible")
        try:
            result = predictor.estimate(data)
        except Exception:
            request.app.state.predictor = None
            logger.error("Fallo de inferencia; solicitud omitida del registro")
            return _error(500, "No se pudo procesar la solicitud")
        response.headers["X-Model-Version"] = predictor.version
        return result

    return app


app = create_app()
