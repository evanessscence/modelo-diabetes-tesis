"""Sirve el prototipo académico junto a la API en un mismo origen local."""

from pathlib import Path

from fastapi import Request
from fastapi.staticfiles import StaticFiles

from api.main import create_app


app = create_app()
app.mount("/demo", StaticFiles(directory=Path(__file__).resolve().parents[1] / "demo", html=True), name="demo")


@app.middleware("http")
async def demo_no_cache(request: Request, call_next):
    """Obliga al navegador a revalidar los archivos del demo para no usar versiones antiguas."""
    response = await call_next(request)
    if request.url.path.startswith("/demo"):
        response.headers["Cache-Control"] = "no-cache"
    return response
