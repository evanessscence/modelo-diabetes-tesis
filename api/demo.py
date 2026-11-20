"""Sirve el prototipo académico junto a la API en un mismo origen local."""

from pathlib import Path

from fastapi.staticfiles import StaticFiles

from api.main import create_app


app = create_app()
app.mount("/demo", StaticFiles(directory=Path(__file__).resolve().parents[1] / "demo", html=True), name="demo")
