"""Arranque y detención de la API v2 con uvicorn real, para pruebas de punta a punta."""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

import httpx

PROJECT_ROOT = Path(__file__).resolve().parents[1]


@contextmanager
def servidor(puerto: int = 8001, raiz_modelo: Path | None = None, espera_s: float = 60):
    """Levanta ``uvicorn api.v2.main:app`` en 127.0.0.1 y espera a que responda /health.

    ``raiz_modelo`` cambia la raíz que usa la API para cargar el modelo
    (``LABDIABETES_V2_ROOT``); una carpeta vacía simula modelo no disponible.
    """
    entorno = os.environ | {"PYTHONDONTWRITEBYTECODE": "1"}
    if raiz_modelo is not None:
        entorno["LABDIABETES_V2_ROOT"] = str(raiz_modelo)
    log = tempfile.NamedTemporaryFile(prefix="uvicorn_v2_", suffix=".log", delete=False)
    proceso = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "api.v2.main:app", "--host", "127.0.0.1",
         "--port", str(puerto), "--workers", "1", "--no-access-log"],
        cwd=PROJECT_ROOT, env=entorno, stdout=log, stderr=subprocess.STDOUT,
    )
    url = f"http://127.0.0.1:{puerto}"
    try:
        limite = time.monotonic() + espera_s
        while True:
            if proceso.poll() is not None:
                raise RuntimeError(f"uvicorn terminó al iniciar; ver {log.name}")
            try:
                if httpx.get(f"{url}/api/v2/health", timeout=1).status_code in (200, 503):
                    break
            except httpx.TransportError:
                pass
            if time.monotonic() > limite:
                raise TimeoutError("La API v2 no respondió a tiempo")
            time.sleep(0.25)
        yield url
    finally:
        proceso.terminate()
        try:
            proceso.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proceso.kill()
        log.close()
