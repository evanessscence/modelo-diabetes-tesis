"""Cuenta en cuántos registros de la prueba NHANES v2 se activa el piso de seguridad.

Usa el mismo código de la API (``PredictorV2.estimate``) sobre el modelo
congelado; no reentrena ni recalcula métricas de desempeño.

    conda run -n tesis-diabetes python -m scripts.activacion_piso_v2
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import pandas as pd

from api.v2.predictor import PredictorV2
from api.v2.schemas import EstimateRequestV2
from src.data_loader import V2_REQUIRED_COLUMNS
from src.training_v2 import PROJECT_ROOT, load_partition

SALIDA = PROJECT_ROOT / "results/v2/piso_seguridad"


def contar(predictor: PredictorV2, datos: pd.DataFrame) -> dict:
    tipos, criterios, transiciones = Counter(), Counter(), Counter()
    for _, fila in datos.iterrows():
        payload = {c: (int(fila[c]) if c == "edad_anios" else fila[c] if c == "sexo" else float(fila[c])) for c in V2_REQUIRED_COLUMNS}
        if not pd.isna(fila["ptog_2h_mg_dl"]):
            payload["ptog_2h_mg_dl"] = float(fila["ptog_2h_mg_dl"])
        r = predictor.estimate(EstimateRequestV2(**payload))
        if r.regla_aplicada:
            tipos["piso_activado_eleva"] += 1
            criterios[r.regla_aplicada] += 1
            transiciones[f"{r.categoria_modelo}->{r.categoria_final}"] += 1
        elif r.categoria_modelo != r.categoria_criterio_clinico:
            tipos["modelo_mayor_que_regla_se_conserva_modelo"] += 1
            transiciones[f"modelo {r.categoria_modelo} / regla {r.categoria_criterio_clinico}"] += 1
        else:
            tipos["concordante"] += 1
    return {"registros": int(len(datos)), "tipos": dict(tipos), "criterios_que_elevaron": dict(criterios),
            "transiciones": dict(transiciones)}


if __name__ == "__main__":
    predictor = PredictorV2.load(PROJECT_ROOT)
    resultado = {"modelo": predictor.version, "prueba_nhanes_v2": contar(predictor, load_partition(PROJECT_ROOT, "prueba"))}
    SALIDA.mkdir(parents=True, exist_ok=True)
    (SALIDA / "activacion_prueba_nhanes.json").write_text(json.dumps(resultado, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(resultado, indent=2, ensure_ascii=False))
