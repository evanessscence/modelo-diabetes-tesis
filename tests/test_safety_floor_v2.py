"""Piso de seguridad clínico de la API v2: la regla eleva, nunca baja."""

from itertools import product

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from api.v2.main import PROJECT_ROOT, create_app
from api.v2.predictor import PredictorV2, apply_safety_floor
from src.data_loader import (
    RISK_ORDER, V2_DATASET_PATH, clinical_rule_v2,
)

URL = "/api/v2/estimaciones"
BR = {"edad_anios": 40, "sexo": "F", "glucemia_ayuno_mg_dl": 90.0, "hba1c_porcentaje": 5.0,
      "insulina_ayuno_uU_ml": 8.0, "colesterol_total_mg_dl": 180.0, "hdl_mg_dl": 55.0,
      "ldl_mg_dl": 65.0, "trigliceridos_mg_dl": 100.0}


# --- Lógica pura -------------------------------------------------------------

@pytest.mark.parametrize("model, rule", list(product(RISK_ORDER, RISK_ORDER)))
def test_floor_never_lowers_and_takes_max(model, rule):
    final, applied, warning = apply_safety_floor(model, rule, ["criterio"] if rule != "BR" else [])
    assert final == max(model, rule, key=RISK_ORDER.get)
    assert RISK_ORDER[final] >= RISK_ORDER[model]
    assert (applied is not None) == (RISK_ORDER[rule] > RISK_ORDER[model])
    assert (warning is None) == (model == rule)


def test_floor_lists_all_criteria_and_ptog_message():
    final, applied, warning = apply_safety_floor("BR", "MR", ["colesterol_total_mayor_200", "ldl_mayor_70"])
    assert (final, applied) == ("MR", "colesterol_total_mayor_200,ldl_mayor_70") and "umbral clínico" in warning
    final, applied, warning = apply_safety_floor("MR", "AR", ["ptog_mayor_140"])
    assert (final, applied) == ("AR", "ptog_mayor_140") and "PTOG" in warning


@pytest.mark.parametrize("changes, category, criteria", [
    ({}, "BR", []),
    ({"glucemia_ayuno_mg_dl": 100}, "AR", ["glucemia_mayor_igual_100"]),
    ({"hba1c_porcentaje": 5.6, "ptog_2h_mg_dl": 150}, "AR", ["hba1c_mayor_igual_5_6", "ptog_mayor_140"]),
    ({"ptog_2h_mg_dl": 139.9}, "BR", []),
    ({"ptog_2h_mg_dl": None}, "BR", []),
    ({"colesterol_total_mg_dl": 201, "ldl_mg_dl": 71}, "MR", ["colesterol_total_mayor_200", "ldl_mayor_70"]),
    ({"hdl_mg_dl": 49.9, "ptog_2h_mg_dl": 120}, "MR", ["hdl_menor_50"]),  # Interpretación B
])
def test_clinical_rule_categories_and_criteria(changes, category, criteria):
    assert clinical_rule_v2(BR | changes) == (category, criteria)


def test_clinical_rule_matches_v2_labels():
    data = pd.read_csv(PROJECT_ROOT / V2_DATASET_PATH, sep=";")
    for row in data.to_dict("records"):
        values = {k: (None if pd.isna(v) else v) for k, v in row.items()}
        assert clinical_rule_v2(values)[0] == row["etiqueta_con_ptog"]
        assert clinical_rule_v2(values | {"ptog_2h_mg_dl": None})[0] == row["etiqueta_modelo"]


# --- API con el modelo seleccionado -----------------------------------------

@pytest.fixture(scope="module")
def client():
    predictor = PredictorV2.load(PROJECT_ROOT)
    app = create_app()
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(PredictorV2, "load", lambda root: predictor)
        with TestClient(app) as connection:
            yield connection


@pytest.mark.parametrize("changes, model, final, applied", [
    # Modelo por debajo de la regla: el piso eleva (casos de límite documentados en PRUEBAS_E2E_V2.md).
    ({"colesterol_total_mg_dl": 201.0}, "BR", "MR", "colesterol_total_mayor_200"),
    ({"colesterol_total_mg_dl": 200.1}, "BR", "MR", "colesterol_total_mayor_200"),
    ({"insulina_ayuno_uU_ml": 10.01}, "BR", "MR", "insulina_mayor_10"),
    ({"hdl_mg_dl": 49.9}, "BR", "MR", "hdl_menor_50"),
    ({"ldl_mg_dl": 70.1}, "BR", "MR", "ldl_mayor_70"),
    ({"ptog_2h_mg_dl": 140.0}, "BR", "AR", "ptog_mayor_140"),
    ({"ldl_mg_dl": 120.0, "ptog_2h_mg_dl": 160.0}, "MR", "AR", "ptog_mayor_140"),
    # Modelo por encima de la regla: se conserva el modelo, sin regla aplicada.
    ({"glucemia_ayuno_mg_dl": 99.9}, "AR", "AR", None),
    ({"hba1c_porcentaje": 5.59}, "AR", "AR", None),
    ({"trigliceridos_mg_dl": 150.0}, "MR", "MR", None),
    # Concordancia: sin advertencia ni regla.
    ({}, "BR", "BR", None),
    ({"glucemia_ayuno_mg_dl": 112.0, "ptog_2h_mg_dl": 180.0}, "AR", "AR", None),
])
def test_api_floor_by_discordance_type(client, changes, model, final, applied):
    body = client.post(URL, json=BR | changes).json()
    rule = clinical_rule_v2(BR | changes)[0]
    assert body["categoria_modelo"] == model and body["categoria_criterio_clinico"] == rule
    assert body["categoria_final"] == final and body["regla_aplicada"] == applied
    assert RISK_ORDER[body["categoria_final"]] >= max(RISK_ORDER[model], RISK_ORDER[rule])
    discordance = [w for w in body["advertencias"] if "criterio clínico" in w or "PTOG" in w]
    assert bool(discordance) == (model != rule)
