"""Pruebas funcionales de la API v2 con entradas artificiales.

Corresponden a los casos API01–API15 del plan de pruebas, con API05 ajustado:
PTOG es un campo opcional aceptado; otros campos desconocidos se rechazan.
"""

import json

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.pipeline import Pipeline

from api.v2.main import PROJECT_ROOT, create_app
from api.v2.predictor import PredictorV2
from api.v2.schemas import TECHNICAL_LIMITS
from src.data_loader import RISK_ORDER, V2_REQUIRED_COLUMNS, clinical_rule_v2
from src.training_v2 import load_partition

EXAMPLE = {
    "edad_anios": 40, "sexo": "F", "glucemia_ayuno_mg_dl": 90, "hba1c_porcentaje": 5.0,
    "insulina_ayuno_uU_ml": 8, "colesterol_total_mg_dl": 180, "hdl_mg_dl": 55,
    "ldl_mg_dl": 65, "trigliceridos_mg_dl": 100,
}
URL = "/api/v2/estimaciones"


@pytest.fixture(scope="module")
def predictor():
    return PredictorV2.load(PROJECT_ROOT)


@pytest.fixture
def client(predictor, monkeypatch):
    monkeypatch.setattr(PredictorV2, "load", lambda root: predictor)
    monkeypatch.setattr(Pipeline, "fit", lambda *a, **k: (_ for _ in ()).throw(AssertionError("sin fit")))
    with TestClient(create_app()) as connection:
        yield connection


def _direct(predictor, payload):
    frame = pd.DataFrame([{c: payload[c] for c in V2_REQUIRED_COLUMNS}])
    return predictor.model.predict(frame)[0], predictor.model.predict_proba(frame)[0]


def test_valid_request_contract(client, predictor):  # API01, API13, API14
    response = client.post(URL, json=EXAMPLE | {"id_solicitud": "lab-001"})
    assert response.status_code == 200
    body = response.json()
    assert set(body) == {"id_solicitud", "estado", "score_estimado", "categoria_modelo", "categoria_final",
                         "categoria_criterio_clinico", "regla_aplicada", "version_modelo", "fecha_estimacion", "advertencias", "aviso"}
    category, scores = _direct(predictor, EXAMPLE)
    assert body["id_solicitud"] == "lab-001" and body["estado"] == "completada"
    assert body["categoria_modelo"] == category == body["categoria_final"]
    assert body["score_estimado"] == dict(zip(predictor.classes, map(float, scores)))
    assert body["version_modelo"] == predictor.version and body["version_modelo"].startswith("v2-")
    assert abs(sum(body["score_estimado"].values()) - 1) < 1e-6


def test_generates_request_id(client):
    assert client.post(URL, json=EXAMPLE).json()["id_solicitud"]


@pytest.mark.parametrize("field", list(EXAMPLE))
def test_missing_or_null_required_rejected(client, field):  # API03
    payload = EXAMPLE.copy(); payload.pop(field)
    response = client.post(URL, json=payload)
    assert response.status_code == 422 and response.json()["detalles"][0]["campo"] == field
    assert client.post(URL, json=EXAMPLE | {field: None}).status_code == 422


@pytest.mark.parametrize("payload", [EXAMPLE, EXAMPLE | {"ptog_2h_mg_dl": None}])
def test_ptog_absent(client, payload):  # API05 ajustado: PTOG opcional
    body = client.post(URL, json=payload).json()
    assert body["regla_aplicada"] is None and body["categoria_final"] == body["categoria_modelo"]


def test_ptog_below_140(client):
    without = client.post(URL, json=EXAMPLE).json()
    body = client.post(URL, json=EXAMPLE | {"ptog_2h_mg_dl": 139.9}).json()
    assert body["regla_aplicada"] is None and body["categoria_final"] == body["categoria_modelo"]
    assert body["score_estimado"] == without["score_estimado"]  # PTOG no entra al modelo


@pytest.mark.parametrize("ptog", [140, 180])
def test_ptog_at_or_above_140(client, ptog):
    body = client.post(URL, json=EXAMPLE | {"ptog_2h_mg_dl": ptog}).json()
    assert body["categoria_modelo"] == "BR"
    assert body["categoria_final"] == "AR" and body["regla_aplicada"] == "ptog_mayor_140"


@pytest.mark.parametrize("field", list(TECHNICAL_LIMITS))
def test_out_of_technical_limit_rejected(client, field):  # API04
    low, high = TECHNICAL_LIMITS[field]
    for value in (low - 1, high + 1):
        value = int(value) if field == "edad_anios" else value
        response = client.post(URL, json=EXAMPLE | {field: value})
        assert response.status_code == 422 and response.json()["detalles"][0]["campo"] == field


@pytest.mark.parametrize("changes", [{"nombre": "X"}, {"seqn": 1}, {"ptog": 150}, {"glucosa_azar_mg_dl": 120}])
def test_unknown_field_rejected(client, changes):  # API05: solo PTOG es opcional aceptado
    assert client.post(URL, json=EXAMPLE | changes).status_code == 422


@pytest.mark.parametrize("changes", [{"edad_anios": "40"}, {"edad_anios": 40.5}, {"sexo": "f"},
                                     {"hba1c_porcentaje": True}, {"ldl_mg_dl": "65"}])
def test_invalid_types_rejected(client, changes):  # API04
    assert client.post(URL, json=EXAMPLE | changes).status_code == 422


def test_malformed_and_nonfinite_rejected(client):  # API02
    headers = {"Content-Type": "application/json"}
    assert client.post(URL, content="{", headers=headers).status_code == 400
    assert client.post(URL, content=json.dumps(EXAMPLE | {"hdl_mg_dl": float("nan")}),
                       headers=headers).status_code == 422


def test_extrapolation_warning_not_error(client):  # API08
    body = client.post(URL, json=EXAMPLE | {"trigliceridos_mg_dl": 600}).json()
    assert any(w.startswith("trigliceridos_mg_dl") for w in body["advertencias"])
    assert client.post(URL, json=EXAMPLE).json()["advertencias"] == []


def test_repeated_and_reordered_request_same_output(client):  # API15
    first = client.post(URL, json=EXAMPLE).json()
    second = client.post(URL, json=dict(reversed(list(EXAMPLE.items())))).json()
    assert {k: first[k] for k in ("score_estimado", "categoria_modelo", "categoria_final")} == \
           {k: second[k] for k in ("score_estimado", "categoria_modelo", "categoria_final")}


def test_unavailable_model_returns_503(monkeypatch):  # API10
    monkeypatch.setattr(PredictorV2, "load", lambda root: (_ for _ in ()).throw(RuntimeError()))
    with TestClient(create_app()) as connection:
        assert connection.get("/api/v2/health").status_code == 503
        assert connection.post(URL, json=EXAMPLE).status_code == 503


def test_categoria_final_reproduces_etiqueta_con_ptog(client, predictor):
    """Muestra de entrenamiento: categoria_final = regla(categoria_modelo, PTOG)."""
    sample = load_partition(PROJECT_ROOT, "entrenamiento").sample(300, random_state=0)
    for _, row in sample.iterrows():
        payload = {c: row[c] for c in V2_REQUIRED_COLUMNS}
        payload = {k: (int(v) if k == "edad_anios" else v if k == "sexo" else float(v)) for k, v in payload.items()}
        if not pd.isna(row["ptog_2h_mg_dl"]):
            payload["ptog_2h_mg_dl"] = float(row["ptog_2h_mg_dl"])
        body = client.post(URL, json=payload).json()
        rule = clinical_rule_v2(payload)[0]
        expected = max(body["categoria_modelo"], rule, key=RISK_ORDER.get)
        assert body["categoria_criterio_clinico"] == rule and body["categoria_final"] == expected
        if body["categoria_modelo"] == row["etiqueta_modelo"]:
            assert body["categoria_final"] == row["etiqueta_con_ptog"]


def test_technical_limits_contain_all_nhanes_values():
    """Ningún valor real de NHANES (22,142 registros) queda fuera del límite técnico."""
    data = pd.read_csv(PROJECT_ROOT / "data/raw/dataset_NHANES_limpio.csv", sep=";")
    for field, (low, high) in TECHNICAL_LIMITS.items():
        values = data[field].dropna()
        assert values.min() >= low and values.max() <= high, field


@pytest.mark.parametrize("field", list(TECHNICAL_LIMITS))
def test_values_on_technical_limit_accepted(client, field):
    low, high = TECHNICAL_LIMITS[field]
    for value in (low, high):
        value = int(value) if field == "edad_anios" else value
        assert client.post(URL, json=EXAMPLE | {field: value}).status_code == 200
