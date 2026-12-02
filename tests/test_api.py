"""Contrato e integridad de API con entradas artificiales, sin evaluar datasets."""

import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.calibration import CalibratedClassifierCV
from sklearn.pipeline import Pipeline

from api.main import PROJECT_ROOT, create_app
from api.predictor import REGISTRY_PATH, ModelLoadError, Predictor
from api.schemas import TECHNICAL_LIMITS
from src.dataset_config import V4


EXAMPLE = {
    "edad_anios": 40, "sexo": "F", "insulina_ayuno_uU_ml": 8,
    "colesterol_total_mg_dl": 180, "hdl_mg_dl": 55,
    "ldl_mg_dl": 65, "trigliceridos_mg_dl": 100,
}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, content):
    path.write_text(json.dumps(content), encoding="utf-8")


@pytest.fixture(scope="module")
def verified_predictor():
    return Predictor.load(PROJECT_ROOT)


@pytest.fixture
def client(verified_predictor, monkeypatch):
    monkeypatch.setattr(Predictor, "load", lambda root: verified_predictor)
    with TestClient(create_app()) as connection:
        yield connection


def test_matches_saved_model_loads_once_and_never_trains(verified_predictor, monkeypatch):
    calls = []

    def load(root):
        calls.append(root)
        return verified_predictor

    def forbidden(*args, **kwargs):
        raise AssertionError("La API no debe entrenar")

    monkeypatch.setattr(Predictor, "load", load)
    monkeypatch.setattr(Pipeline, "fit", forbidden)
    monkeypatch.setattr(CalibratedClassifierCV, "fit", forbidden)
    with TestClient(create_app()) as connection:
        health = connection.get("/health")
        assert health.status_code == 200
        assert health.json() == {
            "listo": True, "version_modelo": verified_predictor.version,
            "estado_procesamiento": "listo",
        }
        assert health.headers["X-Model-Version"] == verified_predictor.version
        for changes in ({}, {"ptog_2h_mg_dl": None}, {"sexo": "M", "ptog_2h_mg_dl": 150}):
            payload = EXAMPLE | changes
            values = payload | {"ptog_2h_mg_dl": payload.get("ptog_2h_mg_dl")}
            if values["ptog_2h_mg_dl"] is None:
                values["ptog_2h_mg_dl"] = np.nan
            frame = pd.DataFrame([values], columns=list(V4.predictor_columns))
            direct = verified_predictor.model.predict(frame)[0]
            response = connection.post("/estimar", json=payload)
            assert response.status_code == 200
            assert response.json() == {
                "categoria_riesgo": direct, "estado_procesamiento": "exitoso", "error": None,
            }
            assert response.headers["X-Model-Version"] == verified_predictor.version
    assert len(calls) == 1


@pytest.mark.parametrize("field", list(EXAMPLE))
def test_required_fields_reject_missing_and_null(client, field):
    payload = EXAMPLE.copy()
    payload.pop(field)
    assert client.post("/estimar", json=payload).status_code == 422
    assert client.post("/estimar", json=EXAMPLE | {field: None}).status_code == 422


@pytest.mark.parametrize("changes", [
    {"edad_anios": "40"}, {"edad_anios": 40.5}, {"edad_anios": True},
    {"sexo": "f"}, {"sexo": 1}, {"insulina_ayuno_uU_ml": "8"},
    {"hdl_mg_dl": True}, {"ldl_mg_dl": []}, {"hdl_mg_dl": {}},
    {"ptog_2h_mg_dl": "100"}, {"ptog_2h_mg_dl": True},
    {"nombre": "DATO_PERSONAL_NO_RETORNAR"}, {"seqn": 12345},
    {"glucemia_ayuno_mg_dl": 100}, {"hba1c_porcentaje": 5.7},
    {"clasificacion": "AR"}, {"DATO_PERSONAL_NO_RETORNAR": 1},
])
def test_invalid_values_and_extra_fields_are_private(client, changes, caplog):
    response = client.post("/estimar", json=EXAMPLE | changes)
    assert response.status_code == 422
    assert "DATO_PERSONAL_NO_RETORNAR" not in response.text + caplog.text
    assert set(response.json()) == {"categoria_riesgo", "estado_procesamiento", "error"}
    assert response.json()["categoria_riesgo"] is None


@pytest.mark.parametrize("field", list(TECHNICAL_LIMITS))
def test_technical_limits(client, field):
    low, high = TECHNICAL_LIMITS[field]
    for value, status in ((low - 1, 422), (high + 1, 422), (low, 200), (high, 200)):
        response = client.post("/estimar", json=EXAMPLE | {field: value})
        assert response.status_code == status


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
@pytest.mark.parametrize("field", ["hdl_mg_dl", "ptog_2h_mg_dl"])
def test_nonfinite_numbers_rejected(client, field, value):
    body = json.dumps(EXAMPLE | {field: value})
    assert client.post("/estimar", content=body, headers={"Content-Type": "application/json"}).status_code == 422


def test_malformed_json_uses_same_error_contract(client):
    response = client.post("/estimar", content="{", headers={"Content-Type": "application/json"})
    assert response.status_code == 400
    assert response.json() == {
        "categoria_riesgo": None, "estado_procesamiento": "error", "error": "JSON mal formado",
    }


def test_field_order_and_optional_ptog_are_stable(client):
    expected = client.post("/estimar", json=EXAMPLE).json()
    assert client.post("/estimar", json=dict(reversed(list(EXAMPLE.items())))).json() == expected
    assert client.post("/estimar", json=EXAMPLE | {"ptog_2h_mg_dl": None}).json() == expected


@pytest.fixture
def model_project(tmp_path):
    registry = read_json(PROJECT_ROOT / REGISTRY_PATH)
    evidence = registry["evaluacion_prueba"]
    paths = [REGISTRY_PATH, registry["metadatos"], registry["modelo"],
             evidence["metadatos"], evidence["metricas"]]
    for relative in paths:
        destination = tmp_path / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(PROJECT_ROOT / relative, destination)
    return tmp_path


def test_runtime_does_not_require_datasets(model_project):
    assert not (model_project / "data").exists()
    with TestClient(create_app(model_project)) as connection:
        assert connection.get("/health").status_code == 200
        assert connection.post("/estimar", json=EXAMPLE).status_code == 200


@pytest.mark.parametrize("failure", [
    "hash", "missing", "metadata", "versions", "not_selected", "schema", "evidence", "report", "path",
])
def test_integrity_failures_never_deserialize_or_become_ready(model_project, failure, monkeypatch):
    root = model_project
    registry = read_json(root / REGISTRY_PATH)
    if failure == "hash":
        (root / registry["modelo"]).write_bytes(b"alterado")
    elif failure == "missing":
        (root / registry["modelo"]).unlink()
    elif failure == "metadata":
        (root / registry["metadatos"]).write_text("{}")
    elif failure == "versions":
        registry["versiones"]["scikit_learn"] = "0.0"
    elif failure == "not_selected":
        registry["estado"] = "candidato"
    elif failure == "schema":
        registry["predictores"].append("glucemia_ayuno_mg_dl")
    elif failure == "evidence":
        (root / registry["evaluacion_prueba"]["metadatos"]).write_text("{}")
    elif failure == "report":
        (root / registry["evaluacion_prueba"]["metricas"]).write_text("{}")
    else:
        registry["metadatos"] = "../fuera_del_proyecto.json"
    write_json(root / REGISTRY_PATH, registry)
    calls = []
    monkeypatch.setattr("api.predictor.joblib.load", lambda *a, **k: calls.append(True))
    with TestClient(create_app(root)) as connection:
        health = connection.get("/health")
        assert health.status_code == 503
        assert health.json()["version_modelo"] is None
        assert "X-Model-Version" not in health.headers
        response = connection.post("/estimar", json=EXAMPLE)
        assert response.status_code == 503
        assert response.json() == {
            "categoria_riesgo": None, "estado_procesamiento": "error", "error": "Modelo no disponible",
        }
    assert calls == []


def test_uncompleted_evaluation_is_rejected_even_with_matching_hash(model_project):
    registry = read_json(model_project / REGISTRY_PATH)
    evidence = registry["evaluacion_prueba"]
    path = model_project / evidence["metadatos"]
    evaluation = read_json(path)
    evaluation["estado_evaluacion_prueba"] = "iniciada"
    write_json(path, evaluation)
    evidence["sha256_metadatos"] = hashlib.sha256(path.read_bytes()).hexdigest()
    write_json(model_project / REGISTRY_PATH, registry)
    with pytest.raises(ModelLoadError, match="evaluación"):
        Predictor.load(model_project)


@pytest.mark.parametrize("output", [np.array([]), np.array(["OTRA"]), np.array([["AR"]])])
def test_invalid_model_output_disables_service(client, verified_predictor, monkeypatch, output):
    monkeypatch.setattr(verified_predictor.model, "predict", lambda frame: output)
    assert client.post("/estimar", json=EXAMPLE).status_code == 500
    assert client.get("/health").status_code == 503


def test_inference_failure_redacts_details(client, verified_predictor, monkeypatch, caplog):
    def broken(*args, **kwargs):
        raise ValueError("DATO_CLINICO_NO_RETORNAR")

    monkeypatch.setattr(verified_predictor.model, "predict", broken)
    response = client.post("/estimar", json=EXAMPLE)
    assert response.status_code == 500
    assert "DATO_CLINICO_NO_RETORNAR" not in response.text + caplog.text
    assert client.get("/health").status_code == 503
    assert client.post("/estimar", json=EXAMPLE).status_code == 503
