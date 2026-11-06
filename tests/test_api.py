"""Pruebas funcionales: entradas artificiales, sin leer datos reservados."""

import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.pipeline import Pipeline

from api.main import PROJECT_ROOT, create_app
from api.predictor import Predictor
from api.schemas import EstimateRequest
from src.data_loader import PREDICTOR_COLUMNS


EXAMPLE = {
    "edad_anios": 40, "sexo": "F", "glucemia_ayuno_mg_dl": 90,
    "hba1c_porcentaje": 5.0, "ptog_2h_mg_dl": 110,
    "insulina_ayuno_uU_ml": 8, "colesterol_total_mg_dl": 180,
    "hdl_mg_dl": 55, "ldl_mg_dl": 65, "trigliceridos_mg_dl": 100,
}


@pytest.fixture(scope="module")
def verified_predictor():
    return Predictor.load(PROJECT_ROOT)


@pytest.fixture
def client(verified_predictor, monkeypatch):
    monkeypatch.setattr(Predictor, "load", lambda root: verified_predictor)
    with TestClient(create_app()) as connection:
        yield connection


def test_api_matches_direct_pipeline_and_loads_once(monkeypatch, verified_predictor):
    calls = []

    def load(root):
        calls.append(root)
        return verified_predictor

    def forbidden(*args, **kwargs):
        raise AssertionError("Inferencia no debe ejecutar fit")

    monkeypatch.setattr(Predictor, "load", load)
    monkeypatch.setattr(Pipeline, "fit", forbidden)
    with TestClient(create_app()) as client:
        assert client.get('/health').json()['listo'] is True
        for changes in [{}, {'sexo': 'M', 'glucemia_ayuno_mg_dl': 120},
                        {'insulina_ayuno_uU_ml': 14}]:
            payload = EXAMPLE | changes
            frame = pd.DataFrame([payload], columns=list(PREDICTOR_COLUMNS))
            direct = verified_predictor.model.predict(frame)[0]
            probabilities = verified_predictor.model.predict_proba(frame)[0]
            response = client.post('/estimar', json=payload)
            assert response.status_code == 200
            body = response.json()
            assert body['categoria'] == direct
            assert list(body['probabilidades']) == list(verified_predictor.model.classes_)
            np.testing.assert_allclose(list(body['probabilidades'].values()), probabilities,
                                       atol=0, rtol=0)
            assert body['version_modelo'] == verified_predictor.version
    assert len(calls) == 1


@pytest.mark.parametrize('field', list(EXAMPLE))
def test_missing_or_null_fields_rejected(client, field):
    payload = EXAMPLE.copy(); payload.pop(field)
    assert client.post('/estimar', json=payload).status_code == 422
    assert client.post('/estimar', json=EXAMPLE | {field: None}).status_code == 422


@pytest.mark.parametrize('changes', [
    {'edad_anios': '40'}, {'edad_anios': 40.5}, {'edad_anios': True},
    {'sexo': 'f'}, {'sexo': 1}, {'glucemia_ayuno_mg_dl': '90'},
    {'hba1c_porcentaje': True}, {'ldl_mg_dl': []}, {'hdl_mg_dl': {}},
    {'nombre': 'DATO_PERSONAL_NO_RETORNAR'}, {'seqn': 12345},
])
def test_invalid_values_and_extra_fields(client, changes, caplog):
    response = client.post('/estimar', json=EXAMPLE | changes)
    assert response.status_code == 422
    assert 'DATO_PERSONAL_NO_RETORNAR' not in response.text + caplog.text
    assert 'input' not in response.json()['detalles'][0]


@pytest.mark.parametrize('value', [float('nan'), float('inf'), -float('inf')])
def test_nonfinite_numbers_rejected(client, value):
    # Envío crudo para no depender del rechazo del serializador de HTTPX.
    body = json.dumps(EXAMPLE | {'hba1c_porcentaje': value})
    assert client.post('/estimar', content=body,
                       headers={'Content-Type': 'application/json'}).status_code == 422


def test_malformed_json_rejected(client):
    response = client.post('/estimar', content='{', headers={'Content-Type': 'application/json'})
    assert response.status_code == 422


@pytest.fixture
def model_project(tmp_path):
    selection_path = Path('configs/random_forest_selection.json')
    selection = json.loads((PROJECT_ROOT / selection_path).read_text())
    metadata_path = Path(selection['metadatos'])
    metadata = json.loads((PROJECT_ROOT / metadata_path).read_text())
    for path in [selection_path, metadata_path, Path(metadata['modelo']),
                 Path(selection['evaluacion_final']['evidencias']['metricas'])]:
        (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(PROJECT_ROOT / path, tmp_path / path)
    return tmp_path


@pytest.mark.parametrize('failure', ['hash', 'missing', 'versions', 'not_evaluated', 'evidence'])
def test_load_failures_never_ready(model_project, failure):
    root = model_project
    selection_path = root / 'configs/random_forest_selection.json'
    selection = json.loads(selection_path.read_text())
    metadata_path = root / selection['metadatos']
    metadata = json.loads(metadata_path.read_text())
    if failure == 'hash':
        (root / metadata['modelo']).write_bytes(b'alterado')
    elif failure == 'missing':
        (root / metadata['modelo']).unlink()
    elif failure == 'versions':
        metadata['versiones']['scikit_learn'] = '0.0'
        metadata_path.write_text(json.dumps(metadata))
    elif failure == 'not_evaluated':
        selection['evaluado_en_prueba_final'] = False
        selection_path.write_text(json.dumps(selection))
    else:
        (root / selection['evaluacion_final']['evidencias']['metricas']).write_text('{}')
    with TestClient(create_app(root)) as client:
        health = client.get('/health')
        assert health.status_code == 503
        assert health.json()['listo'] is False
        response = client.post('/estimar', json=EXAMPLE)
        assert response.status_code == 503
        assert 'categoria' not in response.json()


def test_inference_failure_redacts_details(client, verified_predictor, monkeypatch, caplog):
    def broken(*args, **kwargs):
        raise ValueError('DATO_CLINICO_NO_RETORNAR')
    monkeypatch.setattr(verified_predictor.model, 'predict', broken)
    response = client.post('/estimar', json=EXAMPLE)
    assert response.status_code == 500
    assert 'DATO_CLINICO_NO_RETORNAR' not in response.text + caplog.text
    assert client.get('/health').status_code == 503
    assert client.post('/estimar', json=EXAMPLE).status_code == 503


def test_actual_artifact_and_evaluation_evidence_unchanged(verified_predictor):
    selection = json.loads((PROJECT_ROOT / 'configs/random_forest_selection.json').read_text())
    metadata = json.loads((PROJECT_ROOT / selection['metadatos']).read_text())
    assert hashlib.sha256((PROJECT_ROOT / metadata['modelo']).read_bytes()).hexdigest() == selection['sha256_modelo']
    for path, expected in selection['evaluacion_final']['sha256_evidencias'].items():
        assert hashlib.sha256((PROJECT_ROOT / path).read_bytes()).hexdigest() == expected


def test_probability_labels_follow_actual_order(verified_predictor, monkeypatch):
    predictor = Predictor(verified_predictor.model, verified_predictor.version)
    predictor.classes = ['MR', 'AR', 'BR']
    monkeypatch.setattr(predictor.model, 'predict', lambda frame: np.array(['BR']))
    monkeypatch.setattr(predictor.model, 'predict_proba', lambda frame: np.array([[.2, .1, .7]]))
    result = predictor.estimate(EstimateRequest(**EXAMPLE))
    assert result.categoria == 'BR'
    assert result.probabilidades == {'MR': .2, 'AR': .1, 'BR': .7}
