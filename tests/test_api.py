"""Pruebas funcionales: entradas artificiales, sin leer datos reservados."""

import hashlib
import json
import shutil
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.pipeline import Pipeline

from api.main import PROJECT_ROOT, create_app
from api.predictor import ADVERTENCIA_DIAGNOSTICO, Predictor
from api.schemas import EstimateRequest
from src.data_loader import LAB_COLUMNS, PREDICTOR_COLUMNS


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
            assert body['variables_imputadas'] == []
            assert ADVERTENCIA_DIAGNOSTICO in body['advertencias']
    assert len(calls) == 1


def _direct(predictor, payload):
    """Inferencia directa con el pipeline guardado; null se representa como NaN."""
    frame = pd.DataFrame([payload], columns=list(PREDICTOR_COLUMNS))
    numeric = [c for c in PREDICTOR_COLUMNS if c != 'sexo']
    frame[numeric] = frame[numeric].astype(float)
    return predictor.model.predict(frame)[0], predictor.model.predict_proba(frame)[0]


def test_complete_request_has_no_imputation(client):
    body = client.post('/estimar', json=EXAMPLE).json()
    assert body['variables_imputadas'] == []
    assert body['advertencias'] == [ADVERTENCIA_DIAGNOSTICO]


def test_lab_vacias_imputa_y_advierte(client, verified_predictor):
    """API02: pruebas de laboratorio null se imputan y se advierte."""
    payload = EXAMPLE | {'ptog_2h_mg_dl': None, 'insulina_ayuno_uU_ml': None}
    response = client.post('/estimar', json=payload)
    assert response.status_code == 200
    body = response.json()
    assert body['estado_procesamiento'] == 'exitoso'
    assert body['variables_imputadas'] == ['ptog_2h_mg_dl', 'insulina_ayuno_uU_ml']
    assert body['advertencias']
    assert body['advertencias'][0] == ADVERTENCIA_DIAGNOSTICO
    assert any('2 pruebas imputadas' in text and 'ptog_2h_mg_dl' in text
               and 'insulina_ayuno_uU_ml' in text for text in body['advertencias'])
    category, probabilities = _direct(verified_predictor, payload)
    assert body['categoria'] == category
    np.testing.assert_allclose(list(body['probabilidades'].values()), probabilities,
                               atol=0, rtol=0)


@pytest.mark.parametrize('field', LAB_COLUMNS)
def test_single_lab_null_or_omitted_is_imputed(client, field):
    omitted = EXAMPLE.copy(); omitted.pop(field)
    for payload in (omitted, EXAMPLE | {field: None}):
        response = client.post('/estimar', json=payload)
        assert response.status_code == 200
        assert response.json()['variables_imputadas'] == [field]


def test_solo_edad_y_sexo_rechazada(client):
    """API03: sin ningún resultado de laboratorio no se estima."""
    for payload in ({'edad_anios': 40, 'sexo': 'F'},
                    {'edad_anios': 40, 'sexo': 'F'} | {f: None for f in LAB_COLUMNS}):
        response = client.post('/estimar', json=payload)
        assert response.status_code == 422
        body = response.json()
        assert body['estado_procesamiento'] == 'error'
        assert 'al menos un resultado de laboratorio' in body['error']
        assert 'categoria' not in body and 'probabilidades' not in body


@pytest.mark.parametrize('field', ['edad_anios', 'sexo'])
def test_edad_o_sexo_ausente_rechazada(client, field):
    """API04: edad y sexo son obligatorios y no admiten null."""
    payload = EXAMPLE.copy(); payload.pop(field)
    for request in (payload, EXAMPLE | {field: None}):
        response = client.post('/estimar', json=request)
        assert response.status_code == 422
        body = response.json()
        assert body['estado_procesamiento'] == 'error'
        assert 'categoria' not in body
        assert body['detalles'][0]['campo'] == field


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


@pytest.mark.parametrize('changes, field, name', [
    ({'ptog_2h_mg_dl': 0}, 'ptog_2h_mg_dl', 'PTOG a las 2 horas'),
    ({'glucemia_ayuno_mg_dl': -5}, 'glucemia_ayuno_mg_dl', 'Glucemia en ayunas'),
])
def test_valor_cero_o_negativo_rechazado(client, changes, field, name):
    """Un 0 o negativo en una prueba se rechaza nombrando la prueba."""
    response = client.post('/estimar', json=EXAMPLE | changes)
    assert response.status_code == 422
    body = response.json()
    assert body['estado_procesamiento'] == 'error'
    assert body['error'] == f'El valor de {name} debe ser mayor que 0'
    assert body['detalles'] == [{'campo': field, 'tipo': 'valor_no_positivo'}]
    assert 'categoria' not in body


def test_valor_fuera_de_rango_advierte(client):
    """Triglicéridos 600 supera el rango de referencia (10–399 mg/dL)."""
    response = client.post('/estimar', json=EXAMPLE | {'trigliceridos_mg_dl': 600})
    assert response.status_code == 200
    body = response.json()
    assert body['variables_fuera_de_rango'] == ['trigliceridos_mg_dl']
    assert body['variables_imputadas'] == []
    assert body['advertencias'][0] == ADVERTENCIA_DIAGNOSTICO
    assert ('Triglicéridos = 600 mg/dL está fuera del rango observado en los datos de '
            'entrenamiento (10–399 mg/dL). Interprete el resultado con mayor cautela.'
            in body['advertencias'])


def test_valor_dentro_de_rango_sin_advertencia(client):
    body = client.post('/estimar', json=EXAMPLE).json()
    assert body['variables_fuera_de_rango'] == []
    assert body['advertencias'] == [ADVERTENCIA_DIAGNOSTICO]


def _assert_managua_timestamp(value):
    """ISO 8601 con desplazamiento -06:00 y cercana al momento de la solicitud."""
    assert isinstance(value, str)
    moment = datetime.fromisoformat(value)
    assert moment.utcoffset() == timedelta(hours=-6)
    assert value.endswith('-06:00')
    assert abs(datetime.now(timezone.utc) - moment) < timedelta(minutes=1)


def test_respuesta_incluye_fecha_version_y_estado(client, verified_predictor):
    """RF-07: la estimación incluye fecha, versión del modelo y estado."""
    response = client.post('/estimar', json=EXAMPLE)
    assert response.status_code == 200
    body = response.json()
    _assert_managua_timestamp(body['fecha_estimacion'])
    assert body['version_modelo'] == verified_predictor.version
    assert body['estado_procesamiento'] == 'exitoso'


@pytest.mark.parametrize('payload', [
    {'edad_anios': 40, 'sexo': 'F'}, EXAMPLE | {'sexo': None}, EXAMPLE | {'hdl_mg_dl': 'abc'},
])
def test_error_incluye_fecha_y_estado(client, payload):
    """RF-07: los errores 422 incluyen fecha y estado, sin estimación."""
    response = client.post('/estimar', json=payload)
    assert response.status_code == 422
    body = response.json()
    _assert_managua_timestamp(body['fecha_estimacion'])
    assert body['estado_procesamiento'] == 'error'
    assert 'categoria' not in body and 'version_modelo' not in body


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
