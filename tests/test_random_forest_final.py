"""Verificación de evaluación final exclusivamente con datos artificiales."""

import hashlib
import json
import platform
from importlib.metadata import version
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline

from src.data_loader import PREDICTOR_COLUMNS
from src.evaluate_random_forest_final import (
    SELECTION_PATH, _verify_eligible, evaluate_final, final_metrics,
)
from src.preprocessing import build_svm_preprocessor
from src.split_data import MANIFEST_PATH, METADATA_PATH, TEST_PATH, TRAIN_PATH


def digest(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


@pytest.fixture
def artificial_project(tmp_path: Path) -> Path:
    """Entrena solo una fixture artificial, nunca el artefacto de la tesis."""
    rng = np.random.default_rng(42)
    data = pd.DataFrame(rng.uniform(1, 100, (36, 10)), columns=PREDICTOR_COLUMNS)
    data['sexo'] = ['F', 'M'] * 18
    data['categoria_riesgo'] = ['AR', 'BR', 'MR'] * 12
    data['seqn'] = np.arange(36)
    train, test = data.iloc[:30].copy(), data.iloc[30:].copy()
    pipeline = Pipeline([
        ('preprocessing', build_svm_preprocessor()),
        ('classifier', RandomForestClassifier(n_estimators=3, random_state=42)),
    ])
    pipeline.fit(train[list(PREDICTOR_COLUMNS)], train.categoria_riesgo)
    model_path = tmp_path / 'models/candidates/artificial.joblib'
    model_path.parent.mkdir(parents=True)
    joblib.dump(pipeline, model_path)
    for path, frame in [(TRAIN_PATH, train), (TEST_PATH, test)]:
        (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(tmp_path / path, sep=';', index=False)
    manifest = pd.DataFrame({'seqn': data.seqn,
                             'conjunto': ['entrenamiento'] * 30 + ['prueba'] * 6})
    manifest.to_csv(tmp_path / MANIFEST_PATH, sep=';', index=False)
    eligible = tmp_path / 'data/processed/eligible.csv'
    data.to_csv(eligible, sep=';', index=False)
    original_hash = digest(eligible.read_bytes().replace(b'\n', b'\r\n'))
    split = {
        'origen': eligible.relative_to(tmp_path).as_posix(),
        'sha256_origen': original_hash, 'entrenamiento': 30, 'prueba': 6,
        'sha256_artefactos': {p.as_posix(): digest((tmp_path / p).read_bytes())
                             for p in [TRAIN_PATH, TEST_PATH, MANIFEST_PATH]},
    }
    metadata = {
        'id_experimento': 'artificial', 'modelo': model_path.relative_to(tmp_path).as_posix(),
        'sha256_modelo': digest(model_path.read_bytes()),
        'sha256_conjunto_elegible': original_hash,
        'sha256_entrenamiento': split['sha256_artefactos'][TRAIN_PATH.as_posix()],
        'versiones': {'python': platform.python_version(), 'pandas': version('pandas'),
                     'scikit_learn': version('scikit-learn')},
        'mejores_parametros': {'classifier__n_estimators': 3},
    }
    metadata_path = Path('models/candidates/artificial_metadata.json')
    selection = {
        'id_experimento': 'artificial', 'estado': 'seleccionado_para_integracion',
        'metadatos': metadata_path.as_posix(), 'sha256_modelo': metadata['sha256_modelo'],
        'clases': ['AR', 'BR', 'MR'], 'sha256_elegible_lf': digest(eligible.read_bytes()),
        'salida': 'results/final/artificial',
    }
    for path, value in [(METADATA_PATH, split), (metadata_path, metadata),
                        (SELECTION_PATH, selection)]:
        (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / path).write_text(json.dumps(value), encoding='utf-8')
    return tmp_path


def test_end_to_end_inference_only_and_preserves_sources(artificial_project, monkeypatch):
    root = artificial_project
    before = {p: p.read_bytes() for p in root.rglob('*') if p.is_file()}

    def forbidden(*args, **kwargs):
        raise AssertionError('No se permite fit en la evaluación')

    monkeypatch.setattr(Pipeline, 'fit', forbidden)
    monkeypatch.setattr(RandomForestClassifier, 'fit', forbidden)
    output = evaluate_final(root)
    report = json.loads((output / 'metrics.json').read_text())
    assert report['etapa'] == 'prueba_final'
    assert report['metricas']['clases'] == ['AR', 'BR', 'MR']
    assert report['metricas']['n_observaciones'] == 6
    assert report['estado_integridad_elegible'] == 'copia_lf_exacta_del_original_crlf'
    assert set(p.name for p in output.iterdir()) == {
        'metrics.json', 'confusion.csv', 'roc.csv', 'reliability.csv'}
    reliability = pd.read_csv(output / 'reliability.csv', sep=';')
    assert len(reliability) == 30
    assert reliability.groupby('categoria')['n'].sum().tolist() == [6, 6, 6]
    for path, original in before.items():
        assert path.read_bytes() == original
    with pytest.raises(FileExistsError):
        evaluate_final(root)


@pytest.mark.parametrize('failure', ['artifact', 'versions', 'test', 'eligible', 'classes'])
def test_invalid_inputs_fail_before_inference(artificial_project, monkeypatch, failure):
    root = artificial_project
    if failure == 'artifact':
        (root / 'models/candidates/artificial.joblib').write_bytes(b'corrupto')
    elif failure == 'versions':
        p = root / 'models/candidates/artificial_metadata.json'
        value = json.loads(p.read_text()); value['versiones']['scikit_learn'] = '0.0'
        p.write_text(json.dumps(value))
    elif failure == 'test':
        with (root / TEST_PATH).open('a') as target:
            target.write('contenido cambiado')
    elif failure == 'eligible':
        with (root / 'data/processed/eligible.csv').open('a') as target:
            target.write('contenido cambiado')
    else:
        p = root / SELECTION_PATH
        value = json.loads(p.read_text()); value['clases'] = ['AR', 'MR', 'BR']
        p.write_text(json.dumps(value))

    def forbidden(*args, **kwargs):
        raise AssertionError('No debe haber inferencia con entradas inválidas')

    monkeypatch.setattr(Pipeline, 'predict', forbidden)
    with pytest.raises(ValueError):
        evaluate_final(root)
    assert not (root / 'results').exists()


def test_metrics_known_values_order_bins_and_missing_classes():
    classes = ['MR', 'AR', 'BR']
    truth = np.array(['MR', 'AR', 'BR'])
    scores = np.eye(3)
    metrics, roc, reliability = final_metrics(truth, truth, scores, classes)
    assert metrics['matriz_confusion'] == np.eye(3).astype(int).tolist()
    assert metrics['brier_multiclase'] == 0
    assert metrics['f1_macro'] == 1
    assert metrics['roc_auc_ovr_macro'] == 1
    assert {r['categoria'] for r in roc} == set(classes)
    assert sum(r['n'] for r in reliability if r['intervalo'] == 9) == 3
    wrong = np.array(['AR', 'BR', 'MR'])
    metrics, _, _ = final_metrics(truth, wrong, np.roll(scores, 1, axis=1), classes)
    assert metrics['brier_multiclase'] == pytest.approx(2)
    assert metrics['f1_macro'] == 0
    metrics, roc, reliability = final_metrics(truth[:1], truth[:1], scores[:1], classes)
    assert metrics['roc_auc_ovr_macro'] is None
    assert metrics['por_clase']['BR']['soporte'] == 0
    assert metrics['por_clase']['BR']['f1'] is None
    assert metrics['f1_macro'] == pytest.approx(1/3)
    assert metrics['f1_ponderado'] == 1
    assert roc == reliability == []
    json.dumps(metrics, allow_nan=False)


def test_exact_line_ending_exception_only(tmp_path):
    path = tmp_path / 'eligible.csv'
    lf = b'a;b\n1;2\n'; crlf = lf.replace(b'\n', b'\r\n')
    path.write_bytes(crlf)
    assert _verify_eligible(path, digest(crlf), digest(lf)) == 'original_exacto'
    path.write_bytes(lf)
    assert _verify_eligible(path, digest(crlf), digest(lf)).startswith('copia_lf')
    path.write_bytes(b'a;b\n1;3\n')
    with pytest.raises(ValueError):
        _verify_eligible(path, digest(crlf), digest(lf))


def test_participant_overlap_rejected_even_with_matching_file_hash(artificial_project):
    root = artificial_project
    test = pd.read_csv(root / TEST_PATH, sep=';')
    test.loc[0, 'seqn'] = 0  # Participante que ya está en entrenamiento.
    test.to_csv(root / TEST_PATH, sep=';', index=False)
    path = root / METADATA_PATH
    split = json.loads(path.read_text())
    split['sha256_artefactos'][TEST_PATH.as_posix()] = digest((root / TEST_PATH).read_bytes())
    path.write_text(json.dumps(split))
    with pytest.raises(ValueError, match='solapadas'):
        evaluate_final(root)
    assert not (root / 'results').exists()


@pytest.mark.parametrize('scores', [
    [[np.nan, 0, 1]], [[1, 0, -1]], [[0.1, 0.1, 0.1]], [[1, 0]],
])
def test_invalid_probabilities_rejected(scores):
    with pytest.raises(ValueError, match='Probabilidades inválidas'):
        final_metrics(np.array(['AR']), np.array(['AR']), np.array(scores), ['AR', 'BR', 'MR'])
