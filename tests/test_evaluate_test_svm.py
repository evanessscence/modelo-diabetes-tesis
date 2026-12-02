"""Verifica la evaluación final con predicciones exclusivamente artificiales.

Estas pruebas no cargan artefactos reales ni consultan la partición reservada.
Los resultados artificiales no constituyen evidencia de desempeño clínico.
"""

from __future__ import annotations

import json
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src import evaluate_test_svm as evaluation
from src.dataset_config import V4
from src.evaluation import evaluate_multiclass


TRUTH = np.array(["AR", "AR", "MR", "MR", "BR", "BR"])
PREDICTIONS = np.array(["AR", "MR", "MR", "BR", "BR", "AR"])
PROBABILITIES = np.array(
    [
        [0.8, 0.1, 0.1],
        [0.4, 0.5, 0.1],
        [0.2, 0.7, 0.1],
        [0.1, 0.4, 0.5],
        [0.1, 0.2, 0.7],
        [0.6, 0.2, 0.2],
    ]
)
MISSING_PTOG = np.array([False, True, False, True, False, True])


def test_bootstrap_preserves_strata_alignment_and_is_reproducible(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cada remuestra mantiene las clases y las ternas de resultados juntas."""

    original_truth = TRUTH.copy()
    original_predictions = PREDICTIONS.copy()
    original_probabilities = PROBABILITIES.copy()
    calls = []

    def checked_metrics(truth, predicted, probabilities, classes):
        assert {category: int(sum(truth == category)) for category in classes} == {
            "AR": 2,
            "MR": 2,
            "BR": 2,
        }
        for label, prediction, scores in zip(truth, predicted, probabilities):
            original_index = np.flatnonzero(np.all(PROBABILITIES == scores, axis=1))
            assert len(original_index) == 1
            assert label == TRUTH[original_index[0]]
            assert prediction == PREDICTIONS[original_index[0]]
        calls.append(np.asarray(probabilities).copy())
        return evaluate_multiclass(truth, predicted, probabilities, classes)

    monkeypatch.setattr(evaluation, "evaluate_multiclass", checked_metrics)
    first = evaluation.bootstrap_intervals(
        TRUTH, PREDICTIONS, PROBABILITIES, repetitions=30, seed=42
    )
    second = evaluation.bootstrap_intervals(
        TRUTH, PREDICTIONS, PROBABILITIES, repetitions=30, seed=42
    )

    assert first == second
    assert len(calls) >= 60
    assert first["repeticiones"] == 30
    assert first["semilla"] == 42
    expected = evaluate_multiclass(TRUTH, PREDICTIONS, PROBABILITIES, evaluation.CLASSES)
    estimates = {
        "exactitud": expected["exactitud"],
        "f1_macro": expected["promedio_macro"]["f1"],
        "roc_auc_ovr_macro": expected["promedio_macro"]["roc_auc_ovr"],
        "brier_multiclase": expected["brier_multiclase"],
        "sensibilidad_ar": expected["por_clase"]["AR"]["sensibilidad"],
    }
    assert set(first["intervalos"]) == set(estimates)
    for metric, estimate in estimates.items():
        interval = first["intervalos"][metric]
        assert interval["estimacion"] == pytest.approx(estimate)
        assert interval["limite_inferior"] <= interval["limite_superior"]
    np.testing.assert_array_equal(TRUTH, original_truth)
    np.testing.assert_array_equal(PREDICTIONS, original_predictions)
    np.testing.assert_array_equal(PROBABILITIES, original_probabilities)


def test_subgroups_use_original_missing_ptog() -> None:
    """La máscara original separa dos grupos con resultados conocidos."""

    groups = evaluation.evaluate_subgroups(
        TRUTH, PREDICTIONS, PROBABILITIES, MISSING_PTOG
    )
    for group in groups.values():
        assert group["n_observaciones"] == 3
        assert group["conteos_clase"] == {"AR": 1, "MR": 1, "BR": 1}
    assert groups["medida"]["f1_macro"] == pytest.approx(1.0)
    assert groups["medida"]["roc_auc_ovr_macro"] == pytest.approx(1.0)
    assert groups["medida"]["sensibilidad_ar"] == pytest.approx(1.0)
    assert groups["imputada"]["f1_macro"] == pytest.approx(0.0)
    assert groups["imputada"]["roc_auc_ovr_macro"] == pytest.approx(0.5)
    assert groups["imputada"]["sensibilidad_ar"] == pytest.approx(0.0)


def test_empty_subgroup_has_no_fabricated_metrics() -> None:
    groups = evaluation.evaluate_subgroups(
        TRUTH, PREDICTIONS, PROBABILITIES, np.zeros(TRUTH.size, dtype=bool)
    )
    empty = groups["imputada"]
    assert empty["n_observaciones"] == 0
    assert empty["conteos_clase"] == {"AR": 0, "MR": 0, "BR": 0}
    assert empty["f1_macro"] is None
    assert empty["roc_auc_ovr_macro"] is None
    assert empty["sensibilidad_ar"] is None


class PredictionOnlyModel:
    """Doble de prueba que falla si se intenta ajustar el estimador."""

    classes_ = np.array(["AR", "BR", "MR"])

    def __init__(self) -> None:
        self.predict_calls = 0
        self.predict_proba_calls = 0

    def fit(self, *args, **kwargs):
        raise AssertionError("La evaluación final no debe ajustar el modelo")

    def predict(self, predictors: pd.DataFrame) -> np.ndarray:
        assert list(predictors.columns) == list(V4.predictor_columns)
        self.predict_calls += 1
        return PREDICTIONS.copy()

    def predict_proba(self, predictors: pd.DataFrame) -> np.ndarray:
        assert list(predictors.columns) == list(V4.predictor_columns)
        self.predict_proba_calls += 1
        return PROBABILITIES[:, [0, 2, 1]].copy()


@pytest.fixture
def simulated_inputs() -> dict:
    """Entradas verificadas simuladas, sin lectura de datos del repositorio."""

    model = PredictionOnlyModel()
    predictors = pd.DataFrame(
        {column: np.arange(TRUTH.size, dtype=float) for column in V4.predictor_columns}
    )
    predictors["sexo"] = ["F", "M", "F", "M", "F", "M"]
    predictors.loc[MISSING_PTOG, "ptog_2h_mg_dl"] = np.nan
    metadata = {
        "id_experimento": evaluation.RUN_ID,
        "algoritmo": "SVC",
        "estado": "candidato",
        "modelo": f"models/candidates/{evaluation.RUN_ID}.joblib",
        "sha256_modelo": "a" * 64,
        "conjunto_datos": "v4",
        "origen": V4.source_path.as_posix(),
        "variable_objetivo": V4.target_column,
        "predictores": list(V4.predictor_columns),
        "variables_excluidas": list(V4.excluded_predictors),
        "sha256_conjunto_elegible": "b" * 64,
        "sha256_entrenamiento": "c" * 64,
        "semilla": 42,
        "filas_entrenamiento": 6,
        "conteos_clase_entrenamiento": {"AR": 2, "MR": 2, "BR": 2},
        "pliegues_validacion": 5,
        "pliegues_calibracion": 3,
        "metrica_seleccion": "f1_macro",
        "mejores_parametros": {
            "estimator__classifier__C": 1.0,
            "estimator__classifier__class_weight": "balanced",
        },
        "probabilidades": "Doble artificial para prueba funcional",
        "conjunto_prueba_evaluado": False,
        "resultados": {
            "metricas_validacion": f"results/metrics/{evaluation.RUN_ID}_validation.json"
        },
        "versiones": {"python": "artificial", "pandas": "artificial", "scikit_learn": "artificial"},
    }
    return {
        "metadata": metadata,
        "validation": evaluate_multiclass(
            TRUTH, PREDICTIONS, PROBABILITIES, evaluation.CLASSES
        ),
        "model": model,
        "predictors": predictors,
        "target": TRUTH.copy(),
        "missing_ptog": MISSING_PTOG.copy(),
        "integrity": {
            "sha256_modelo": "a" * 64,
            "sha256_prueba": "d" * 64,
            "sha256_entrenamiento": "c" * 64,
            "seqn_compartidos": 0,
            "predictores": list(V4.predictor_columns),
            "clases_modelo": list(model.classes_),
        },
    }


def test_run_uses_saved_predictions_once_and_reorders_probabilities(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    simulated_inputs: dict,
) -> None:
    """La evaluación escribe resultados coherentes sin modificar el origen."""

    model = simulated_inputs["model"]
    metadata_before = json.dumps(simulated_inputs["metadata"], sort_keys=True)
    original_path = tmp_path / f"models/candidates/{evaluation.RUN_ID}_metadata.json"
    original_path.parent.mkdir(parents=True)
    original_path.write_text(metadata_before, encoding="utf-8")
    monkeypatch.setattr(evaluation, "verify_inputs", lambda _root: simulated_inputs)
    monkeypatch.setattr(evaluation, "BOOTSTRAP_REPETITIONS", 20)

    result = evaluation.run_evaluation(tmp_path)

    assert model.predict_calls == 1
    assert model.predict_proba_calls == 1
    assert result["clases"] == ["AR", "MR", "BR"]
    assert result["matriz_confusion"] == [[1, 1, 0], [0, 1, 1], [1, 0, 1]]
    expected = evaluate_multiclass(TRUTH, PREDICTIONS, PROBABILITIES, evaluation.CLASSES)
    assert result["exactitud"] == pytest.approx(expected["exactitud"])
    assert result["brier_multiclase"] == pytest.approx(expected["brier_multiclase"])
    assert result["por_clase"] == expected["por_clase"]
    paths = evaluation.output_paths(tmp_path)
    assert set(paths) == {"txt", "json", "confusion", "roc", "metadata"}
    assert all(path.is_file() for path in paths.values())
    assert json.loads(paths["json"].read_text(encoding="utf-8")) == result
    copied_metadata = json.loads(paths["metadata"].read_text(encoding="utf-8"))
    assert copied_metadata["conjunto_prueba_evaluado"] is True
    assert original_path.read_text(encoding="utf-8") == metadata_before
    assert json.dumps(simulated_inputs["metadata"], sort_keys=True) == metadata_before
    assert paths["confusion"].read_text(encoding="utf-8").splitlines()[0] == (
        "clase_real;predicho_AR;predicho_MR;predicho_BR"
    )
    assert "Notas" in paths["txt"].read_text(encoding="utf-8")
    snapshots = {name: path.read_bytes() for name, path in paths.items()}

    with pytest.raises((FileExistsError, ValueError, RuntimeError)):
        evaluation.run_evaluation(tmp_path)

    assert model.predict_calls == 1
    assert model.predict_proba_calls == 1
    assert {name: path.read_bytes() for name, path in paths.items()} == snapshots


@pytest.mark.parametrize("artifact", ["txt", "json", "confusion", "roc", "metadata"])
def test_any_existing_output_prevents_inference_and_overwrite(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    simulated_inputs: dict,
    artifact: str,
) -> None:
    destination = evaluation.output_paths(tmp_path)[artifact]
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text("resultado previo: conservar", encoding="utf-8")
    monkeypatch.setattr(evaluation, "verify_inputs", lambda _root: simulated_inputs)

    with pytest.raises((FileExistsError, ValueError, RuntimeError)):
        evaluation.run_evaluation(tmp_path)

    assert simulated_inputs["model"].predict_calls == 0
    assert simulated_inputs["model"].predict_proba_calls == 0
    assert destination.read_text(encoding="utf-8") == "resultado previo: conservar"


def test_processing_failure_keeps_evaluation_record_and_blocks_retry(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    simulated_inputs: dict,
) -> None:
    """Un fallo posterior a la inferencia no autoriza evaluar otra vez."""

    def failed_bootstrap(*args, **kwargs):
        raise RuntimeError("Fallo artificial posterior a la inferencia")

    monkeypatch.setattr(evaluation, "verify_inputs", lambda _root: simulated_inputs)
    monkeypatch.setattr(evaluation, "bootstrap_intervals", failed_bootstrap)
    with pytest.raises(RuntimeError, match="Fallo artificial"):
        evaluation.run_evaluation(tmp_path)

    metadata_path = evaluation.output_paths(tmp_path)["metadata"]
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    assert metadata["conjunto_prueba_evaluado"] is True
    assert metadata["estado_evaluacion_prueba"] == "fallida_no_repetir"
    assert simulated_inputs["metadata"]["conjunto_prueba_evaluado"] is False
    with pytest.raises(ValueError, match="ya existen salidas"):
        evaluation.run_evaluation(tmp_path)
    assert simulated_inputs["model"].predict_calls == 1
    assert simulated_inputs["model"].predict_proba_calls == 1


@pytest.fixture
def artificial_integrity_project(tmp_path: Path, simulated_inputs: dict) -> Path:
    """Artefactos mínimos artificiales para verificar los rechazos previos."""

    metadata = simulated_inputs["metadata"]
    frames = {}
    for partition, size, start in (("entrenamiento", 7900, 1), ("prueba", 1976, 7901)):
        frame = pd.DataFrame({column: np.ones(size) for column in V4.source_columns})
        frame["seqn"] = np.arange(start, start + size)
        frame["sexo"] = "F"
        frame[V4.target_column] = np.resize(np.array(evaluation.CLASSES), size)
        frames[partition] = frame
    source = pd.concat(list(frames.values()), ignore_index=True)
    for path, frame in (
        (V4.source_path, source),
        (V4.train_path, frames["entrenamiento"]),
        (V4.test_path, frames["prueba"]),
    ):
        destination = tmp_path / path
        destination.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(destination, sep=";", index=False)
    model_path = tmp_path / metadata["modelo"]
    model_path.parent.mkdir(parents=True, exist_ok=True)
    model_path.write_bytes(b"Modelo artificial: este archivo nunca se deserializa")

    def digest(path: Path) -> str:
        return sha256((tmp_path / path).read_bytes()).hexdigest()

    counts = {
        name: {category: int(sum(frame[V4.target_column] == category))
               for category in evaluation.CLASSES}
        for name, frame in frames.items()
    }
    metadata.update({
        "sha256_modelo": digest(Path(metadata["modelo"])),
        "sha256_conjunto_elegible": digest(V4.source_path),
        "sha256_entrenamiento": digest(V4.train_path),
        "filas_entrenamiento": 7900,
        "conteos_clase_entrenamiento": counts["entrenamiento"],
        "versiones": evaluation._versions(),
    })
    split = {
        "conjunto_datos": "v4",
        "variable_objetivo": V4.target_column,
        "predictores": list(V4.predictor_columns),
        "variables_excluidas": list(V4.excluded_predictors),
        "semilla": 42,
        "proporcion_prueba": 0.2,
        "sha256_origen": digest(V4.source_path),
        "sha256_artefactos": {path.as_posix(): digest(path)
                              for path in (V4.train_path, V4.test_path)},
        "entrenamiento": 7900,
        "prueba": 1976,
        "total": 9876,
        "conteos_clase": counts,
    }
    validation = {
        "n_observaciones": 7900,
        "por_clase": {category: {"soporte": count}
                      for category, count in counts["entrenamiento"].items()},
    }
    for path, content in (
        (Path(f"models/candidates/{evaluation.RUN_ID}_metadata.json"), metadata),
        (V4.metadata_path, split),
        (Path(metadata["resultados"]["metricas_validacion"]), validation),
    ):
        destination = tmp_path / path
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(json.dumps(content), encoding="utf-8")
    return tmp_path


@pytest.mark.parametrize(
    ("failure", "message"),
    [
        ("model_hash", "SHA-256 de modelo"),
        ("test_hash", "SHA-256 de prueba"),
        ("overlap", "seqn compartidos"),
        ("predictor_order", "predictores o su orden"),
    ],
)
def test_integrity_failure_stops_before_model_loading(
    artificial_integrity_project: Path,
    monkeypatch: pytest.MonkeyPatch,
    failure: str,
    message: str,
) -> None:
    root = artificial_integrity_project
    if failure in {"model_hash", "test_hash"}:
        path = root / (f"models/candidates/{evaluation.RUN_ID}.joblib"
                       if failure == "model_hash" else V4.test_path)
        with path.open("ab") as destination:
            destination.write(b"\n")
    elif failure == "overlap":
        path = root / V4.test_path
        frame = pd.read_csv(path, sep=";")
        frame.loc[0, "seqn"] = 1
        frame.to_csv(path, sep=";", index=False)
        metadata_path = root / V4.metadata_path
        split = json.loads(metadata_path.read_text(encoding="utf-8"))
        split["sha256_artefactos"][V4.test_path.as_posix()] = sha256(path.read_bytes()).hexdigest()
        metadata_path.write_text(json.dumps(split), encoding="utf-8")
    else:
        metadata_path = root / f"models/candidates/{evaluation.RUN_ID}_metadata.json"
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        metadata["predictores"] = list(reversed(metadata["predictores"]))
        metadata_path.write_text(json.dumps(metadata), encoding="utf-8")

    def forbidden_load(*args, **kwargs):
        raise AssertionError("Una entrada inválida no debe llegar a cargar el modelo")

    monkeypatch.setattr(evaluation, "load_verified_model", forbidden_load)
    with pytest.raises(ValueError, match=message):
        evaluation.verify_inputs(root)
    assert not any(path.exists() for path in evaluation.output_paths(root).values())
