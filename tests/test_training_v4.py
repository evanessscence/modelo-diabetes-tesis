"""Prueba de extremo a extremo del flujo v4 con datos artificiales.

Las filas se generan para verificar el funcionamiento técnico (partición,
entrenamiento, métricas, comparación e inferencia). Sus métricas no tienen
significado clínico ni representan el desempeño de los modelos reales.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

import src.train_knn as train_knn_module
import src.train_random_forest as train_forest_module
import src.train_svm as train_svm_module
from src import manual_prediction
from src.candidates import (
    ALGORITHMS,
    find_candidate_metadata,
    load_verified_model,
    model_feature_names,
)
from src.comparemodel import compare_models
from src.dataset_config import V4
from src.evaluate_knn import evaluate_knn


def _artificial_v4_rows(count: int = 60) -> list[dict[str, str]]:
    rows = []
    for index in range(count):
        level = index % 3
        rows.append(
            {
                "seqn": str(1000 + index),
                "edad_anios": str(30 + 12 * level + index % 7),
                "sexo": "F" if index % 2 else "M",
                "glucemia_ayuno_mg_dl": str(90 + 10 * level),
                "hba1c_porcentaje": str(5.2 + 0.4 * level),
                "ptog_2h_mg_dl": "" if index % 4 == 0 else str(100 + 25 * level + index % 5),
                "insulina_ayuno_uU_ml": str(6 + 3 * level + (index % 5) / 10),
                "colesterol_total_mg_dl": str(170 + 10 * level + index % 9),
                "hdl_mg_dl": str(60 - 4 * level + index % 3),
                "ldl_mg_dl": str(95 + 8 * level + index % 6),
                "trigliceridos_mg_dl": str(90 + 20 * level + index % 11),
                "clasificacion": ("BR", "MR", "AR")[level],
            }
        )
    return rows


@pytest.fixture(scope="module")
def trained_project(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Entrena una vez los tres algoritmos con rejillas mínimas."""

    root = tmp_path_factory.mktemp("proyecto_v4")
    source = root / V4.source_path
    source.parent.mkdir(parents=True)
    with source.open("w", encoding="utf-8", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=V4.source_columns, delimiter=";")
        writer.writeheader()
        writer.writerows(_artificial_v4_rows())

    patch = pytest.MonkeyPatch()
    # Rejillas de una configuración: los CSV de búsqueda exportan todos los parámetros.
    patch.setattr(train_knn_module, "PARAMETER_GRID", {"classifier__n_neighbors": (3,)})
    patch.setattr(
        train_svm_module,
        "PARAMETER_GRID",
        {"estimator__classifier__C": (1.0,), "estimator__classifier__class_weight": (None,)},
    )
    patch.setattr(
        train_forest_module,
        "PARAMETER_GRID",
        {
            "classifier__n_estimators": (10,),
            "classifier__max_depth": (4,),
            "classifier__min_samples_split": (2,),
            "classifier__min_samples_leaf": (1,),
        },
    )
    try:
        train_knn_module.train_knn(root)
        evaluate_knn(root)
        train_svm_module.train_svm(root)
        train_forest_module.train_random_forest(root)
    finally:
        patch.undo()
    return root


@pytest.mark.parametrize("algorithm", sorted(ALGORITHMS))
def test_candidates_exclude_labeling_variables_and_keep_test_reserved(
    trained_project: Path, algorithm: str
) -> None:
    metadata_path = find_candidate_metadata(trained_project, algorithm, "v4")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    model = load_verified_model(trained_project, metadata, algorithm)

    assert metadata["conjunto_datos"] == "v4"
    assert metadata["conjunto_prueba_evaluado"] is False
    assert metadata["filas_entrenamiento"] == 48
    assert metadata["variables_excluidas"] == ["glucemia_ayuno_mg_dl", "hba1c_porcentaje"]
    assert model_feature_names(model) == V4.predictor_columns
    assert "glucemia_ayuno_mg_dl" not in model_feature_names(model)
    assert "hba1c_porcentaje" not in model_feature_names(model)

    metrics = json.loads(
        (trained_project / metadata["resultados"]["metricas_validacion"]).read_text(encoding="utf-8")
    )
    assert metrics["n_observaciones"] == 48
    assert sum(sum(row) for row in metrics["matriz_confusion"]) == 48
    for name in ("exactitud", "brier_multiclase"):
        assert name in metrics
    for name in ("precision", "sensibilidad", "especificidad", "f1", "roc_auc_ovr"):
        assert name in metrics["promedio_macro"]


def test_comparison_prints_the_eight_metrics(
    trained_project: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    compare_models(trained_project, dataset="v4")
    output = capsys.readouterr().out

    assert "Conjunto: v4" in output
    assert "Excluidas por definir la etiqueta: glucemia_ayuno_mg_dl, hba1c_porcentaje" in output
    for label in (
        "Exactitud",
        "Precisión macro",
        "Sensibilidad macro",
        "Especificidad macro",
        "F1 macro",
        "ROC/AUC OvR macro",
        "Brier multiclase",
        "Matriz de confusión",
    ):
        assert label in output


@pytest.mark.parametrize("algorithm", sorted(ALGORITHMS))
def test_manual_prediction_accepts_missing_ptog(trained_project: Path, algorithm: str) -> None:
    answers = iter(["45", "f", "", "9.5", "180", "55", "100", "110"])
    category = manual_prediction.run(
        algorithm, project_root=trained_project, input_fn=lambda _prompt: next(answers)
    )
    assert category in {"AR", "MR", "BR"}


def test_manual_prediction_validates_values() -> None:
    assert manual_prediction.parse_value("ptog_2h_mg_dl", " ", V4) is None
    assert manual_prediction.parse_value("sexo", "m", V4) == "M"
    with pytest.raises(ValueError, match="obligatorio"):
        manual_prediction.parse_value("insulina_ayuno_uU_ml", "", V4)
    with pytest.raises(ValueError, match="F o M"):
        manual_prediction.parse_value("sexo", "X", V4)
    with pytest.raises(ValueError, match="no negativo"):
        manual_prediction.parse_value("hdl_mg_dl", "-1", V4)
    with pytest.raises(ValueError, match="entero"):
        manual_prediction.parse_value("edad_anios", "40.5", V4)


def test_tampered_model_is_not_loaded(trained_project: Path, tmp_path: Path) -> None:
    metadata_path = find_candidate_metadata(trained_project, "knn", "v4")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    model_path = trained_project / metadata["modelo"]
    original = model_path.read_bytes()
    try:
        model_path.write_bytes(original + b"0")
        with pytest.raises(ValueError, match="hash registrado"):
            load_verified_model(trained_project, metadata, "knn")
    finally:
        model_path.write_bytes(original)

    outside = dict(metadata, modelo="otro_directorio/" + Path(metadata["modelo"]).name)
    with pytest.raises(ValueError, match="models/candidates"):
        load_verified_model(trained_project, outside, "knn")
    without_hash = {key: value for key, value in metadata.items() if key != "sha256_modelo"}
    with pytest.raises(ValueError, match="SHA-256"):
        load_verified_model(trained_project, without_hash, "knn")
