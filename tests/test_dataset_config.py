"""Invariantes de las especificaciones de conjuntos, sin leer datos clínicos."""

from __future__ import annotations

from dataclasses import replace

import pytest

from src.data_loader import PREDICTOR_COLUMNS
from src.dataset_config import DATASETS, DEFAULT_DATASET, V3, V4, get_dataset


def test_v4_excludes_glucose_and_hba1c_from_predictors() -> None:
    assert V4.target_column == "clasificacion"
    assert V4.excluded_predictors == ("glucemia_ayuno_mg_dl", "hba1c_porcentaje")
    assert V4.predictor_columns == (
        "edad_anios",
        "sexo",
        "ptog_2h_mg_dl",
        "insulina_ayuno_uU_ml",
        "colesterol_total_mg_dl",
        "hdl_mg_dl",
        "ldl_mg_dl",
        "trigliceridos_mg_dl",
    )
    assert "sexo" not in V4.numeric_predictors


def test_v3_keeps_original_schema_and_paths() -> None:
    assert V3.predictor_columns == PREDICTOR_COLUMNS
    assert V3.metadata_version == 1
    assert V3.train_path.as_posix() == "data/processed/dataset_NHANES_entrenamiento.csv"


def test_partitions_do_not_share_paths() -> None:
    paths = [
        path
        for spec in DATASETS.values()
        for path in (spec.train_path, spec.test_path, spec.manifest_path, spec.metadata_path)
    ]
    assert len(paths) == len(set(paths))


def test_default_and_unknown_dataset() -> None:
    assert DEFAULT_DATASET == "v4"
    assert get_dataset() is V4
    assert get_dataset(V3) is V3
    with pytest.raises(ValueError, match="Conjunto desconocido"):
        get_dataset("v9")


def test_spec_rejects_labeling_variable_as_predictor() -> None:
    with pytest.raises(ValueError, match="variable de etiquetado"):
        replace(V4, predictor_columns=V4.predictor_columns + ("hba1c_porcentaje",))
    with pytest.raises(ValueError, match="identificador o la etiqueta"):
        replace(V4, predictor_columns=V4.predictor_columns + ("clasificacion",))
