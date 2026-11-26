"""Pruebas técnicas del preprocesamiento con observaciones artificiales."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.exceptions import NotFittedError

from src.data_loader import LAB_COLUMNS, PREDICTOR_COLUMNS
from src.dataset_config import V3, V4
from src.preprocessing import build_svm_preprocessor, select_predictors


NUMERIC_PREDICTORS = V3.numeric_predictors


def artificial_data() -> pd.DataFrame:
    """Crea un conjunto pequeño destinado exclusivamente a pruebas funcionales."""

    data = pd.DataFrame(
        {column: [1.0, 2.0, 3.0] for column in ("edad_anios",) + LAB_COLUMNS}
    )
    data["glucemia_ayuno_mg_dl"] = [10.0, np.nan, 30.0]
    data["ptog_2h_mg_dl"] = [5.0, np.nan, 15.0]
    data["sexo"] = ["F", "M", "F"]
    data["seqn"] = [101, 102, 103]
    data["categoria_riesgo"] = ["AR", "MR", "BR"]
    data["clasificacion"] = ["AR", "MR", "BR"]
    return data


def test_select_predictors_excludes_identifier_and_target() -> None:
    selected = select_predictors(artificial_data(), V3)

    assert list(selected.columns) == list(PREDICTOR_COLUMNS)
    assert "seqn" not in selected.columns
    assert "categoria_riesgo" not in selected.columns
    assert selected["glucemia_ayuno_mg_dl"].isna().sum() == 1


def test_v4_excludes_labeling_variables_and_is_default() -> None:
    selected = select_predictors(artificial_data(), V4)

    assert list(selected.columns) == list(V4.predictor_columns)
    assert len(selected.columns) == 8
    for column in ("glucemia_ayuno_mg_dl", "hba1c_porcentaje", "seqn", "clasificacion"):
        assert column not in selected.columns
    assert list(select_predictors(artificial_data()).columns) == list(V4.predictor_columns)


def test_v4_does_not_require_labeling_columns_at_inference() -> None:
    data = artificial_data().drop(columns=["glucemia_ayuno_mg_dl", "hba1c_porcentaje"])
    assert list(select_predictors(data, V4).columns) == list(V4.predictor_columns)
    with pytest.raises(ValueError, match="glucemia_ayuno_mg_dl"):
        select_predictors(data, V3)


def test_select_predictors_rejects_missing_or_invalid_columns() -> None:
    data = artificial_data().drop(columns="sexo")
    with pytest.raises(ValueError, match="Faltan columnas predictoras: sexo"):
        select_predictors(data, V3)

    data = artificial_data()
    data["glucemia_ayuno_mg_dl"] = data["glucemia_ayuno_mg_dl"].astype(object)
    data.loc[0, "glucemia_ayuno_mg_dl"] = "texto"
    with pytest.raises(ValueError, match="glucemia_ayuno_mg_dl debe ser numérica"):
        select_predictors(data, V3)


def test_svm_preprocessor_learns_only_from_training_rows() -> None:
    training = select_predictors(artificial_data(), V3)
    preprocessor = build_svm_preprocessor(V3)

    with pytest.raises(NotFittedError):
        preprocessor.transform(training)

    train_output = preprocessor.fit_transform(training)
    numeric = preprocessor.named_transformers_["numeric"]
    imputer = numeric.named_steps["imputer"]
    scaler = numeric.named_steps["scaler"]
    glucose_index = NUMERIC_PREDICTORS.index("glucemia_ayuno_mg_dl")

    assert imputer.statistics_[glucose_index] == 20.0
    assert scaler.mean_[glucose_index] == 20.0
    # Nueve numéricas, dos indicadores de faltantes (glucemia y PTOG) y dos de sexo.
    assert train_output.shape == (3, len(NUMERIC_PREDICTORS) + 2 + 2)
    assert np.isfinite(train_output).all()

    validation = training.iloc[[0]].copy()
    validation.loc[:, "glucemia_ayuno_mg_dl"] = np.nan
    validation.loc[:, "sexo"] = "X"
    validation_output = preprocessor.transform(validation)

    assert imputer.statistics_[glucose_index] == 20.0
    assert scaler.mean_[glucose_index] == 20.0
    assert validation_output.shape == (1, train_output.shape[1])
    assert validation_output[0, glucose_index] == pytest.approx(0.0)
    assert validation_output[0, -2:].tolist() == [0.0, 0.0]
    assert np.isfinite(validation_output).all()


def test_v4_preprocessor_imputes_optional_ptog_from_training() -> None:
    training = select_predictors(artificial_data(), V4)
    preprocessor = build_svm_preprocessor(V4)
    output = preprocessor.fit_transform(training)
    imputer = preprocessor.named_transformers_["numeric"].named_steps["imputer"]
    ptog_index = V4.numeric_predictors.index("ptog_2h_mg_dl")

    assert imputer.statistics_[ptog_index] == 10.0
    # Siete numéricas, un indicador de PTOG faltante y dos columnas de sexo.
    assert output.shape == (3, len(V4.numeric_predictors) + 1 + 2)
    assert np.isfinite(output).all()
