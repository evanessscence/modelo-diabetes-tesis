"""Pruebas técnicas del preprocesamiento con observaciones artificiales."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.exceptions import NotFittedError

from src.data_loader import PREDICTOR_COLUMNS
from src.preprocessing import (
    NUMERIC_PREDICTORS,
    build_svm_preprocessor,
    select_predictors,
)


def artificial_data() -> pd.DataFrame:
    """Crea un conjunto pequeño destinado exclusivamente a pruebas funcionales."""

    data = pd.DataFrame(
        {column: [1.0, 2.0, 3.0] for column in NUMERIC_PREDICTORS}
    )
    data["glucemia_ayuno_mg_dl"] = [10.0, np.nan, 30.0]
    data["sexo"] = ["F", "M", "F"]
    data["seqn"] = [101, 102, 103]
    data["categoria_riesgo"] = ["AR", "MR", "BR"]
    return data


def test_select_predictors_excludes_identifier_and_target() -> None:
    selected = select_predictors(artificial_data())

    assert list(selected.columns) == list(PREDICTOR_COLUMNS)
    assert "seqn" not in selected.columns
    assert "categoria_riesgo" not in selected.columns
    assert selected["glucemia_ayuno_mg_dl"].isna().sum() == 1


def test_select_predictors_rejects_missing_or_invalid_columns() -> None:
    data = artificial_data().drop(columns="sexo")
    with pytest.raises(ValueError, match="Faltan columnas predictoras: sexo"):
        select_predictors(data)

    data = artificial_data()
    data["glucemia_ayuno_mg_dl"] = data["glucemia_ayuno_mg_dl"].astype(object)
    data.loc[0, "glucemia_ayuno_mg_dl"] = "texto"
    with pytest.raises(ValueError, match="glucemia_ayuno_mg_dl debe ser numérica"):
        select_predictors(data)


def test_svm_preprocessor_learns_only_from_training_rows() -> None:
    training = select_predictors(artificial_data())
    preprocessor = build_svm_preprocessor()

    with pytest.raises(NotFittedError):
        preprocessor.transform(training)

    train_output = preprocessor.fit_transform(training)
    numeric = preprocessor.named_transformers_["numeric"]
    imputer = numeric.named_steps["imputer"]
    scaler = numeric.named_steps["scaler"]
    glucose_index = NUMERIC_PREDICTORS.index("glucemia_ayuno_mg_dl")

    assert imputer.statistics_[glucose_index] == 20.0
    assert scaler.mean_[glucose_index] == 20.0
    assert train_output.shape == (3, len(NUMERIC_PREDICTORS) + 1 + 2)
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
