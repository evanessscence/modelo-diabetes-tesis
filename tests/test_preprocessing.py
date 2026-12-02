"""Pruebas técnicas del preprocesamiento con observaciones artificiales."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.exceptions import NotFittedError

from src.data_loader import LAB_COLUMNS
from src.dataset_config import V4
from src.preprocessing import build_svm_preprocessor, select_predictors


def artificial_data() -> pd.DataFrame:
    """Crea datos de prueba que incluyen columnas ajenas a la inferencia."""
    data = pd.DataFrame({column: [1.0, 2.0, 3.0] for column in ("edad_anios",) + LAB_COLUMNS})
    data["ptog_2h_mg_dl"] = [5.0, np.nan, 15.0]
    data["sexo"] = ["F", "M", "F"]
    data["seqn"] = [101, 102, 103]
    data["clasificacion"] = ["AR", "MR", "BR"]
    return data


def test_excludes_identifier_label_and_labeling_variables() -> None:
    selected = select_predictors(artificial_data())
    assert list(selected.columns) == list(V4.predictor_columns)
    assert len(selected.columns) == 8
    assert not {"glucemia_ayuno_mg_dl", "hba1c_porcentaje", "seqn", "clasificacion"} & set(selected)
    assert selected["ptog_2h_mg_dl"].isna().sum() == 1


def test_does_not_require_labeling_columns_at_inference() -> None:
    data = artificial_data().drop(columns=["glucemia_ayuno_mg_dl", "hba1c_porcentaje"])
    assert list(select_predictors(data).columns) == list(V4.predictor_columns)


def test_select_predictors_rejects_missing_or_invalid_columns() -> None:
    data = artificial_data().drop(columns="sexo")
    with pytest.raises(ValueError, match="Faltan columnas predictoras: sexo"):
        select_predictors(data)
    data = artificial_data()
    data["ptog_2h_mg_dl"] = data["ptog_2h_mg_dl"].astype(object)
    data.loc[0, "ptog_2h_mg_dl"] = "texto"
    with pytest.raises(ValueError, match="ptog_2h_mg_dl debe ser numérica"):
        select_predictors(data)


def test_preprocessor_learns_only_from_training_rows() -> None:
    training = select_predictors(artificial_data())
    preprocessor = build_svm_preprocessor()
    with pytest.raises(NotFittedError):
        preprocessor.transform(training)
    output = preprocessor.fit_transform(training)
    numeric = preprocessor.named_transformers_["numeric"]
    imputer = numeric.named_steps["imputer"]
    scaler = numeric.named_steps["scaler"]
    ptog_index = V4.numeric_predictors.index("ptog_2h_mg_dl")
    assert imputer.statistics_[ptog_index] == 10.0
    assert scaler.mean_[ptog_index] == 10.0
    assert output.shape == (3, len(V4.numeric_predictors) + 1 + 2)
    assert np.isfinite(output).all()

    validation = training.iloc[[0]].copy()
    validation.loc[:, "ptog_2h_mg_dl"] = np.nan
    validation.loc[:, "sexo"] = "X"
    transformed = preprocessor.transform(validation)
    assert imputer.statistics_[ptog_index] == 10.0
    assert scaler.mean_[ptog_index] == 10.0
    assert transformed.shape == (1, output.shape[1])
    assert transformed[0, ptog_index] == pytest.approx(0.0)
    assert transformed[0, -2:].tolist() == [0.0, 0.0]
    assert np.isfinite(transformed).all()
