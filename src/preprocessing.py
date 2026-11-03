"""Preparación de predictores para los experimentos de clasificación.

Los transformadores se construyen sin ajustar. Deben incluirse dentro del
pipeline del clasificador para que cada pliegue aprenda sus transformaciones
solo a partir de sus datos de entrenamiento.
"""

from __future__ import annotations

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.data_loader import PREDICTOR_COLUMNS


NUMERIC_PREDICTORS = tuple(column for column in PREDICTOR_COLUMNS if column != "sexo")
CATEGORICAL_PREDICTORS = ("sexo",)


def select_predictors(data: pd.DataFrame) -> pd.DataFrame:
    """Selecciona el esquema de entrada y excluye identificador y etiqueta.

    Los valores numéricos se convierten a ``float`` para que los faltantes
    puedan tratarse dentro del pipeline. No se calculan estadísticas aquí.
    """

    missing = [column for column in PREDICTOR_COLUMNS if column not in data.columns]
    if missing:
        raise ValueError(f"Faltan columnas predictoras: {', '.join(missing)}")

    predictors = data.loc[:, list(PREDICTOR_COLUMNS)].copy()
    for column in NUMERIC_PREDICTORS:
        try:
            predictors[column] = pd.to_numeric(predictors[column], errors="raise").astype(float)
        except (TypeError, ValueError) as error:
            raise ValueError(f"La columna predictora {column} debe ser numérica") from error
    return predictors


def build_svm_preprocessor() -> ColumnTransformer:
    """Construye, sin ajustar, la imputación y codificación usadas por SVM.

    La mediana, la moda, las categorías y la escala se aprenden durante el
    ``fit`` del pipeline completo, nunca sobre el conjunto de prueba.
    """

    numeric_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(
                    strategy="median", add_indicator=True, keep_empty_features=True
                ),
            ),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, list(NUMERIC_PREDICTORS)),
            ("categorical", categorical_pipeline, list(CATEGORICAL_PREDICTORS)),
        ],
        remainder="drop",
        sparse_threshold=0.0,
    )
