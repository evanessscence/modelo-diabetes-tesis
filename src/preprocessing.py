"""Preparación de predictores para los experimentos de clasificación.

Los transformadores se construyen sin ajustar. Deben incluirse dentro del
pipeline del clasificador para que cada pliegue aprenda sus transformaciones
solo a partir de sus datos de entrenamiento.

Las columnas dependen de la especificación del conjunto (``src.dataset_config``).
Sin argumento se usa el conjunto activo del proyecto (v4).
"""

from __future__ import annotations

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.dataset_config import DatasetSpec, get_dataset


def select_predictors(
    data: pd.DataFrame, dataset: str | DatasetSpec | None = None
) -> pd.DataFrame:
    """Selecciona el esquema de entrada y excluye identificador y etiqueta.

    En v4 también quedan fuera glucemia en ayunas y HbA1c, porque definen la
    etiqueta. Los valores numéricos se convierten a ``float`` para que los
    faltantes puedan tratarse dentro del pipeline. No se calculan estadísticas.
    """

    spec = get_dataset() if dataset is None else get_dataset(dataset)
    missing = [column for column in spec.predictor_columns if column not in data.columns]
    if missing:
        raise ValueError(f"Faltan columnas predictoras: {', '.join(missing)}")

    predictors = data.loc[:, list(spec.predictor_columns)].copy()
    for column in spec.numeric_predictors:
        try:
            predictors[column] = pd.to_numeric(predictors[column], errors="raise").astype(float)
        except (TypeError, ValueError) as error:
            raise ValueError(f"La columna predictora {column} debe ser numérica") from error
    return predictors


def build_svm_preprocessor(dataset: str | DatasetSpec | None = None) -> ColumnTransformer:
    """Construye, sin ajustar, la imputación y codificación comunes.

    La usan KNN, SVM y Random Forest para compartir la misma representación.
    La mediana, la moda, las categorías y la escala se aprenden durante el
    ``fit`` del pipeline completo, nunca sobre el conjunto de prueba.
    """

    spec = get_dataset() if dataset is None else get_dataset(dataset)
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
            ("numeric", numeric_pipeline, list(spec.numeric_predictors)),
            ("categorical", categorical_pipeline, list(spec.categorical_predictors)),
        ],
        remainder="drop",
        sparse_threshold=0.0,
    )
