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


# ---------------------------------------------------------------------------
# Versión 2: nueve variables obligatorias, sin imputación (v1 no se modifica)
# ---------------------------------------------------------------------------

from src.data_loader import V2_REQUIRED_COLUMNS  # noqa: E402

V2_NUMERIC_PREDICTORS = tuple(c for c in V2_REQUIRED_COLUMNS if c != "sexo")


def select_predictors_v2(data: pd.DataFrame) -> pd.DataFrame:
    """Selecciona las nueve variables v2 y rechaza faltantes en lugar de imputar."""

    missing = [column for column in V2_REQUIRED_COLUMNS if column not in data.columns]
    if missing:
        raise ValueError(f"Faltan columnas predictoras v2: {', '.join(missing)}")
    predictors = data.loc[:, list(V2_REQUIRED_COLUMNS)].copy()
    for column in V2_NUMERIC_PREDICTORS:
        predictors[column] = pd.to_numeric(predictors[column], errors="raise").astype(float)
    if predictors.isna().any().any():
        raise ValueError("La versión 2 no admite valores faltantes en las nueve variables")
    return predictors


def build_preprocessor_v2(
    scale: bool = True, numeric_columns: tuple[str, ...] = V2_NUMERIC_PREDICTORS
) -> ColumnTransformer:
    """Construye, sin ajustar, el preprocesamiento v2 (sin imputadores).

    ``scale=False`` deja pasar los valores numéricos sin estandarizar
    (Random Forest no depende de la escala). ``numeric_columns`` permite el
    análisis complementario con un subconjunto de variables.
    """

    numeric = StandardScaler() if scale else "passthrough"
    return ColumnTransformer(
        transformers=[
            ("numeric", numeric, list(numeric_columns)),
            ("categorical", OneHotEncoder(handle_unknown="error", sparse_output=False), ["sexo"]),
        ],
        remainder="drop",
        sparse_threshold=0.0,
    )
