"""Entrenamiento KNN v2 con las nueve variables obligatorias.

KNN no admite ponderación de clases y, por decisión del proyecto, no se
aplica remuestreo: el desbalance no se maneja en este algoritmo.
"""

from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline

from src.preprocessing import V2_NUMERIC_PREDICTORS, build_preprocessor_v2
from src.training_v2 import train_candidate

PARAM_GRID = {
    "classifier__n_neighbors": [3, 5, 7, 11, 15, 25],
    "classifier__weights": ["uniform", "distance"],
    "classifier__p": [1, 2],
}
IMBALANCE_NOTE = "No maneja el desbalance: KNN no admite pesos de clase y no se aplicó remuestreo."


def build_pipeline(numeric_columns: tuple[str, ...] = V2_NUMERIC_PREDICTORS) -> Pipeline:
    """Estandarización obligatoria: KNN depende de distancias."""
    return Pipeline([("preprocessor", build_preprocessor_v2(scale=True, numeric_columns=numeric_columns)),
                     ("classifier", KNeighborsClassifier())])


if __name__ == "__main__":
    print(train_candidate("knn", build_pipeline(), PARAM_GRID, IMBALANCE_NOTE))
