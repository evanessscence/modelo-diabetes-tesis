"""Entrenamiento Random Forest v2 con pesos de clase por submuestra."""

from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline

from src.preprocessing import V2_NUMERIC_PREDICTORS, build_preprocessor_v2
from src.training_v2 import train_candidate

PARAM_GRID = {
    "classifier__max_depth": [None, 16, 8],
    "classifier__min_samples_leaf": [1, 3, 10],
    "classifier__max_features": ["sqrt", None],
}
IMBALANCE_NOTE = "class_weight='balanced_subsample' en RandomForestClassifier."


def build_pipeline(numeric_columns: tuple[str, ...] = V2_NUMERIC_PREDICTORS) -> Pipeline:
    """Sin estandarización: los árboles no dependen de la escala."""
    forest = RandomForestClassifier(n_estimators=300, class_weight="balanced_subsample",
                                    random_state=42, n_jobs=1)
    return Pipeline([("preprocessor", build_preprocessor_v2(scale=False, numeric_columns=numeric_columns)),
                     ("classifier", forest)])


if __name__ == "__main__":
    print(train_candidate("random_forest", build_pipeline(), PARAM_GRID, IMBALANCE_NOTE))
