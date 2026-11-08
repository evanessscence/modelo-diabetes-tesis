"""Entrenamiento SVM v2 (kernel RBF) con calibración sigmoide interna.

``SVC`` no produce probabilidades nativas; se calibra con
``CalibratedClassifierCV`` (3 pliegues internos del entrenamiento).
"""

from sklearn.calibration import CalibratedClassifierCV
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

from src.preprocessing import V2_NUMERIC_PREDICTORS, build_preprocessor_v2
from src.training_v2 import train_candidate

PARAM_GRID = {
    "classifier__estimator__C": [0.1, 1, 10, 100, 1000, 10000],
    "classifier__estimator__gamma": ["scale", 0.01, 0.1],
}
IMBALANCE_NOTE = "class_weight='balanced' en SVC."


def build_pipeline(numeric_columns: tuple[str, ...] = V2_NUMERIC_PREDICTORS) -> Pipeline:
    svc = SVC(kernel="rbf", class_weight="balanced", random_state=42)
    return Pipeline([("preprocessor", build_preprocessor_v2(scale=True, numeric_columns=numeric_columns)),
                     ("classifier", CalibratedClassifierCV(svc, method="sigmoid", cv=3))])


if __name__ == "__main__":
    print(train_candidate("svm", build_pipeline(), PARAM_GRID, IMBALANCE_NOTE))
