"""Los scores exportados reproducen las matrices de confusión ya reportadas."""

import json

import pandas as pd
import pytest

from src.training_v2 import PROJECT_ROOT

RESULTS = PROJECT_ROOT / "results/v2"
ORDER = ["AR", "MR", "BR"]


@pytest.mark.parametrize("name", ["knn", "svm", "random_forest"])
def test_scores_reproduce_reported_confusion(name):
    path = RESULTS / name / "scores_prueba.csv"
    if not path.is_file():
        pytest.skip("Scores no exportados")
    scores = pd.read_csv(path, sep=";")
    reported = json.loads((RESULTS / name / "metricas_prueba.json").read_text())["prueba_etiqueta_modelo"]
    matrix = pd.crosstab(scores["etiqueta_modelo"], scores["estimada"]).reindex(index=ORDER, columns=ORDER, fill_value=0)
    assert matrix.to_numpy().tolist() == reported["matriz_confusion"]
    assert (scores[ORDER].sum(axis=1) - 1).abs().max() < 1e-6
    assert not set(scores.columns) & {"glucemia_ayuno_mg_dl", "hba1c_porcentaje", "edad_anios", "sexo"}
