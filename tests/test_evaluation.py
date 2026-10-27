"""Pruebas de métricas con etiquetas y probabilidades artificiales."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.evaluation import (
    evaluate_multiclass,
    make_stratified_cv,
    roc_curve_rows,
)


CLASSES = ("AR", "MR", "BR")
TRUTH = ("AR", "AR", "MR", "MR", "BR", "BR")
PREDICTIONS = ("AR", "MR", "MR", "BR", "BR", "BR")
PROBABILITIES = np.array(
    [
        [0.8, 0.1, 0.1],
        [0.4, 0.5, 0.1],
        [0.2, 0.7, 0.1],
        [0.1, 0.4, 0.5],
        [0.1, 0.2, 0.7],
        [0.1, 0.2, 0.7],
    ]
)


def test_multiclass_metrics_match_known_counts() -> None:
    result = evaluate_multiclass(TRUTH, PREDICTIONS, PROBABILITIES, CLASSES)

    assert result["clases"] == list(CLASSES)
    assert result["n_observaciones"] == 6
    assert result["matriz_confusion"] == [[1, 1, 0], [0, 1, 1], [0, 0, 2]]
    assert result["exactitud"] == pytest.approx(4 / 6)
    assert result["por_clase"]["AR"]["sensibilidad"] == pytest.approx(0.5)
    assert result["por_clase"]["MR"]["especificidad"] == pytest.approx(0.75)
    assert result["por_clase"]["BR"]["precision"] == pytest.approx(2 / 3)
    assert result["por_clase"]["MR"]["roc_auc_ovr"] == pytest.approx(0.875)
    assert result["promedio_macro"]["roc_auc_ovr"] == pytest.approx(23 / 24)
    assert result["promedio_ponderado"]["sensibilidad"] == pytest.approx(4 / 6)

    # Brier multiclase: suma de tres errores cuadrados por observación.
    expected_brier = (
        0.06 + 0.62 + 0.14 + 0.62 + 0.14 + 0.14
    ) / 6
    assert result["brier_multiclase"] == pytest.approx(expected_brier)


def test_roc_rows_are_labelled_and_serializable() -> None:
    rows = roc_curve_rows(TRUTH, PROBABILITIES, CLASSES)

    assert {row["categoria"] for row in rows} == set(CLASSES)
    assert all(set(row) == {"categoria", "fpr", "tpr", "umbral"} for row in rows)
    for category in CLASSES:
        category_rows = [row for row in rows if row["categoria"] == category]
        assert category_rows[0]["fpr"] == 0.0
        assert category_rows[0]["tpr"] == 0.0
        assert category_rows[-1]["fpr"] == 1.0
        assert category_rows[-1]["tpr"] == 1.0
        assert category_rows[0]["umbral"] is None


@pytest.mark.parametrize(
    ("probabilities", "message"),
    [
        (np.ones((6, 2)), "una columna por clase"),
        (np.array([[0.2, 0.2, 0.2]] * 6), "sumar 1"),
        (np.array([[np.nan, 0.5, 0.5]] * 6), "valores finitos"),
        (
            pd.DataFrame(PROBABILITIES, columns=("MR", "AR", "BR")),
            "orden de classes",
        ),
    ],
)
def test_invalid_probabilities_are_rejected(probabilities, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        evaluate_multiclass(TRUTH, PREDICTIONS, probabilities, CLASSES)


def test_undefined_auc_and_invalid_prediction_are_rejected() -> None:
    with pytest.raises(ValueError, match="Cada categoría debe estar presente"):
        evaluate_multiclass(TRUTH[:4], PREDICTIONS[:4], PROBABILITIES[:4], CLASSES)
    with pytest.raises(ValueError, match="y_pred contiene categorías"):
        evaluate_multiclass(
            TRUTH, ("AR", "MR", "MR", "BR", "BR", "otro"), PROBABILITIES, CLASSES
        )


def test_stratified_cv_is_reproducible_and_rejects_one_fold() -> None:
    labels = np.array(CLASSES * 6)
    data = np.arange(labels.size)
    first = list(make_stratified_cv(random_state=17, n_splits=3).split(data, labels))
    second = list(make_stratified_cv(random_state=17, n_splits=3).split(data, labels))

    for (train_a, validation_a), (train_b, validation_b) in zip(first, second):
        np.testing.assert_array_equal(train_a, train_b)
        np.testing.assert_array_equal(validation_a, validation_b)
        assert set(train_a).isdisjoint(validation_a)
        assert {label: sum(labels[validation_a] == label) for label in CLASSES} == {
            "AR": 2,
            "MR": 2,
            "BR": 2,
        }

    with pytest.raises(ValueError, match="al menos 2"):
        make_stratified_cv(n_splits=1)
