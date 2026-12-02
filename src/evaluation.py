"""Métricas comunes para comparar clasificadores de tres categorías."""

from __future__ import annotations

import csv
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold


RISK_CATEGORIES = frozenset({"AR", "MR", "BR"})


def make_stratified_cv(
    random_state: int = 42, n_splits: int = 5
) -> StratifiedKFold:
    """Crea pliegues reproducibles para la validación de los tres algoritmos."""

    if n_splits < 2:
        raise ValueError("n_splits debe ser al menos 2")
    return StratifiedKFold(
        n_splits=n_splits, shuffle=True, random_state=random_state
    )


def out_of_fold_predictions(
    model,
    predictors: pd.DataFrame,
    target: pd.Series,
    classes: Sequence[str],
    cv: StratifiedKFold,
) -> tuple[np.ndarray, np.ndarray, list[float]]:
    """Predice cada fila con una copia del modelo ajustada en los otros pliegues.

    Cada copia se ajusta desde cero con ``clone``; imputación y escalado se
    aprenden solo con las filas de entrenamiento del pliegue. Devuelve las
    categorías, las probabilidades en el orden de ``classes`` y el F1 macro
    de cada pliegue.
    """

    class_order = list(classes)
    predicted = np.empty(len(target), dtype=object)
    probabilities = np.empty((len(target), len(class_order)), dtype=float)
    covered = np.zeros(len(target), dtype=bool)
    fold_scores: list[float] = []
    for train_indices, validation_indices in cv.split(predictors, target):
        fold_model = clone(model)
        fold_model.fit(predictors.iloc[train_indices], target.iloc[train_indices])
        if list(fold_model.classes_) != class_order:
            raise RuntimeError("Las clases cambiaron entre pliegues de validación")
        fold_predictions = fold_model.predict(predictors.iloc[validation_indices])
        predicted[validation_indices] = fold_predictions
        probabilities[validation_indices] = fold_model.predict_proba(
            predictors.iloc[validation_indices]
        )
        fold_scores.append(
            float(f1_score(target.iloc[validation_indices], fold_predictions, average="macro"))
        )
        covered[validation_indices] = True
    if not covered.all():
        raise RuntimeError("La validación cruzada dejó observaciones sin evaluar")
    return predicted, probabilities, fold_scores


def write_confusion_csv(path: Path, classes: Sequence[str], matrix: list[list[int]]) -> None:
    """Guarda la matriz de confusión con filas reales y columnas predichas."""

    with path.open("w", encoding="utf-8", newline="") as target:
        writer = csv.writer(target, delimiter=";")
        writer.writerow(["clase_real"] + [f"predicho_{category}" for category in classes])
        for category, counts in zip(classes, matrix, strict=True):
            writer.writerow([category] + counts)


def write_roc_csv(path: Path, rows: list[dict]) -> None:
    """Guarda los puntos ROC uno contra el resto de cada categoría."""

    with path.open("w", encoding="utf-8", newline="") as target:
        writer = csv.DictWriter(
            target,
            fieldnames=("categoria", "fpr", "tpr", "umbral"),
            delimiter=";",
        )
        writer.writeheader()
        writer.writerows(rows)


def _validated_inputs(
    y_true: Sequence[str],
    probabilities: np.ndarray | pd.DataFrame,
    classes: Sequence[str],
) -> tuple[np.ndarray, np.ndarray, tuple[str, ...]]:
    """Verifica clases, filas y probabilidades antes de calcular métricas."""

    class_order = tuple(classes)
    if len(class_order) != 3 or set(class_order) != RISK_CATEGORIES:
        raise ValueError("classes debe contener AR, MR y BR exactamente una vez")

    truth = np.asarray(y_true)
    if truth.ndim != 1 or truth.size == 0:
        raise ValueError("y_true debe ser un vector no vacío")
    if not np.isin(truth, class_order).all():
        raise ValueError("y_true contiene categorías fuera de classes")
    if set(truth) != RISK_CATEGORIES:
        raise ValueError(
            "Cada categoría debe estar presente en y_true para calcular ROC/AUC"
        )

    if isinstance(probabilities, pd.DataFrame):
        if list(probabilities.columns) != list(class_order):
            raise ValueError(
                "Las columnas de probabilities deben seguir exactamente el orden de classes"
            )
    try:
        scores = np.asarray(probabilities, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError("probabilities debe contener números") from exc
    if scores.shape != (truth.size, len(class_order)):
        raise ValueError(
            "probabilities debe tener una fila por observación y una columna por clase"
        )
    if not np.isfinite(scores).all() or ((scores < 0) | (scores > 1)).any():
        raise ValueError("probabilities debe contener valores finitos entre 0 y 1")
    if not np.allclose(scores.sum(axis=1), 1.0, atol=1e-6, rtol=0):
        raise ValueError("Las probabilidades de cada fila deben sumar 1")
    return truth, scores, class_order


def evaluate_multiclass(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    probabilities: np.ndarray | pd.DataFrame,
    classes: Sequence[str],
) -> dict:
    """Evalúa las tres categorías con métricas de clase y promedios comparables.

    ``classes`` debe ser el orden exacto de columnas de ``probabilities``;
    para salidas de scikit-learn se debe pasar ``estimator.classes_``.
    El Brier multiclase es la media de la suma de errores cuadráticos de
    probabilidad por fila, sin dividir entre el número de categorías.
    """

    truth, scores, class_order = _validated_inputs(y_true, probabilities, classes)
    predictions = np.asarray(y_pred)
    if predictions.ndim != 1 or predictions.size != truth.size:
        raise ValueError("y_pred debe tener una categoría por observación")
    if not np.isin(predictions, class_order).all():
        raise ValueError("y_pred contiene categorías fuera de classes")

    matrix = confusion_matrix(truth, predictions, labels=class_order)
    precision, recall, f1, support = precision_recall_fscore_support(
        truth, predictions, labels=class_order, zero_division=0
    )
    total = int(matrix.sum())
    specificity = []
    auc = []
    for index, category in enumerate(class_order):
        positives = matrix[index, :].sum()
        negatives = total - positives
        false_positives = matrix[:, index].sum() - matrix[index, index]
        specificity.append(float((negatives - false_positives) / negatives))
        auc.append(
            float(roc_auc_score(truth == category, scores[:, index]))
        )

    one_hot = (truth[:, None] == np.asarray(class_order)[None, :]).astype(float)
    brier = float(np.mean(np.sum((scores - one_hot) ** 2, axis=1)))
    by_class = {
        category: {
            "soporte": int(support[index]),
            "precision": float(precision[index]),
            "sensibilidad": float(recall[index]),
            "especificidad": specificity[index],
            "f1": float(f1[index]),
            "roc_auc_ovr": auc[index],
        }
        for index, category in enumerate(class_order)
    }
    metrics_by_name = {
        "precision": precision,
        "sensibilidad": recall,
        "especificidad": specificity,
        "f1": f1,
        "roc_auc_ovr": auc,
    }
    macro = {
        name: float(np.mean(values)) for name, values in metrics_by_name.items()
    }
    weighted = {
        name: float(np.average(values, weights=support))
        for name, values in metrics_by_name.items()
        if name != "roc_auc_ovr"
    }
    return {
        "clases": list(class_order),
        "n_observaciones": total,
        "matriz_confusion": matrix.tolist(),
        "exactitud": float(accuracy_score(truth, predictions)),
        "por_clase": by_class,
        "promedio_macro": macro,
        "promedio_ponderado": weighted,
        "brier_multiclase": brier,
    }


def roc_curve_rows(
    y_true: Sequence[str],
    probabilities: np.ndarray | pd.DataFrame,
    classes: Sequence[str],
) -> list[dict]:
    """Devuelve los puntos ROC uno contra el resto para cada categoría.

    El umbral inicial infinito se representa con ``None`` para permitir
    la serialización estricta de los resultados en JSON.
    """

    truth, scores, class_order = _validated_inputs(y_true, probabilities, classes)
    rows = []
    for index, category in enumerate(class_order):
        fpr, tpr, thresholds = roc_curve(truth == category, scores[:, index])
        rows.extend(
            {
                "categoria": category,
                "fpr": float(false_positive_rate),
                "tpr": float(true_positive_rate),
                "umbral": float(threshold) if np.isfinite(threshold) else None,
            }
            for false_positive_rate, true_positive_rate, threshold in zip(
                fpr, tpr, thresholds
            )
        )
    return rows
