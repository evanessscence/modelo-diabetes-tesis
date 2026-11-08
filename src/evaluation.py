"""Métricas comunes para comparar clasificadores de tres categorías."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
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


# ---------------------------------------------------------------------------
# Funciones añadidas para la versión 2 (calibración e intervalos bootstrap)
# ---------------------------------------------------------------------------


def calibration_rows(
    y_true: Sequence[str],
    probabilities: np.ndarray | pd.DataFrame,
    classes: Sequence[str],
    n_bins: int = 10,
) -> list[dict]:
    """Tabla de calibración uno contra el resto, con intervalos por cuantiles.

    Cada fila informa el tamaño del intervalo, la probabilidad media estimada
    y la frecuencia observada de la clase. Los empates en probabilidades
    pueden fusionar intervalos, por lo que puede haber menos de ``n_bins``.
    """

    truth, scores, class_order = _validated_inputs(y_true, probabilities, classes)
    rows = []
    for index, category in enumerate(class_order):
        predicted = scores[:, index]
        observed = (truth == category).astype(float)
        edges = np.unique(np.quantile(predicted, np.linspace(0, 1, n_bins + 1)))
        bins = np.clip(np.searchsorted(edges, predicted, side="right") - 1, 0, max(len(edges) - 2, 0))
        for bin_id in np.unique(bins):
            mask = bins == bin_id
            rows.append({
                "categoria": category,
                "intervalo": int(bin_id),
                "limite_inferior": float(predicted[mask].min()),
                "limite_superior": float(predicted[mask].max()),
                "n": int(mask.sum()),
                "positivos": int(observed[mask].sum()),
                "probabilidad_media_estimada": float(predicted[mask].mean()),
                "frecuencia_observada": float(observed[mask].mean()),
            })
    return rows


def expected_calibration_error(rows: list[dict]) -> dict[str, float]:
    """Error de calibración esperado por clase a partir de ``calibration_rows``."""

    result: dict[str, float] = {}
    for category in sorted({row["categoria"] for row in rows}):
        selected = [row for row in rows if row["categoria"] == category]
        total = sum(row["n"] for row in selected)
        result[category] = float(sum(
            row["n"] * abs(row["probabilidad_media_estimada"] - row["frecuencia_observada"])
            for row in selected
        ) / total)
    return result


def bootstrap_confidence_intervals(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    probabilities: np.ndarray | pd.DataFrame,
    classes: Sequence[str],
    n_resamples: int = 1000,
    random_state: int = 42,
    confidence: float = 0.95,
) -> dict:
    """Intervalos percentil por remuestreo de observaciones (bootstrap no paramétrico).

    Se omiten las réplicas en las que alguna clase no aparece, porque AUC y
    especificidad no son estimables; su número se informa.
    """

    truth, scores, class_order = _validated_inputs(y_true, probabilities, classes)
    predictions = np.asarray(y_pred)
    rng = np.random.default_rng(random_state)
    samples: dict[str, list[float]] = {}
    skipped = 0
    for _ in range(n_resamples):
        index = rng.integers(0, truth.size, truth.size)
        if set(truth[index]) != RISK_CATEGORIES:
            skipped += 1
            continue
        result = evaluate_multiclass(truth[index], predictions[index], scores[index], class_order)
        for category, values in result["por_clase"].items():
            for name, value in values.items():
                if name != "soporte":
                    samples.setdefault(f"{category}.{name}", []).append(value)
        samples.setdefault("macro.f1", []).append(result["promedio_macro"]["f1"])
        samples.setdefault("macro.roc_auc_ovr", []).append(result["promedio_macro"]["roc_auc_ovr"])
        samples.setdefault("exactitud", []).append(result["exactitud"])
        samples.setdefault("brier_multiclase", []).append(result["brier_multiclase"])
    alpha = (1 - confidence) / 2
    return {
        "metodo": "bootstrap percentil, remuestreo de observaciones con reemplazo",
        "replicas_solicitadas": n_resamples,
        "replicas_omitidas_por_clase_ausente": skipped,
        "semilla": random_state,
        "nivel_confianza": confidence,
        "intervalos": {
            name: [float(np.quantile(values, alpha)), float(np.quantile(values, 1 - alpha))]
            for name, values in samples.items()
        },
    }


def wilson_interval(successes: int, total: int, confidence: float = 0.95) -> tuple[float, float] | None:
    """Intervalo de Wilson para una proporción (adecuado con muestras pequeñas).

    Devuelve ``None`` si ``total`` es 0.
    """

    if total == 0:
        return None
    from scipy.stats import norm

    z = float(norm.ppf(1 - (1 - confidence) / 2))
    p = successes / total
    denominator = 1 + z**2 / total
    center = (p + z**2 / (2 * total)) / denominator
    half = z * np.sqrt(p * (1 - p) / total + z**2 / (4 * total**2)) / denominator
    return float(max(0.0, center - half)), float(min(1.0, center + half))
