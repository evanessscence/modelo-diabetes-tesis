"""Diagnóstico de la PTOG imputada en los candidatos v4 (solo 80 % de entrenamiento).

Reutiliza la partición, los pliegues, los modelos guardados (con sus
hiperparámetros ya seleccionados) y las métricas del proyecto. No modifica
modelos, metadatos ni resultados existentes, y no lee el 20 % de prueba.

Ejecución desde la raíz del repositorio, con el entorno activado:
    python scripts/diagnostico_ptog.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.inspection import permutation_importance
from sklearn.model_selection import cross_val_predict

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.candidates import find_candidate_metadata, load_verified_model  # noqa: E402
from src.dataset_config import V4  # noqa: E402
from src.evaluation import evaluate_multiclass, make_stratified_cv  # noqa: E402
from src.split_data import load_training_partition  # noqa: E402


OUTPUT_PATH = Path("results/metrics/diagnostico_ptog.txt")
ALGORITHMS = (("knn", "KNN"), ("svm", "SVM"), ("random_forest", "Random Forest"))
INDICATOR_PARAMETER = {
    "knn": "preprocessing__numeric__imputer__add_indicator",
    "svm": "estimator__preprocessing__numeric__imputer__add_indicator",
    "random_forest": "preprocessing__numeric__imputer__add_indicator",
}
PTOG = "ptog_2h_mg_dl"
SEED = 42
FOLDS = 5
PERMUTATION_REPEATS = 10
SMALL_CLASS = 50
TOLERANCE = 1e-9


def pct(value: float) -> str:
    """Porcentaje con tres decimales, como en el output v4."""

    return f"{100 * value:8.3f}%"


def mean_sd(values: list[float]) -> str:
    """Media ± desviación estándar poblacional (ddof=0) en porcentaje."""

    array = np.asarray(values, dtype=float)
    return f"{100 * array.mean():7.3f}% ± {100 * array.std(ddof=0):6.3f}%"


def preprocessor_of(model: object):
    """Devuelve el paso de preprocesamiento (también dentro de la calibración de SVM)."""

    estimator = getattr(model, "estimator", None)
    pipeline = estimator if estimator is not None and hasattr(estimator, "named_steps") else model
    return pipeline.named_steps["preprocessing"]


def oof_probabilities(model, predictors, target, cv) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Probabilidades fuera de pliegue con cross_val_predict y clase = argmax."""

    classes = sorted(target.unique())
    probabilities = cross_val_predict(model, predictors, target, cv=cv, method="predict_proba")
    predicted = np.asarray(classes, dtype=object)[probabilities.argmax(axis=1)]
    return probabilities, predicted, classes


def fold_metrics(target, predicted, probabilities, classes, cv, predictors) -> list[dict]:
    """F1 macro, AUC macro y sensibilidad AR de cada pliegue de validación."""

    rows = []
    truth = target.to_numpy()
    for train_index, validation_index in cv.split(predictors, target):
        metrics = evaluate_multiclass(
            truth[validation_index],
            predicted[validation_index],
            probabilities[validation_index],
            classes,
        )
        rows.append(
            {
                "f1": metrics["promedio_macro"]["f1"],
                "auc": metrics["promedio_macro"]["roc_auc_ovr"],
                "sens_ar": metrics["por_clase"]["AR"]["sensibilidad"],
            }
        )
    return rows


def subgroup_block(
    label: str, name: str, mask, target, predicted, probabilities, classes, notes
) -> tuple[list[str], dict | None]:
    """Tabla de métricas de un subgrupo de PTOG para un modelo."""

    truth = target.to_numpy()[mask]
    counts = {category: int((truth == category).sum()) for category in classes}
    lines = [f"\n  Subgrupo: {name} (n={int(mask.sum())})"]
    lines.append("    n por clase: " + " | ".join(f"{c}={counts[c]}" for c in classes))
    for category, count in counts.items():
        if count < SMALL_CLASS:
            notes.append(f"{label} / {name}: la clase {category} tiene solo {count} filas.")
    try:
        metrics = evaluate_multiclass(truth, predicted[mask], probabilities[mask], classes)
    except ValueError as error:
        notes.append(f"{label} / {name}: no se pudieron calcular las métricas ({error}).")
        lines.append(f"    Métricas no calculables: {error}")
        return lines, None
    lines.append(f"    {'Exactitud':26}{pct(metrics['exactitud'])}")
    lines.append(f"    {'F1 macro':26}{pct(metrics['promedio_macro']['f1'])}")
    lines.append(f"    {'ROC/AUC OvR macro':26}{pct(metrics['promedio_macro']['roc_auc_ovr'])}")
    lines.append(f"    {'Brier multiclase':26}{metrics['brier_multiclase']:9.6f}")
    lines.append(f"    {'Clase':8}{'n':>7}{'Sensib.':>12}{'AUC OvR':>12}")
    for category in classes:
        values = metrics["por_clase"][category]
        lines.append(
            f"    {category:8}{values['soporte']:7d}{pct(values['sensibilidad']):>12}"
            f"{pct(values['roc_auc_ovr']):>12}"
        )
    lines.append("    Matriz de confusión (filas reales, columnas predichas):")
    lines.append(f"    {'Real / Pred.':<14}" + "".join(f"{c:>8}" for c in classes))
    for category, row in zip(classes, metrics["matriz_confusion"], strict=True):
        lines.append(f"    {category:<14}" + "".join(f"{count:8d}" for count in row))
    return lines, metrics


def compare_with_saved(label: str, metrics: dict, saved: dict, notes: list[str]) -> str:
    """Compara 'todas las filas' con el validation.json guardado (solo lectura)."""

    checks = {
        "exactitud": (metrics["exactitud"], saved["exactitud"]),
        "F1 macro": (metrics["promedio_macro"]["f1"], saved["promedio_macro"]["f1"]),
        "AUC macro": (metrics["promedio_macro"]["roc_auc_ovr"], saved["promedio_macro"]["roc_auc_ovr"]),
        "Brier": (metrics["brier_multiclase"], saved["brier_multiclase"]),
    }
    differences = {key: abs(a - b) for key, (a, b) in checks.items()}
    same_matrix = metrics["matriz_confusion"] == saved["matriz_confusion"]
    if max(differences.values()) <= TOLERANCE and same_matrix and metrics["clases"] == saved["clases"]:
        return f"    Coincide con el output v4 (diferencia máxima {max(differences.values()):.1e}; matriz idéntica)."
    detail = ", ".join(f"{k}: {v:.3e}" for k, v in differences.items())
    notes.append(
        f"{label}: 'todas las filas' NO coincide con el output v4 ({detail}; matriz idéntica: {same_matrix})."
    )
    return f"    NO coincide con el output v4: {detail}; matriz idéntica: {same_matrix}."


def main() -> None:
    start = time.perf_counter()
    notes: list[str] = []
    partition = load_training_partition(ROOT, V4, min_rows_per_class=FOLDS)
    predictors, target = partition.predictors, partition.target
    ptog_measured = predictors[PTOG].notna().to_numpy()
    cv = make_stratified_cv(random_state=SEED, n_splits=FOLDS)

    models, metadata_by_key = {}, {}
    for key, label in ALGORITHMS:
        metadata = json.loads(find_candidate_metadata(ROOT, key, V4).read_text(encoding="utf-8"))
        if metadata["semilla"] != SEED or metadata["pliegues_validacion"] != FOLDS:
            raise RuntimeError(f"{label}: semilla o pliegues distintos de la evaluación v4")
        if metadata["filas_entrenamiento"] != len(target):
            raise RuntimeError(f"{label}: filas de entrenamiento distintas de los metadatos")
        models[key] = load_verified_model(ROOT, metadata, key)
        metadata_by_key[key] = metadata

    out = [
        "DIAGNÓSTICO DE PTOG IMPUTADA — CONJUNTO v4",
        f"Entrenamiento (80 %): {len(target)} filas | Pliegues: {FOLDS} estratificados | Semilla: {SEED}",
        "Conjunto de prueba (20 %): no utilizado.",
        f"PTOG medida: {int(ptog_measured.sum())} filas | PTOG imputada: {int((~ptog_measured).sum())} filas "
        f"({pct((~ptog_measured).mean()).strip()})",
        "Hiperparámetros: los de cada candidato guardado (sin nueva búsqueda).",
    ]
    for key, label in ALGORITHMS:
        out.append(
            f"  {label:14} {metadata_by_key[key]['id_experimento']}: "
            f"{json.dumps(metadata_by_key[key]['mejores_parametros'], ensure_ascii=False)}"
        )

    # 1 y 3. Versión actual (con indicador): OOF, subgrupos y variabilidad.
    out.append("\n" + "=" * 79)
    out.append("1. DESEMPEÑO POR SUBGRUPO DE PTOG (predicciones fuera de pliegue, con indicador)")
    out.append("=" * 79)
    fold_results: dict[str, dict[str, list[dict]]] = {"con": {}, "sin": {}}
    for key, label in ALGORITHMS:
        probabilities, predicted, classes = oof_probabilities(clone(models[key]), predictors, target, cv)
        if classes != list(models[key].classes_):
            raise RuntimeError(f"{label}: el orden de clases difiere del modelo guardado")
        fold_results["con"][key] = fold_metrics(target, predicted, probabilities, classes, cv, predictors)
        out.append(f"\n{label.upper()} | {metadata_by_key[key]['id_experimento']}")
        for name, mask in (
            ("a) PTOG medida", ptog_measured),
            ("b) PTOG imputada", ~ptog_measured),
            ("c) Todas las filas", np.ones(len(target), dtype=bool)),
        ):
            lines, metrics = subgroup_block(label, name, mask, target, predicted, probabilities, classes, notes)
            out.extend(lines)
            if name.startswith("c)") and metrics is not None:
                saved_path = ROOT / metadata_by_key[key]["resultados"]["metricas_validacion"]
                saved = json.loads(saved_path.read_text(encoding="utf-8"))
                out.append(compare_with_saved(label, metrics, saved, notes))

    # 2. Ablación: misma configuración, sin la columna indicadora.
    for key, label in ALGORITHMS:
        ablated = clone(models[key]).set_params(**{INDICATOR_PARAMETER[key]: False})
        check = clone(preprocessor_of(ablated)).fit(predictors)
        if any("missingindicator" in name for name in check.get_feature_names_out()):
            raise RuntimeError(f"{label}: la ablación conserva el indicador")
        probabilities, predicted, classes = oof_probabilities(ablated, predictors, target, cv)
        fold_results["sin"][key] = fold_metrics(target, predicted, probabilities, classes, cv, predictors)

    out.append("\n" + "=" * 79)
    out.append("2. ABLACIÓN DEL INDICADOR DE PTOG FALTANTE (media ± DE entre los 5 pliegues)")
    out.append("=" * 79)
    out.append("Sin indicador: misma imputación por mediana, sin la columna 'PTOG faltante'.")
    out.append(f"\n{'Modelo':15}{'Métrica':18}{'Con indicador':>22}{'Sin indicador':>22}{'Dif. (sin − con)':>18}")
    out.append("-" * 95)
    metric_labels = (("f1", "F1 macro"), ("auc", "AUC macro OvR"), ("sens_ar", "Sensibilidad AR"))
    for key, label in ALGORITHMS:
        for metric, metric_label in metric_labels:
            with_values = [row[metric] for row in fold_results["con"][key]]
            without_values = [row[metric] for row in fold_results["sin"][key]]
            difference = np.mean(without_values) - np.mean(with_values)
            out.append(
                f"{label:15}{metric_label:18}{mean_sd(with_values):>22}{mean_sd(without_values):>22}"
                f"{pct(difference):>18}"
            )

    out.append("\n" + "=" * 79)
    out.append("3. VARIABILIDAD ENTRE PLIEGUES (versión actual, con indicador)")
    out.append("=" * 79)
    out.append(f"\n{'Modelo':15}{'F1 macro':>22}{'AUC macro OvR':>22}{'Sensibilidad AR':>22}")
    out.append("-" * 81)
    for key, label in ALGORITHMS:
        out.append(
            f"{label:15}"
            + "".join(
                f"{mean_sd([row[metric] for row in fold_results['con'][key]]):>22}"
                for metric, _ in metric_labels
            )
        )
    for metric, metric_label in metric_labels:
        out.append(f"\n{metric_label} por pliegue:")
        out.append(f"{'Pliegue':>8}{'KNN':>12}{'SVM':>12}{'RF':>12}{'SVM − RF':>12}")
        differences = []
        for fold in range(FOLDS):
            values = {key: fold_results["con"][key][fold][metric] for key, _ in ALGORITHMS}
            difference = values["svm"] - values["random_forest"]
            differences.append(difference)
            out.append(
                f"{fold + 1:>8}{pct(values['knn']):>12}{pct(values['svm']):>12}"
                f"{pct(values['random_forest']):>12}{pct(difference):>12}"
            )
        out.append(f"{'Media':>8}{'':>36}{pct(np.mean(differences)):>12}")
        out.append(f"{'DE':>8}{'':>36}{pct(np.std(differences, ddof=0)):>12}")

    # 4. Importancia por permutación del Random Forest en cada pliegue de validación.
    out.append("\n" + "=" * 79)
    out.append("4. IMPORTANCIA POR PERMUTACIÓN — RANDOM FOREST (pliegues de validación)")
    out.append("=" * 79)
    out.append(
        f"Caída de F1 macro al permutar cada columna transformada; {PERMUTATION_REPEATS} repeticiones "
        f"por pliegue, random_state={SEED}. Media ± DE entre los 5 pliegues."
    )
    importances, feature_names = [], None
    for train_index, validation_index in cv.split(predictors, target):
        fold_model = clone(models["random_forest"])
        fold_model.fit(predictors.iloc[train_index], target.iloc[train_index])
        preprocessing = fold_model.named_steps["preprocessing"]
        names = list(preprocessing.get_feature_names_out())
        if feature_names is not None and names != feature_names:
            raise RuntimeError("Las columnas transformadas cambian entre pliegues")
        feature_names = names
        result = permutation_importance(
            fold_model.named_steps["classifier"],
            preprocessing.transform(predictors.iloc[validation_index]),
            target.iloc[validation_index],
            scoring="f1_macro",
            n_repeats=PERMUTATION_REPEATS,
            random_state=SEED,
            n_jobs=1,
        )
        importances.append(result.importances_mean)
    matrix = np.vstack(importances)
    order = np.argsort(-matrix.mean(axis=0))
    out.append(f"\n{'Variable transformada':48}{'Media':>12}{'DE':>12}")
    out.append("-" * 72)
    for index in order:
        out.append(
            f"{feature_names[index]:48}{pct(matrix[:, index].mean()):>12}{pct(matrix[:, index].std(ddof=0)):>12}"
        )

    # Notas.
    notes.extend(
        [
            "La clase predicha se obtiene como argmax de predict_proba (orden de clases AR, BR, MR); "
            "en estos tres modelos equivale a predict().",
            "Las DE son poblacionales (ddof=0), el mismo criterio que std_test_score de scikit-learn.",
            "Las medias por pliegue (secciones 2 y 3) no coinciden con las métricas agregadas fuera de "
            "pliegue (sección 1c): promediar pliegues no equivale a calcular sobre las 7 900 filas juntas.",
            "Los pliegues de validación son los mismos que se usaron para elegir los hiperparámetros; "
            "estas cifras comparten el posible optimismo del output v4.",
            "El indicador de PTOG faltante se genera dentro del pipeline numérico y se estandariza junto "
            "con las variables numéricas; por eso su importancia se mide sobre la columna transformada "
            f"'{[n for n in feature_names if 'missingindicator' in n][0]}'.",
            "La importancia por permutación se calcula sobre las 10 columnas transformadas, para separar "
            "el indicador del valor imputado de PTOG; el one-hot de sexo aparece como dos columnas.",
            "Subgrupos: 'PTOG medida/imputada' se define por el valor faltante en el dato original del 80 %.",
            f"Se marcan clases con menos de {SMALL_CLASS} filas en un subgrupo; si no hay avisos de ese "
            "tipo arriba, ninguna clase quedó por debajo de ese umbral.",
            f"Tiempo de ejecución: {time.perf_counter() - start:.0f} s.",
        ]
    )
    out.append("\n" + "=" * 79)
    out.append("NOTAS")
    out.append("=" * 79)
    out.extend(f"- {note}" for note in notes)

    destination = ROOT / OUTPUT_PATH
    if destination.exists():
        raise FileExistsError(f"Ya existe {OUTPUT_PATH}; no se sobrescribe")
    destination.write_text("\n".join(out) + "\n", encoding="utf-8")
    print(f"Diagnóstico guardado: {OUTPUT_PATH.as_posix()}")


if __name__ == "__main__":
    main()
