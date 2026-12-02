"""Evaluación única del SVM v4 seleccionado, sin ajustar ningún componente.

Ejecución: ``conda run -n labdiabetes python -m src.evaluate_test_svm``.
Rechaza salidas previas; reserva una copia de metadatos antes de inferir para
impedir una repetición accidental incluso si falla la generación del reporte.
"""

from __future__ import annotations

import argparse
import copy
import json
import platform
from datetime import datetime, timedelta, timezone
from decimal import Decimal, InvalidOperation
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import f1_score

from src.candidates import file_sha256, load_verified_model, model_feature_names
from src.data_loader import PROJECT_ROOT
from src.dataset_config import V4
from src.evaluation import (
    evaluate_multiclass,
    roc_curve_rows,
    write_confusion_csv,
    write_roc_csv,
)
from src.preprocessing import select_predictors


RUN_ID = "svm_9ab00310_af8282e1"
CLASSES = ("AR", "MR", "BR")
BOOTSTRAP_REPETITIONS = 1000
SEED = 42
LOCAL_TIMEZONE = timezone(timedelta(hours=-6), name="America/Guatemala")
COMPARISON_METRICS = {
    "exactitud": "Exactitud",
    "f1_macro": "F1 macro",
    "roc_auc_ovr_macro": "AUC OvR macro",
    "brier_multiclase": "Brier multiclase",
    "sensibilidad_ar": "Sensibilidad AR",
}


def output_paths(project_root: Path) -> dict[str, Path]:
    """Ubica las salidas nuevas, incluida la copia de metadatos de evaluación."""

    directory = project_root / "results/metrics"
    return {
        name: directory / f"{RUN_ID}_test{suffix}"
        for name, suffix in {
            "txt": ".txt",
            "json": ".json",
            "confusion": "_confusion.csv",
            "roc": "_roc.csv",
            "metadata": "_metadata.json",
        }.items()
    }


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, content: dict, mode: str = "x") -> None:
    with path.open(mode, encoding="utf-8", newline="\n") as destination:
        json.dump(content, destination, ensure_ascii=False, indent=2, allow_nan=False)
        destination.write("\n")


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _identifiers(frame: pd.DataFrame) -> set[int]:
    """Normaliza seqn sin truncar decimales ni aceptar ausentes o duplicados."""

    identifiers = []
    for value in frame["seqn"]:
        try:
            number = Decimal(str(value).strip())
        except InvalidOperation as error:
            raise ValueError("seqn contiene valores no numéricos o faltantes") from error
        _require(
            number.is_finite() and number == number.to_integral_value(),
            "seqn debe contener identificadores enteros finitos",
        )
        identifiers.append(int(number))
    _require(len(set(identifiers)) == len(identifiers), "Hay seqn duplicados")
    return set(identifiers)


def verify_inputs(project_root: Path) -> dict:
    """Verifica artefactos y esquema antes de cualquier predicción o escritura."""

    metadata_path = project_root / f"models/candidates/{RUN_ID}_metadata.json"
    metadata = _read_json(metadata_path)
    split = _read_json(project_root / V4.metadata_path)
    _require(metadata["id_experimento"] == RUN_ID, "Experimento SVM inesperado")
    _require(
        metadata["modelo"] == f"models/candidates/{RUN_ID}.joblib",
        "Ruta del modelo distinta de la autorizada",
    )
    _require(metadata["conjunto_prueba_evaluado"] is False, "La prueba ya fue evaluada")
    for origin in (metadata, split):
        _require(origin["conjunto_datos"] == "v4", "El conjunto debe ser v4")
        _require(origin["variable_objetivo"] == V4.target_column, "Etiqueta inesperada")
        _require(
            tuple(origin["predictores"]) == V4.predictor_columns,
            "Los predictores o su orden difieren de v4",
        )
        _require(
            tuple(origin["variables_excluidas"]) == V4.excluded_predictors,
            "Las variables excluidas difieren de v4",
        )
        _require(origin["semilla"] == SEED, "La semilla de la partición no es 42")
    _require(split["proporcion_prueba"] == 0.2, "La partición no es 80/20")
    _require(
        file_sha256(project_root / V4.source_path)
        == split["sha256_origen"] == metadata["sha256_conjunto_elegible"],
        "El hash del origen no coincide con los metadatos",
    )
    hashes = {}
    for name, path, expected in (
        ("modelo", Path(metadata["modelo"]), metadata["sha256_modelo"]),
        ("prueba", V4.test_path, split["sha256_artefactos"][V4.test_path.as_posix()]),
        (
            "entrenamiento", V4.train_path,
            split["sha256_artefactos"][V4.train_path.as_posix()],
        ),
    ):
        actual = file_sha256(project_root / path)
        _require(actual == expected, f"El SHA-256 de {name} no coincide")
        hashes[f"sha256_{name}"] = actual
    _require(
        hashes["sha256_entrenamiento"] == metadata["sha256_entrenamiento"],
        "El entrenamiento no coincide con el utilizado por el SVM",
    )

    frames = {}
    for name, path, expected_rows in (
        ("entrenamiento", V4.train_path, 7900),
        ("prueba", V4.test_path, 1976),
    ):
        frame = pd.read_csv(
            project_root / path, sep=";", encoding="utf-8",
            dtype={"seqn": "string", V4.target_column: "string", "sexo": "string"},
        )
        _require(tuple(frame.columns) == V4.source_columns, f"Esquema de {name} inesperado")
        _require(len(frame) == split[name] == expected_rows, f"Filas de {name} inesperadas")
        counts = frame[V4.target_column].value_counts().to_dict()
        _require(
            not frame[V4.target_column].isna().any()
            and counts == split["conteos_clase"][name] and set(counts) == set(CLASSES),
            f"Etiquetas o conteos de {name} inesperados",
        )
        frames[name] = frame
    _require(split["total"] == len(frames["entrenamiento"]) + len(frames["prueba"]),
             "Total de filas inconsistente")
    _require(
        metadata["filas_entrenamiento"] == len(frames["entrenamiento"])
        and metadata["conteos_clase_entrenamiento"]
        == split["conteos_clase"]["entrenamiento"],
        "El tamaño o las clases del entrenamiento difieren del modelo",
    )
    _require(
        _identifiers(frames["entrenamiento"]).isdisjoint(_identifiers(frames["prueba"])),
        "Hay seqn compartidos entre entrenamiento y prueba",
    )
    predictors = select_predictors(frames["prueba"], V4)
    training_predictors = select_predictors(frames["entrenamiento"], V4)
    _require(
        tuple(predictors.columns) == tuple(training_predictors.columns) == V4.predictor_columns
        and not set(predictors.columns).intersection(
            (*V4.excluded_predictors, "seqn", V4.target_column)
        ),
        "Los predictores difieren del entrenamiento o incluyen columnas prohibidas",
    )
    _require(
        not predictors.drop(columns=list(V4.optional_predictors)).isna().any().any(),
        "Hay faltantes en predictores distintos de PTOG",
    )
    numeric = predictors.loc[:, list(V4.numeric_predictors)].to_numpy()
    _require(not np.isinf(numeric).any(), "Hay predictores numéricos infinitos")
    versions = _versions()
    _require(platform.python_version_tuple()[:2] == ("3", "11"), "Se requiere Python 3.11")
    _require(versions == metadata["versiones"], "Las versiones difieren del entrenamiento")
    validation_path = project_root / f"results/metrics/{RUN_ID}_validation.json"
    _require(
        metadata["resultados"]["metricas_validacion"]
        == validation_path.relative_to(project_root).as_posix(),
        "Ruta de validación inesperada",
    )
    validation = _read_json(validation_path)
    _require(validation["n_observaciones"] == 7900, "Tamaño de validación inesperado")
    _require(
        {category: validation["por_clase"][category]["soporte"] for category in CLASSES}
        == metadata["conteos_clase_entrenamiento"],
        "Soportes de validación inconsistentes",
    )
    model = load_verified_model(project_root, metadata, "svm")
    _require(model_feature_names(model) == tuple(predictors.columns),
             "El esquema de prueba difiere del registrado en el modelo")
    _require(set(model.classes_) == set(CLASSES) and len(model.classes_) == 3,
             "Clases del modelo inesperadas")
    _require(model.method == "sigmoid" and model.ensemble is False,
             "Configuración de calibración inesperada")
    _require(len(model.calibrated_classifiers_) == 1, "Número de estimadores inesperado")
    fitted_pipeline = model.calibrated_classifiers_[0].estimator
    classifier = fitted_pipeline.named_steps["classifier"]
    _require(
        (classifier.kernel, classifier.gamma, classifier.C, classifier.class_weight)
        == ("rbf", "scale", 1.0, "balanced"), "Hiperparámetros SVM inesperados",
    )
    imputer = fitted_pipeline.named_steps["preprocessing"].named_transformers_[
        "numeric"
    ].named_steps["imputer"]
    _require(
        imputer.strategy == "median" and imputer.add_indicator
        and list(imputer.indicator_.features_) == [V4.numeric_predictors.index("ptog_2h_mg_dl")],
        "La imputación o el indicador de PTOG no coinciden con el escenario v4",
    )
    return {
        "metadata": metadata, "validation": validation, "model": model,
        "predictors": predictors,
        "target": frames["prueba"][V4.target_column].astype(str).to_numpy(),
        "missing_ptog": frames["prueba"]["ptog_2h_mg_dl"].isna().to_numpy(),
        "integrity": {
            **hashes, "seqn_compartidos": 0, "predictores": list(predictors.columns),
            "clases_modelo": list(model.classes_),
            "sha256_metadatos_originales": file_sha256(metadata_path),
            "sha256_metadatos_particion": file_sha256(project_root / V4.metadata_path),
            "sha256_validacion": file_sha256(validation_path),
        },
    }


def _versions() -> dict[str, str]:
    return {
        "python": platform.python_version(), "pandas": pd.__version__,
        "scikit_learn": sklearn.__version__,
    }


def _selected_metrics(metrics: dict) -> dict[str, float]:
    return {
        "exactitud": metrics["exactitud"],
        "f1_macro": metrics["promedio_macro"]["f1"],
        "roc_auc_ovr_macro": metrics["promedio_macro"]["roc_auc_ovr"],
        "brier_multiclase": metrics["brier_multiclase"],
        "sensibilidad_ar": metrics["por_clase"]["AR"]["sensibilidad"],
    }


def bootstrap_intervals(
    truth: np.ndarray, predicted: np.ndarray, probabilities: np.ndarray,
    repetitions: int = BOOTSTRAP_REPETITIONS, seed: int = SEED,
) -> dict:
    """IC percentiles del 95 % sobre ternas fijas, estratificados por clase real."""

    _require(repetitions > 0, "Se requiere al menos una repetición bootstrap")
    point = _selected_metrics(evaluate_multiclass(truth, predicted, probabilities, CLASSES))
    rng = np.random.default_rng(seed)
    strata = [np.flatnonzero(truth == category) for category in CLASSES]
    samples = {name: [] for name in point}
    for _ in range(repetitions):
        indices = np.concatenate([
            rng.choice(rows, size=len(rows), replace=True) for rows in strata
        ])
        metrics = _selected_metrics(evaluate_multiclass(
            truth[indices], predicted[indices], probabilities[indices], CLASSES
        ))
        for name, value in metrics.items():
            samples[name].append(value)
    intervals = {}
    for name, values in samples.items():
        lower, upper = np.percentile(values, [2.5, 97.5], method="linear")
        intervals[name] = {
            "estimacion": point[name], "limite_inferior": float(lower),
            "limite_superior": float(upper),
        }
    return {
        "repeticiones": repetitions, "semilla": seed, "nivel_confianza": 0.95,
        "metodo": "Percentiles 2.5/97.5, interpolación lineal; estratificado por clase real",
        "generador": "numpy.random.default_rng (PCG64)",
        "version_numpy": np.__version__, "intervalos": intervals,
    }


def evaluate_subgroups(
    truth: np.ndarray, predicted: np.ndarray, probabilities: np.ndarray,
    missing_ptog: np.ndarray,
) -> dict:
    """Describe subgrupos a partir del faltante original, sin nueva inferencia."""

    result = {}
    for name, mask in (("medida", ~missing_ptog), ("imputada", missing_ptog)):
        subset = truth[mask]
        counts = {category: int(np.sum(subset == category)) for category in CLASSES}
        metrics = {"f1_macro": None, "roc_auc_ovr_macro": None, "sensibilidad_ar": None}
        if len(subset) and all(counts.values()):
            evaluated = evaluate_multiclass(subset, predicted[mask], probabilities[mask], CLASSES)
            metrics = {name: value for name, value in _selected_metrics(evaluated).items()
                       if name in metrics}
        elif len(subset):
            metrics["f1_macro"] = float(f1_score(
                subset, predicted[mask], labels=CLASSES, average="macro", zero_division=0
            ))
            if counts["AR"]:
                metrics["sensibilidad_ar"] = float(np.mean(predicted[mask][subset == "AR"] == "AR"))
        result[name] = {
            "n_observaciones": len(subset), "conteos_clase": counts, **metrics,
            "clases_ausentes": [category for category, count in counts.items() if count == 0],
        }
    return result


def _notes(report: dict) -> list[str]:
    notes = [
        "Orden de presentación AR, MR, BR; el modelo y la validación usan AR, BR, MR. "
        "Se reordenaron únicamente las columnas de probabilidades para calcular y presentar las métricas.",
        "Porcentajes con 3 decimales; AUC y Brier con 6. El resumen v4 mostraba AUC como "
        "porcentaje y las métricas por clase como proporciones; aquí se aplica el formato solicitado.",
        "Métricas calculadas con evaluate_multiclass. Brier: media de la suma de los "
        "tres errores cuadráticos por fila, sin dividir entre tres. Precisión/F1 indefinidos: zero_division=0.",
        "El AUC ponderado amplía la salida original: promedio de los AUC OvR por clase "
        "ponderado por el soporte real. Los demás promedios conservan la función común.",
        "IC del 95 %: bootstrap estratificado por clase real con reemplazo, tamaños "
        f"de clase fijos, {report['bootstrap']['repeticiones']} repeticiones, "
        f"semilla {report['bootstrap']['semilla']}, numpy.random.default_rng (PCG64), "
        "percentiles 2.5/97.5 con interpolación lineal. Se remuestrean conjuntamente "
        "etiquetas, predicciones y probabilidades ya calculadas; no se reajusta el modelo.",
        "Los IC describen el remuestreo de la prueba con el modelo fijo; no incluyen "
        "variabilidad del entrenamiento ni de la selección de hiperparámetros.",
        "PTOG medida/imputada se determina por el faltante original en el CSV de prueba. "
        "Las predicciones de ambos subgrupos son subconjuntos de la única evaluación.",
        "La comparación utiliza los valores sin redondear del JSON de validación interna; "
        "diferencia = prueba menos validación. p.p. significa puntos porcentuales.",
        "La documentación general conserva el escenario anterior; esta evaluación sigue "
        "v4 y las etiquetas existentes, sin redefinirlas.",
        "Una llamada explícita a predict y una a predict_proba del SVM guardado. "
        "Sin entrenamiento, recalibración ni cambios de umbrales, hiperparámetros o preprocesamiento.",
        "La copia de metadatos se guarda en results/metrics para no duplicar candidatos; "
        "conserva las versiones de entrenamiento y añade fecha y versiones de evaluación. "
        "Las salidas existentes bloquean una nueva ejecución.",
    ]
    for name, subgroup in report["subgrupos_ptog"].items():
        counts = subgroup["conteos_clase"]
        minimum = min(counts.values())
        notes.append(f"PTOG {name}: soporte mínimo por clase = {minimum}; "
                     + ", ".join(f"{category}={counts[category]}" for category in CLASSES)
                     + ". No se fijó un umbral adicional para denominar una clase pequeña.")
        if subgroup["clases_ausentes"]:
            notes.append(f"PTOG {name}: clases ausentes {subgroup['clases_ausentes']}; "
                         "AUC macro no disponible. N/D representa una métrica no calculable.")
    return notes


def _format(value: float | None, *, decimal: bool = False) -> str:
    if value is None:
        return "N/D"
    return f"{value:.6f}" if decimal else f"{100 * value:.3f}%"


def render_report(report: dict) -> str:
    """Genera el reporte completo en español, sin interpretación del desempeño."""

    integrity = report["verificaciones"]
    lines = [
        "EVALUACIÓN FINAL DE PRUEBA — SVM v4",
        f"Modelo: {RUN_ID}", f"Fecha: {report['fecha_evaluacion']} (America/Guatemala)",
        "Conjunto: v4 | Objetivo: clasificacion | Categorías: AR=alto, MR=medio, BR=bajo",
        f"Entrenamiento: 7900 | Prueba: {report['n_observaciones']} | Partición: 80/20, semilla 42",
        "Predictores (8): " + ", ".join(integrity["predictores"]),
        "Excluidas de la entrada: glucemia_ayuno_mg_dl, hba1c_porcentaje, seqn, clasificacion",
        "SVC: kernel=rbf, gamma=scale, C=1.0, class_weight=balanced",
        "Calibración guardada: sigmoid, 3 pliegues internos, ensemble=False",
        "Versiones: " + ", ".join(f"{key}={value}" for key, value in report["versiones"].items()),
        "", "VERIFICACIONES PREVIAS",
        "SHA-256 del modelo: " + integrity["sha256_modelo"] + " (coincide)",
        "SHA-256 de prueba: " + integrity["sha256_prueba"] + " (coincide)",
        "SHA-256 de entrenamiento: " + integrity["sha256_entrenamiento"] + " (coincide)",
        f"seqn compartidos: {integrity['seqn_compartidos']}",
        "Predictores y orden coinciden con entrenamiento, metadatos y modelo: sí",
        "", "MÉTRICAS GENERALES", f"{'Métrica':<30}{'Prueba':>14}", "-" * 44,
    ]
    general = {
        "Exactitud": report["exactitud"],
        "Precisión macro": report["promedio_macro"]["precision"],
        "Sensibilidad macro": report["promedio_macro"]["sensibilidad"],
        "Especificidad macro": report["promedio_macro"]["especificidad"],
        "F1 macro": report["promedio_macro"]["f1"],
        "AUC OvR macro": report["promedio_macro"]["roc_auc_ovr"],
        "Brier multiclase": report["brier_multiclase"],
    }
    for label, value in general.items():
        decimal = label in ("AUC OvR macro", "Brier multiclase")
        lines.append(f"{label:<30}{_format(value, decimal=decimal):>14}")
    lines += ["", "POR CLASE Y PROMEDIOS (AUC uno contra el resto)",
              f"{'Clase':<12}{'n':>7}{'Precisión':>12}{'Sensib.':>12}{'Especif.':>12}{'F1':>12}{'AUC OvR':>12}",
              "-" * 79]
    for category in (*CLASSES, "Macro", "Ponderado"):
        row = (report["por_clase"][category] if category in CLASSES else
               report["promedio_macro" if category == "Macro" else "promedio_ponderado"])
        lines.append(f"{category:<12}{row.get('soporte', ''):>7}" + "".join(
            f"{_format(row[name], decimal=name == 'roc_auc_ovr'):>12}"
            for name in ("precision", "sensibilidad", "especificidad", "f1", "roc_auc_ovr")
        ))
    lines += ["", "MATRIZ DE CONFUSIÓN (filas reales, columnas predichas)",
              f"{'Real / Pred.':<16}" + "".join(f"{category:>10}" for category in CLASSES)]
    for category, counts in zip(CLASSES, report["matriz_confusion"], strict=True):
        lines.append(f"{category:<16}" + "".join(f"{count:>10}" for count in counts))
    lines += ["", "PROPORCIONES DE ERRORES ENTRE AR Y BR"]
    for name, row in report["errores_extremos"].items():
        lines.append(f"{name}: {row['n']} / {row['denominador']} = {_format(row['proporcion'])}")
    lines += ["", "INTERVALOS DE CONFIANZA DEL 95 %",
              f"Bootstrap estratificado: {report['bootstrap']['repeticiones']} repeticiones, "
              f"semilla {report['bootstrap']['semilla']}; modelo fijo.",
              f"{'Métrica':<25}{'Estimación':>14}{'Límite inferior':>18}{'Límite superior':>18}", "-" * 75]
    for name, row in report["bootstrap"]["intervalos"].items():
        decimal = name in ("roc_auc_ovr_macro", "brier_multiclase")
        lines.append(f"{COMPARISON_METRICS[name]:<25}"
                     f"{_format(row['estimacion'], decimal=decimal):>14}"
                     f"{_format(row['limite_inferior'], decimal=decimal):>18}"
                     f"{_format(row['limite_superior'], decimal=decimal):>18}")
    lines += ["", "SUBGRUPOS SEGÚN PTOG ORIGINAL",
              f"{'PTOG':<12}{'n':>7}{'AR':>7}{'MR':>7}{'BR':>7}{'F1 macro':>13}{'AUC macro':>13}{'Sensib. AR':>14}",
              "-" * 80]
    for name, row in report["subgrupos_ptog"].items():
        lines.append(f"{name.capitalize():<12}{row['n_observaciones']:>7}"
                     + "".join(f"{row['conteos_clase'][category]:>7}" for category in CLASSES)
                     + f"{_format(row['f1_macro']):>13}"
                     + f"{_format(row['roc_auc_ovr_macro'], decimal=True):>13}"
                     + f"{_format(row['sensibilidad_ar']):>14}")
    lines += ["", "VALIDACIÓN INTERNA FRENTE A PRUEBA",
              "Validación: predicciones fuera de pliegue sobre el 80 % de entrenamiento.",
              f"{'Métrica':<25}{'Validación':>14}{'Prueba':>14}{'Diferencia':>17}", "-" * 70]
    for name, row in report["comparacion_validacion"].items():
        decimal = name in ("roc_auc_ovr_macro", "brier_multiclase")
        difference = (f"{row['diferencia']:+.6f}" if decimal else
                      f"{100 * row['diferencia']:+.3f} p.p.")
        lines.append(f"{COMPARISON_METRICS[name]:<25}"
                     f"{_format(row['validacion'], decimal=decimal):>14}"
                     f"{_format(row['prueba'], decimal=decimal):>14}{difference:>17}")
    lines += ["", "ARCHIVOS GENERADOS"]
    lines.extend(report["archivos"].values())
    lines += ["", "Notas"]
    lines.extend(f"{index}. {note}" for index, note in enumerate(report["notas"], start=1))
    return "\n".join(lines) + "\n"


def run_evaluation(project_root: Path = PROJECT_ROOT) -> dict:
    """Hace una única inferencia del candidato autorizado y guarda sus resultados."""

    project_root = project_root.resolve()
    paths = output_paths(project_root)
    existing = [path.name for path in paths.values() if path.exists()]
    _require(not existing, "Evaluación bloqueada: ya existen salidas: " + ", ".join(existing))
    inputs = verify_inputs(project_root)
    model = inputs["model"]
    class_indices = [list(model.classes_).index(category) for category in CLASSES]
    timestamp = datetime.now(LOCAL_TIMEZONE).isoformat(timespec="seconds")
    metadata = copy.deepcopy(inputs["metadata"])
    metadata.update({
        "fecha_inicio_evaluacion_prueba": timestamp,
        "estado_evaluacion_prueba": "iniciada_no_repetir",
        "versiones_evaluacion": _versions(),
        "verificaciones_prueba": inputs["integrity"],
    })
    paths["metadata"].parent.mkdir(parents=True, exist_ok=True)
    _write_json(paths["metadata"], metadata)
    print("Verificaciones previas correctas; comienza la única inferencia del SVM.", flush=True)
    try:
        predicted = model.predict(inputs["predictors"])
        probabilities = model.predict_proba(inputs["predictors"])[:, class_indices]
        metadata.update({
            "conjunto_prueba_evaluado": True,
            "fecha_evaluacion_prueba": timestamp,
            "estado_evaluacion_prueba": "inferencia_completada_no_repetir",
        })
        _write_json(paths["metadata"], metadata, mode="w")
        truth = inputs["target"]
        report = evaluate_multiclass(truth, predicted, probabilities, CLASSES)
        report["promedio_ponderado"]["roc_auc_ovr"] = float(np.average(
            [report["por_clase"][category]["roc_auc_ovr"] for category in CLASSES],
            weights=[report["por_clase"][category]["soporte"] for category in CLASSES],
        ))
        print("Inferencia terminada; calculando bootstrap sobre las predicciones fijas.", flush=True)
        report.update({
            "id_experimento": RUN_ID, "conjunto_prueba_evaluado": True,
            "fecha_evaluacion": timestamp, "versiones": _versions(),
            "verificaciones": inputs["integrity"],
            "bootstrap": bootstrap_intervals(
                truth, predicted, probabilities, repetitions=BOOTSTRAP_REPETITIONS, seed=SEED
            ),
            "subgrupos_ptog": evaluate_subgroups(
                truth, predicted, probabilities, inputs["missing_ptog"]
            ),
            "archivos": {name: path.relative_to(project_root).as_posix()
                         for name, path in paths.items()},
        })
        report["errores_extremos"] = {}
        for actual, estimated in (("AR", "BR"), ("BR", "AR")):
            count = int(np.sum((truth == actual) & (predicted == estimated)))
            denominator = int(np.sum(truth == actual))
            report["errores_extremos"][f"{actual} estimados como {estimated}"] = {
                "n": count, "denominador": denominator, "proporcion": count / denominator,
            }
        validation = _selected_metrics(inputs["validation"])
        report["comparacion_validacion"] = {
            name: {"validacion": validation[name], "prueba": value,
                   "diferencia": value - validation[name]}
            for name, value in _selected_metrics(report).items()
        }
        report["notas"] = _notes(report)
        curves = roc_curve_rows(truth, probabilities, CLASSES)
        # Se reservan las rutas antes de usar escritores comunes que abren con 'w'.
        for name in ("confusion", "roc"):
            with paths[name].open("x", encoding="utf-8"):
                pass
        write_confusion_csv(paths["confusion"], CLASSES, report["matriz_confusion"])
        write_roc_csv(paths["roc"], curves)
        _write_json(paths["json"], report)
        with paths["txt"].open("x", encoding="utf-8", newline="\n") as destination:
            destination.write(render_report(report))
        metadata.update({
            "conjunto_prueba_evaluado": True, "fecha_evaluacion_prueba": timestamp,
            "fecha_fin_evaluacion_prueba": datetime.now(LOCAL_TIMEZONE).isoformat(timespec="seconds"),
            "estado_evaluacion_prueba": "completada",
            "resultados_prueba": report["archivos"],
            "bootstrap_prueba": {key: value for key, value in report["bootstrap"].items()
                                if key != "intervalos"},
            "sha256_resultados_prueba": {name: file_sha256(path)
                                        for name, path in paths.items() if name != "metadata"},
        })
        _write_json(paths["metadata"], metadata, mode="w")
        return report
    except Exception as error:
        metadata["estado_evaluacion_prueba"] = "fallida_no_repetir"
        metadata["error_evaluacion_prueba"] = f"{type(error).__name__}: {error}"
        _write_json(paths["metadata"], metadata, mode="w")
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    args = parser.parse_args()
    try:
        report = run_evaluation(args.project_root)
    except (ValueError, OSError, KeyError) as error:
        parser.exit(1, f"Evaluación detenida: {error}\n")
    print(f"Evaluación completada: {report['archivos']['txt']}")


if __name__ == "__main__":
    main()
