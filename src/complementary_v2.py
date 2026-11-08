"""Análisis complementario 4.8.3 (EXPLORATORIO): modelos sin glucemia ni HbA1c.

Se entrenan KNN, SVM y Random Forest con 7 variables (edad, sexo, insulina,
colesterol total, HDL, LDL y triglicéridos) para predecir ``etiqueta_modelo``.
Usa la misma partición v2, las mismas rejillas y CV solo en entrenamiento.

Como las dos variables que definen AR no están disponibles, el análisis mide
cuánto de la clasificación se puede aproximar sin la información glucémica.
Estos modelos NO son candidatos para la API: quedan en directorios separados
y sus metadatos los marcan como exploratorios.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src import train_knn_v2, train_random_forest_v2, train_svm_v2
from src.evaluation import (
    bootstrap_confidence_intervals,
    calibration_rows,
    evaluate_multiclass,
    expected_calibration_error,
    roc_curve_rows,
)
from src.preprocessing import V2_NUMERIC_PREDICTORS, select_predictors_v2
from src.training_v2 import PROJECT_ROOT, TARGET, _sha256, load_partition, train_candidate, versions

EXCLUDED = ("glucemia_ayuno_mg_dl", "hba1c_porcentaje")
NUMERIC_7 = tuple(c for c in V2_NUMERIC_PREDICTORS if c not in EXCLUDED)
FEATURES_7 = ("edad_anios", "sexo") + tuple(c for c in NUMERIC_7 if c != "edad_anios")
MODEL_DIR = Path("models/candidates/v2/complementario")
RESULTS_DIR = Path("results/v2/complementario")
MARKER = RESULTS_DIR / "prueba_evaluada.json"
CLASS_ORDER = ("AR", "MR", "BR")
MODULES = {"knn": train_knn_v2, "svm": train_svm_v2, "random_forest": train_random_forest_v2}
FLAGS = {"analisis": "complementario_4.8.3_sin_glucemia_ni_hba1c", "analisis_exploratorio": True, "apto_para_api": False}


def train_all(root: Path = PROJECT_ROOT) -> dict:
    """Entrena los tres modelos con 7 variables; solo usa la partición de entrenamiento."""

    return {
        name: train_candidate(name, module.build_pipeline(numeric_columns=NUMERIC_7), module.PARAM_GRID,
                              module.IMBALANCE_NOTE, root, features=FEATURES_7, model_dir=MODEL_DIR,
                              results_dir=RESULTS_DIR, version_prefix="v2-complementario", extra_metadata=FLAGS)
        for name, module in MODULES.items()
    }


def evaluate_once(root: Path = PROJECT_ROOT, n_bootstrap: int = 1000) -> dict:
    """Evalúa una sola vez en la partición de prueba v2; se bloquea si ya se hizo."""

    if (root / MARKER).exists():
        raise RuntimeError("La prueba del análisis complementario ya fue evaluada; no se reevalúa")
    test = load_partition(root, "prueba")
    X = select_predictors_v2(test)[list(FEATURES_7)]
    y = test[TARGET].to_numpy()
    rows, summary, report = [], [], {}
    for name in MODULES:
        metadata = json.loads((root / MODEL_DIR / f"{name}_v2_metadata.json").read_text(encoding="utf-8"))
        path = root / metadata["modelo"]
        if _sha256(path) != metadata["sha256_modelo"]:
            raise ValueError(f"SHA-256 inesperado para {name}")
        model = joblib.load(path)
        probabilities = pd.DataFrame(model.predict_proba(X), columns=list(model.classes_))[list(CLASS_ORDER)]
        predicted = model.predict(X)
        metrics = evaluate_multiclass(y, predicted, probabilities, CLASS_ORDER)
        ci = bootstrap_confidence_intervals(y, predicted, probabilities, CLASS_ORDER,
                                            n_resamples=n_bootstrap, random_state=42)
        calibration = calibration_rows(y, probabilities, CLASS_ORDER, n_bins=10)
        out = root / RESULTS_DIR / name
        out.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(metrics["matriz_confusion"], index=[f"real_{c}" for c in CLASS_ORDER],
                     columns=[f"estimado_{c}" for c in CLASS_ORDER]).to_csv(out / "confusion_prueba.csv", sep=";")
        pd.DataFrame(roc_curve_rows(y, probabilities, CLASS_ORDER)).to_csv(out / "roc_prueba.csv", sep=";", index=False)
        pd.DataFrame(calibration).to_csv(out / "calibracion_prueba.csv", sep=";", index=False)
        # Scores por observación (sin variables clínicas) para rehacer figuras sin reevaluar.
        probabilities.assign(seqn=test["seqn"].to_numpy(), referencia=y, estimada=predicted)[
            ["seqn", "referencia", "estimada", *CLASS_ORDER]].to_csv(out / "scores_prueba.csv", sep=";", index=False)
        report[name] = FLAGS | {
            "variables": list(FEATURES_7), "mejores_parametros": metadata["mejores_parametros"],
            "manejo_desbalance": metadata["manejo_desbalance"], "cv_entrenamiento": metadata["cv"],
            "prueba_etiqueta_modelo": metrics, "intervalos_bootstrap_95": ci,
            "error_calibracion_esperado": expected_calibration_error(calibration),
        }
        (out / "metricas_prueba.json").write_text(json.dumps(report[name], indent=2, ensure_ascii=False), encoding="utf-8")
        intervals = ci["intervalos"]
        for category in CLASS_ORDER:
            values = metrics["por_clase"][category]
            rows.append({"modelo": name, "clase": category, "soporte": values["soporte"]}
                        | {m: round(values[m], 4) for m in ("precision", "sensibilidad", "especificidad", "f1", "roc_auc_ovr")}
                        | {f"{m}_IC95": "[{:.3f}, {:.3f}]".format(*intervals[f"{category}.{m}"])
                           for m in ("precision", "sensibilidad", "especificidad", "f1", "roc_auc_ovr")})
        summary.append({
            "modelo": name,
            "f1_macro": round(metrics["promedio_macro"]["f1"], 4),
            "f1_macro_IC95": "[{:.3f}, {:.3f}]".format(*intervals["macro.f1"]),
            "auc_macro_ovr": round(metrics["promedio_macro"]["roc_auc_ovr"], 4),
            "auc_macro_IC95": "[{:.3f}, {:.3f}]".format(*intervals["macro.roc_auc_ovr"]),
            "exactitud": round(metrics["exactitud"], 4),
            "brier_multiclase": round(metrics["brier_multiclase"], 4),
            "brier_IC95": "[{:.4f}, {:.4f}]".format(*intervals["brier_multiclase"]),
            "f1_macro_cv": round(metadata["cv"]["f1_macro_media"], 4),
        })
    pd.DataFrame(rows).to_csv(root / RESULTS_DIR / "metricas_por_clase_prueba.csv", sep=";", index=False)
    pd.DataFrame(summary).to_csv(root / RESULTS_DIR / "resumen_prueba.csv", sep=";", index=False)

    # Referencias triviales sobre la misma prueba.
    freq = load_partition(root, "entrenamiento")[TARGET].value_counts(normalize=True)
    one_hot = (y[:, None] == np.array(CLASS_ORDER)[None, :]).astype(float)
    majority = evaluate_multiclass(y, np.full(y.shape, "AR"), np.tile([freq[c] for c in CLASS_ORDER], (len(y), 1)), CLASS_ORDER)
    marker = FLAGS | {
        "evaluado_en_prueba": True,
        "fecha": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "variables": list(FEATURES_7),
        "n_prueba": int(len(y)),
        "referencia_clase_mayoritaria_f1_macro": majority["promedio_macro"]["f1"],
        "referencia_frecuencias_brier": float(np.mean(np.sum((np.tile([freq[c] for c in CLASS_ORDER], (len(y), 1)) - one_hot) ** 2, axis=1))),
        "versiones": versions(),
    }
    (root / MARKER).write_text(json.dumps(marker, indent=2, ensure_ascii=False), encoding="utf-8")
    return {"marcador": marker, "resultados": report}


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("etapa", choices=["entrenar", "evaluar"])
    args = parser.parse_args()
    if args.etapa == "entrenar":
        for name, meta in train_all().items():
            print(name, meta["mejores_parametros"], meta["cv"])
    else:
        print(json.dumps(evaluate_once()["marcador"], indent=2, ensure_ascii=False))
