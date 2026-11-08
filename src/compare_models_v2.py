"""Comparación de los tres candidatos v2 y evaluación única en la prueba.

Orden del procedimiento:
1. Con información de entrenamiento únicamente (F1 macro de la CV), se fija el
   candidato provisional que usará la API v2 para pruebas de integración. Esto
   NO es la selección definitiva del modelo.
2. Se evalúa una sola vez cada candidato en la partición de prueba. Si ya
   existen resultados de prueba, el script se detiene para no reevaluar.

Las métricas miden concordancia con la etiqueta operativa de la especialista,
no desempeño clínico.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.data_loader import apply_ptog_rule
from src.evaluation import (
    bootstrap_confidence_intervals,
    calibration_rows,
    evaluate_multiclass,
    expected_calibration_error,
    roc_curve_rows,
)
from src.preprocessing import select_predictors_v2
from src.training_v2 import PROJECT_ROOT, TARGET, V2_MODEL_DIR, V2_RESULTS_DIR, _sha256, load_partition, versions

CANDIDATES = ("knn", "svm", "random_forest")
CLASS_ORDER = ("AR", "MR", "BR")
API_CONFIG_PATH = Path("configs/v2/api_model.json")
TEST_MARKER = V2_RESULTS_DIR / "prueba_evaluada.json"


def _load_candidate(root: Path, name: str):
    metadata = json.loads((root / V2_MODEL_DIR / f"{name}_v2_metadata.json").read_text(encoding="utf-8"))
    path = root / metadata["modelo"]
    if _sha256(path) != metadata["sha256_modelo"]:
        raise ValueError(f"SHA-256 inesperado para {name}")
    return joblib.load(path), metadata


def write_api_config(root: Path) -> dict:
    """Fija el candidato provisional de la API con la CV, antes de ver la prueba."""

    cv = {name: _load_candidate(root, name)[1]["cv"]["f1_macro_media"] for name in CANDIDATES}
    chosen = max(cv, key=cv.get)
    metadata = _load_candidate(root, chosen)[1]
    config = {
        "estado": "candidato_provisional_para_pruebas_de_integracion",
        "advertencia": "No es la selección definitiva; esta queda pendiente de los criterios acordados con la especialista.",
        "criterio": "mayor F1 macro medio en validación cruzada de entrenamiento (sin usar la prueba)",
        "f1_macro_cv": cv,
        "candidato": chosen,
        "version_modelo": metadata["version_modelo"],
        "metadatos": str(V2_MODEL_DIR / f"{chosen}_v2_metadata.json"),
        "sha256_modelo": metadata["sha256_modelo"],
        "fecha": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    (root / API_CONFIG_PATH).parent.mkdir(parents=True, exist_ok=True)
    (root / API_CONFIG_PATH).write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8")
    return config


def _plot(root: Path, roc: dict[str, list[dict]], calibration: dict[str, list[dict]]) -> bool:
    """Genera figuras si Matplotlib está instalado; las tablas CSV no dependen de esto."""

    try:
        import matplotlib
    except ModuleNotFoundError:
        return False

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = {"knn": "KNN", "svm": "SVM", "random_forest": "Random Forest"}
    for kind, source in (("roc", roc), ("calibracion", calibration)):
        figure, axes = plt.subplots(1, 3, figsize=(15, 4.5))
        for axis, category in zip(axes, CLASS_ORDER):
            for name, rows in source.items():
                rows = [r for r in rows if r["categoria"] == category]
                if kind == "roc":
                    axis.plot([r["fpr"] for r in rows], [r["tpr"] for r in rows], label=names[name])
                else:
                    axis.plot([r["probabilidad_media_estimada"] for r in rows],
                              [r["frecuencia_observada"] for r in rows], marker="o", label=names[name])
            axis.plot([0, 1], [0, 1], "--", color="grey", linewidth=1)
            axis.set_title(f"{category} (uno contra el resto)")
            axis.set_xlabel("Tasa de falsos positivos" if kind == "roc" else "Probabilidad media estimada")
            axis.set_ylabel("Sensibilidad" if kind == "roc" else "Frecuencia observada")
            axis.legend(fontsize=8)
        figure.tight_layout()
        figure.savefig(root / V2_RESULTS_DIR / f"{kind}_prueba.png", dpi=150)
        plt.close(figure)
    return True


def evaluate_test(root: Path = PROJECT_ROOT, n_bootstrap: int = 1000) -> dict:
    """Evalúa una sola vez los tres candidatos sobre la partición de prueba v2."""

    if (root / TEST_MARKER).exists():
        raise RuntimeError("La prueba v2 ya fue evaluada; no se reevalúa. Ver results/v2/prueba_evaluada.json")
    config = write_api_config(root)
    test = load_partition(root, "prueba")
    X = select_predictors_v2(test)
    y_model = test[TARGET].to_numpy()
    y_full = test["etiqueta_con_ptog"].to_numpy()
    ptog = test["ptog_2h_mg_dl"].to_numpy(dtype=float)

    summary_rows, roc_all, calibration_all, report = [], {}, {}, {}
    for name in CANDIDATES:
        model, metadata = _load_candidate(root, name)
        classes = list(model.classes_)
        probabilities = pd.DataFrame(model.predict_proba(X), columns=classes)[list(CLASS_ORDER)]
        predicted = model.predict(X)
        metrics = evaluate_multiclass(y_model, predicted, probabilities, CLASS_ORDER)
        bootstrap = bootstrap_confidence_intervals(
            y_model, predicted, probabilities, CLASS_ORDER, n_resamples=n_bootstrap, random_state=42)
        calibration = calibration_rows(y_model, probabilities, CLASS_ORDER, n_bins=10)
        roc = roc_curve_rows(y_model, probabilities, CLASS_ORDER)
        final = np.array([apply_ptog_rule(c, None if np.isnan(p) else p)[0] for c, p in zip(predicted, ptog)])
        final_metrics = evaluate_multiclass(y_full, final, probabilities, CLASS_ORDER)

        out = root / V2_RESULTS_DIR / name
        out.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(metrics["matriz_confusion"], index=[f"real_{c}" for c in CLASS_ORDER],
                     columns=[f"estimado_{c}" for c in CLASS_ORDER]).to_csv(out / "confusion_prueba.csv", sep=";")
        pd.DataFrame(roc).to_csv(out / "roc_prueba.csv", sep=";", index=False)
        pd.DataFrame(calibration).to_csv(out / "calibracion_prueba.csv", sep=";", index=False)
        report[name] = {
            "version_modelo": metadata["version_modelo"],
            "sha256_modelo": metadata["sha256_modelo"],
            "mejores_parametros": metadata["mejores_parametros"],
            "manejo_desbalance": metadata["manejo_desbalance"],
            "cv_entrenamiento": metadata["cv"],
            "prueba_etiqueta_modelo": metrics,
            "intervalos_bootstrap_95": bootstrap,
            "error_calibracion_esperado": expected_calibration_error(calibration),
            "categoria_final_vs_etiqueta_con_ptog": {
                "concordancia": float(np.mean(final == y_full)),
                "metricas": {k: final_metrics[k] for k in ("exactitud", "por_clase", "promedio_macro", "matriz_confusion")},
                "nota": "Las probabilidades no incorporan PTOG; Brier/AUC de este bloque no son interpretables.",
            },
        }
        (out / "metricas_prueba.json").write_text(json.dumps(report[name], indent=2, ensure_ascii=False), encoding="utf-8")
        roc_all[name], calibration_all[name] = roc, calibration
        for category in CLASS_ORDER:
            values = metrics["por_clase"][category]
            ci = bootstrap["intervalos"]
            summary_rows.append({
                "modelo": name, "clase": category, "soporte": values["soporte"],
                **{metric: round(values[metric], 4) for metric in ("precision", "sensibilidad", "especificidad", "f1", "roc_auc_ovr")},
                **{f"{metric}_IC95": "[{:.3f}, {:.3f}]".format(*ci[f"{category}.{metric}"])
                   for metric in ("precision", "sensibilidad", "especificidad", "f1", "roc_auc_ovr")},
            })
    pd.DataFrame(summary_rows).to_csv(root / V2_RESULTS_DIR / "metricas_por_clase_prueba.csv", sep=";", index=False)
    pd.DataFrame([{
        "modelo": name,
        "f1_macro": round(r["prueba_etiqueta_modelo"]["promedio_macro"]["f1"], 4),
        "f1_macro_IC95": "[{:.3f}, {:.3f}]".format(*r["intervalos_bootstrap_95"]["intervalos"]["macro.f1"]),
        "auc_macro_ovr": round(r["prueba_etiqueta_modelo"]["promedio_macro"]["roc_auc_ovr"], 4),
        "exactitud": round(r["prueba_etiqueta_modelo"]["exactitud"], 4),
        "brier_multiclase": round(r["prueba_etiqueta_modelo"]["brier_multiclase"], 4),
        "brier_IC95": "[{:.4f}, {:.4f}]".format(*r["intervalos_bootstrap_95"]["intervalos"]["brier_multiclase"]),
        "f1_macro_cv": round(r["cv_entrenamiento"]["f1_macro_media"], 4),
        "concordancia_categoria_final": round(r["categoria_final_vs_etiqueta_con_ptog"]["concordancia"], 4),
    } for name, r in report.items()]).to_csv(root / V2_RESULTS_DIR / "resumen_prueba.csv", sep=";", index=False)

    # Brier de referencia: predecir siempre las frecuencias de clase del entrenamiento.
    train_freq = load_partition(root, "entrenamiento")[TARGET].value_counts(normalize=True)
    reference = np.tile([train_freq[c] for c in CLASS_ORDER], (len(y_model), 1))
    one_hot = (y_model[:, None] == np.array(CLASS_ORDER)[None, :]).astype(float)
    figures = _plot(root, roc_all, calibration_all)

    marker = {
        "evaluado_en_prueba": True,
        "fecha": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "n_prueba": int(len(y_model)),
        "conteo_prueba_etiqueta_modelo": pd.Series(y_model).value_counts().to_dict(),
        "conteo_prueba_etiqueta_con_ptog": pd.Series(y_full).value_counts().to_dict(),
        "brier_referencia_frecuencias": float(np.mean(np.sum((reference - one_hot) ** 2, axis=1))),
        "candidato_api_provisional_fijado_antes": config["candidato"],
        "figuras_generadas": figures,
        "versiones": versions(),
    }
    (root / TEST_MARKER).write_text(json.dumps(marker, indent=2, ensure_ascii=False), encoding="utf-8")
    return {"marcador": marker, "resultados": report}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bootstrap", type=int, default=1000)
    args = parser.parse_args()
    result = evaluate_test(n_bootstrap=args.bootstrap)
    print(json.dumps(result["marcador"], indent=2, ensure_ascii=False))
