"""Exploración de una rejilla ampliada de SVM v2, solo con validación cruzada.

No guarda ni reemplaza artefactos: el ``svm_v2.joblib`` ya evaluado en prueba
se conserva. Tampoco lee la partición de prueba. Su propósito es documentar si
el óptimo de C (y γ) queda en el borde de la rejilla y si la mejora es material.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from src.preprocessing import select_predictors_v2
from src.train_svm_v2 import build_pipeline
from src.training_v2 import PROJECT_ROOT, TARGET, V2_MODEL_DIR, V2_RESULTS_DIR, cv_search, load_partition, versions

WIDE_GRID = {
    "classifier__estimator__C": [0.1, 1, 10, 100, 1e3, 1e4, 1e5],
    "classifier__estimator__gamma": ["scale", 0.01, 0.1, 0.3, 1.0],
}
OUTPUT_DIR = V2_RESULTS_DIR / "svm_rejilla_ampliada"


def explore(project_root: Path = PROJECT_ROOT) -> dict:
    train = load_partition(project_root, "entrenamiento")
    search = cv_search(build_pipeline(), WIDE_GRID, select_predictors_v2(train), train[TARGET])
    grid = pd.DataFrame(search.cv_results_)
    table = pd.DataFrame({
        "C": grid["param_classifier__estimator__C"],
        "gamma": grid["param_classifier__estimator__gamma"].astype(str),
        "f1_macro_media": grid["mean_test_f1_macro"],
        "f1_macro_de": grid["std_test_f1_macro"],
        "exactitud_balanceada_media": grid["mean_test_balanced_accuracy"],
        "segundos_ajuste_medio": grid["mean_fit_time"],
    }).sort_values("f1_macro_media", ascending=False)
    out = project_root / OUTPUT_DIR
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "busqueda_cv.csv", sep=";", index=False)

    current = json.loads((project_root / V2_MODEL_DIR / "svm_v2_metadata.json").read_text(encoding="utf-8"))
    best = table.iloc[0]
    c_values, gammas = WIDE_GRID["classifier__estimator__C"], [str(g) for g in WIDE_GRID["classifier__estimator__gamma"]]
    difference = float(best["f1_macro_media"] - current["cv"]["f1_macro_media"])
    summary = {
        "solo_validacion_cruzada": True,
        "prueba_reevaluada": False,
        "artefacto_reemplazado": False,
        "rejilla": {k.split("__")[-1]: [str(v) for v in vals] for k, vals in WIDE_GRID.items()},
        "mejor": {"C": float(best["C"]), "gamma": best["gamma"],
                  "f1_macro_media": float(best["f1_macro_media"]), "f1_macro_de": float(best["f1_macro_de"])},
        "artefacto_evaluado": {"parametros": current["mejores_parametros"], "f1_macro_cv": current["cv"]["f1_macro_media"],
                               "f1_macro_de": current["cv"]["f1_macro_desviacion"]},
        "mejora_f1_macro_cv": difference,
        "C_en_borde": float(best["C"]) in (c_values[0], c_values[-1]),
        "gamma_en_borde": best["gamma"] in (gammas[1], gammas[-1]),
        "mejora_marginal": abs(difference) <= float(best["f1_macro_de"]),
        "criterio_marginal": "mejora absoluta menor o igual a una desviación estándar entre pliegues",
        "fecha": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "versiones": versions(),
    }
    (out / "resumen.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


if __name__ == "__main__":
    print(json.dumps(explore(), indent=2, ensure_ascii=False))
