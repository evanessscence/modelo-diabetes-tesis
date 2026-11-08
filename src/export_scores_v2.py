"""Exporta los scores por observación de los modelos v2 principales ya congelados.

NO es una reevaluación: no se reentrena, no se cambian hiperparámetros ni la
selección provisional. Se recalcula la misma predicción determinista de los
artefactos ya evaluados (verificados por SHA-256) sobre la misma partición de
prueba, y se comprueba que todas las métricas reportadas en
``results/v2/<modelo>/metricas_prueba.json`` y ``calibracion_prueba.csv`` se
reproducen exactamente. Si algo no coincide, el script falla sin escribir.

Salidas por modelo: ``scores_prueba.csv`` (seqn, etiquetas de referencia,
categoría estimada y final, y scores; sin variables clínicas) y
``calibracion_uniforme_prueba.csv`` (10 intervalos de ancho fijo, útiles para
BR, cuyos intervalos por cuantiles colapsan).
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.compare_models_v2 import CANDIDATES, CLASS_ORDER, TEST_MARKER
from src.data_loader import apply_ptog_rule
from src.evaluation import bootstrap_confidence_intervals, calibration_rows, evaluate_multiclass
from src.preprocessing import select_predictors_v2
from src.training_v2 import PROJECT_ROOT, TARGET, V2_MODEL_DIR, V2_RESULTS_DIR, _sha256, load_partition, versions

EXPORT_MARKER = V2_RESULTS_DIR / "scores_exportados.json"


def uniform_calibration_rows(y_true: np.ndarray, scores: pd.DataFrame, n_bins: int = 10) -> list[dict]:
    """Calibración uno contra el resto con intervalos de ancho fijo en [0, 1]."""

    rows = []
    edges = np.linspace(0, 1, n_bins + 1)
    for category in CLASS_ORDER:
        predicted = scores[category].to_numpy()
        observed = (y_true == category).astype(float)
        bins = np.clip(np.digitize(predicted, edges[1:-1], right=False), 0, n_bins - 1)
        for bin_id in range(n_bins):
            mask = bins == bin_id
            if mask.any():
                rows.append({
                    "categoria": category, "intervalo": bin_id,
                    "limite_inferior": float(edges[bin_id]), "limite_superior": float(edges[bin_id + 1]),
                    "n": int(mask.sum()), "positivos": int(observed[mask].sum()),
                    "probabilidad_media_estimada": float(predicted[mask].mean()),
                    "frecuencia_observada": float(observed[mask].mean()),
                })
    return rows


def _same_table(stored: pd.DataFrame, recomputed: list[dict]) -> bool:
    fresh = pd.DataFrame(recomputed)[stored.columns]
    return stored.shape == fresh.shape and all(
        np.allclose(stored[c], fresh[c], rtol=0, atol=1e-12) if pd.api.types.is_numeric_dtype(stored[c])
        else (stored[c].astype(str) == fresh[c].astype(str)).all()
        for c in stored.columns
    )


def export_scores(root: Path = PROJECT_ROOT, n_bootstrap: int = 1000) -> dict:
    if not (root / TEST_MARKER).exists():
        raise RuntimeError("Los modelos v2 aún no se evaluaron en prueba; no hay nada que reproducir")
    test = load_partition(root, "prueba")
    X = select_predictors_v2(test)
    y = test[TARGET].to_numpy()
    ptog = test["ptog_2h_mg_dl"].to_numpy(dtype=float)
    pending, verification = {}, {}
    for name in CANDIDATES:
        metadata = json.loads((root / V2_MODEL_DIR / f"{name}_v2_metadata.json").read_text(encoding="utf-8"))
        reported = json.loads((root / V2_RESULTS_DIR / name / "metricas_prueba.json").read_text(encoding="utf-8"))
        path = root / metadata["modelo"]
        digest = _sha256(path)
        if not digest == metadata["sha256_modelo"] == reported["sha256_modelo"]:
            raise ValueError(f"{name}: el artefacto no es el que se evaluó en prueba")
        model = joblib.load(path)
        scores = pd.DataFrame(model.predict_proba(X), columns=list(model.classes_))[list(CLASS_ORDER)]
        predicted = model.predict(X)

        checks = {
            "sha256_artefacto": True,
            "metricas_prueba": evaluate_multiclass(y, predicted, scores, CLASS_ORDER) == reported["prueba_etiqueta_modelo"],
            "intervalos_bootstrap": bootstrap_confidence_intervals(
                y, predicted, scores, CLASS_ORDER, n_resamples=n_bootstrap, random_state=42) == reported["intervalos_bootstrap_95"],
            "tabla_calibracion_cuantiles": _same_table(
                pd.read_csv(root / V2_RESULTS_DIR / name / "calibracion_prueba.csv", sep=";"),
                calibration_rows(y, scores, CLASS_ORDER, n_bins=10)),
        }
        final = np.array([apply_ptog_rule(c, None if np.isnan(p) else p)[0] for c, p in zip(predicted, ptog)])
        checks["concordancia_categoria_final"] = (
            float(np.mean(final == test["etiqueta_con_ptog"].to_numpy()))
            == reported["categoria_final_vs_etiqueta_con_ptog"]["concordancia"])
        if not all(checks.values()):
            raise ValueError(f"{name}: la predicción no reproduce lo reportado: {checks}")
        verification[name] = checks
        pending[name] = (
            scores.assign(seqn=test["seqn"].to_numpy(), etiqueta_modelo=y,
                          etiqueta_con_ptog=test["etiqueta_con_ptog"].to_numpy(),
                          estimada=predicted, categoria_final=final)
            [["seqn", "etiqueta_modelo", "etiqueta_con_ptog", "estimada", "categoria_final", *CLASS_ORDER]],
            uniform_calibration_rows(y, scores),
        )

    # Solo se escribe cuando los tres modelos reproducen exactamente lo reportado.
    for name, (table, uniform) in pending.items():
        table.to_csv(root / V2_RESULTS_DIR / name / "scores_prueba.csv", sep=";", index=False)
        pd.DataFrame(uniform).to_csv(root / V2_RESULTS_DIR / name / "calibracion_uniforme_prueba.csv", sep=";", index=False)
    marker = {
        "tipo": "exportacion_de_scores_de_modelos_congelados",
        "es_reevaluacion": False,
        "explicacion": ("Misma predicción determinista de los artefactos ya evaluados (SHA-256 verificado), "
                        "sobre la misma partición de prueba. No se reentrenó ni se cambió la selección; "
                        "todas las métricas reportadas se reprodujeron exactamente."),
        "verificacion": verification,
        "n_prueba": int(len(y)),
        "fecha": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "versiones": versions(),
    }
    (root / EXPORT_MARKER).write_text(json.dumps(marker, indent=2, ensure_ascii=False), encoding="utf-8")
    return marker


if __name__ == "__main__":
    print(json.dumps(export_scores(), indent=2, ensure_ascii=False))
