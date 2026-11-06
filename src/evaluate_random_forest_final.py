"""Evalúa el pipeline seleccionado mediante inferencia, sin entrenamiento.

No invocar sobre el conjunto reservado hasta autorizar su evaluación final.
Los reportes se crean en un directorio nuevo y nunca sustituyen resultados.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import warnings
from datetime import datetime, timezone
from decimal import Decimal
from importlib.metadata import version
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import InconsistentVersionWarning
from sklearn.metrics import (
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
    roc_curve,
)
from sklearn.pipeline import Pipeline

from src.data_loader import PREDICTOR_COLUMNS, PROJECT_ROOT
from src.preprocessing import select_predictors
from src.split_data import MANIFEST_PATH, METADATA_PATH, TEST_PATH, TRAIN_PATH


SELECTION_PATH = Path("configs/random_forest_selection.json")


def _digest(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _verify_hash(path: Path, expected: str) -> None:
    if _digest(path.read_bytes()) != expected:
        raise ValueError(f"SHA-256 incorrecto: {path.name}")


def _verify_eligible(path: Path, original: str, approved_lf: str) -> str:
    """Acepta solo el original exacto o la copia LF auditada, sin escribir."""

    content = path.read_bytes()
    if _digest(content) == original:
        return "original_exacto"
    if (
        _digest(content) == approved_lf
        and b"\r" not in content
        and _digest(content.replace(b"\n", b"\r\n")) == original
    ):
        return "copia_lf_exacta_del_original_crlf"
    raise ValueError("El conjunto elegible no coincide con las versiones auditadas")


def _identifiers(frame: pd.DataFrame) -> list[int]:
    result = []
    for value in frame["seqn"]:
        number = Decimal(str(value))
        if not number.is_finite() or number != number.to_integral_value():
            raise ValueError("Identificador no entero")
        result.append(int(number))
    if len(set(result)) != len(result):
        raise ValueError("Identificadores duplicados")
    return result


def final_metrics(
    truth: np.ndarray, predicted: np.ndarray, probabilities: np.ndarray, classes: list[str]
) -> tuple[dict, list[dict], list[dict]]:
    """Calcula métricas OvR y confiabilidad descriptiva con diez intervalos.

    Las métricas indefinidas se representan con None y un motivo. El Brier
    suma los errores cuadrados de las tres clases por observación.
    """

    truth, predicted = np.asarray(truth), np.asarray(predicted)
    scores = np.asarray(probabilities, dtype=float)
    if len(classes) != 3 or set(classes) != {"AR", "BR", "MR"}:
        raise ValueError("Clases inesperadas")
    if truth.ndim != 1 or not truth.size or predicted.shape != truth.shape:
        raise ValueError("Etiquetas vacías o dimensiones incorrectas")
    if not np.isin(truth, classes).all() or not np.isin(predicted, classes).all():
        raise ValueError("Etiquetas desconocidas")
    if (
        scores.shape != (len(truth), 3)
        or not np.isfinite(scores).all()
        or ((scores < 0) | (scores > 1)).any()
        or not np.allclose(scores.sum(axis=1), 1, atol=1e-6, rtol=0)
    ):
        raise ValueError("Probabilidades inválidas")
    matrix = confusion_matrix(truth, predicted, labels=classes)
    precision, recall, f1, support = precision_recall_fscore_support(
        truth, predicted, labels=classes, zero_division=0
    )
    per_class, curves, reliability = {}, [], []
    brier = []
    for index, label in enumerate(classes):
        binary = truth == label
        positives, negatives = int(binary.sum()), int((~binary).sum())
        predicted_count = int(matrix[:, index].sum())
        fp = int(matrix[:, index].sum() - matrix[index, index])
        reasons = {}
        auc = None
        if positives and negatives:
            auc = float(roc_auc_score(binary, scores[:, index]))
            fpr, tpr, thresholds = roc_curve(binary, scores[:, index])
            curves.extend(
                {"categoria": label, "fpr": float(x), "tpr": float(y),
                 "umbral": float(t) if np.isfinite(t) else None}
                for x, y, t in zip(fpr, tpr, thresholds, strict=True)
            )
        else:
            reasons["roc_auc_ovr"] = "Se requieren positivos y negativos"
            reasons["confiabilidad"] = "Se requieren positivos y negativos"
        for name, denominator in [("precision", predicted_count), ("sensibilidad", positives),
                                  ("especificidad", negatives)]:
            if not denominator:
                reasons[name] = "Denominador cero"
        if not positives and not predicted_count:
            reasons["f1"] = "No hay casos reales ni predichos"
        class_brier = float(np.mean((scores[:, index] - binary) ** 2))
        brier.append(class_brier)
        per_class[label] = {
            "soporte": positives,
            "precision": float(precision[index]) if predicted_count else None,
            "sensibilidad": float(recall[index]) if positives else None,
            "especificidad": (negatives - fp) / negatives if negatives else None,
            "f1": float(f1[index]) if positives or predicted_count else None,
            "roc_auc_ovr": auc, "brier_ovr": class_brier,
            "confiabilidad_calculable": bool(positives and negatives),
            "motivos_no_calculable": reasons,
        }
        if positives and negatives:
            # [0,.1), ... [.9,1]; los intervalos vacíos se conservan como n=0.
            bins = np.minimum((scores[:, index] * 10).astype(int), 9)
            for bucket in range(10):
                mask = bins == bucket
                count = int(mask.sum())
                reliability.append({
                    "categoria": label, "intervalo": bucket,
                    "limite_inferior": bucket / 10, "limite_superior": (bucket + 1) / 10,
                    "n": count,
                    "probabilidad_media": float(scores[mask, index].mean()) if count else None,
                    "fraccion_positivos": float(binary[mask].mean()) if count else None,
                })
    auc_values = [per_class[c]["roc_auc_ovr"] for c in classes]
    metrics = {
        "clases": classes, "n_observaciones": len(truth),
        "matriz_confusion": matrix.tolist(),
        "exactitud": float(np.mean(truth == predicted)), "por_clase": per_class,
        # Para comparar con CV se mantienen las tres clases y zero_division=0.
        "f1_macro": float(np.mean(f1)),
        "f1_ponderado": float(np.average(f1, weights=support)),
        "roc_auc_ovr_macro": float(np.mean(auc_values)) if all(a is not None for a in auc_values) else None,
        "brier_multiclase": float(sum(brier)),
    }
    return metrics, curves, reliability


def evaluate_final(project_root: Path = PROJECT_ROOT) -> Path:
    """Verifica procedencia, carga el pipeline y guarda solo inferencia final."""

    selection = _read_json(project_root / SELECTION_PATH)
    output = project_root / selection["salida"]
    if output.exists():
        raise FileExistsError("La salida final ya existe; no se sobrescribe ni se repite")
    metadata = _read_json(project_root / selection["metadatos"])
    split = _read_json(project_root / METADATA_PATH)
    if selection["estado"] != "seleccionado_para_integracion":
        raise ValueError("El modelo no está seleccionado para integración")
    if metadata["id_experimento"] != selection["id_experimento"]:
        raise ValueError("Experimento incorrecto")
    if metadata["sha256_modelo"] != selection["sha256_modelo"]:
        raise ValueError("El SHA del artefacto difiere de la selección")
    model_path = project_root / metadata["modelo"]
    _verify_hash(model_path, selection["sha256_modelo"])
    runtime = {"python": platform.python_version(), "pandas": version("pandas"),
               "scikit_learn": version("scikit-learn")}
    if runtime != metadata["versiones"]:
        raise ValueError(f"Versiones incompatibles: {runtime}")
    if (
        split["sha256_origen"] != metadata["sha256_conjunto_elegible"]
        or split["sha256_artefactos"][TRAIN_PATH.as_posix()] != metadata["sha256_entrenamiento"]
    ):
        raise ValueError("La partición no corresponde al entrenamiento del modelo")
    eligible_status = _verify_eligible(
        project_root / split["origen"], split["sha256_origen"], selection["sha256_elegible_lf"]
    )
    for path in [TRAIN_PATH, TEST_PATH, MANIFEST_PATH]:
        _verify_hash(project_root / path, split["sha256_artefactos"][path.as_posix()])
    train = pd.read_csv(project_root / TRAIN_PATH, sep=";", usecols=["seqn"], dtype=str)
    test = pd.read_csv(project_root / TEST_PATH, sep=";", dtype={"seqn": str, "sexo": str})
    train_ids, test_ids = set(_identifiers(train)), set(_identifiers(test))
    if train_ids & test_ids or len(train) != split["entrenamiento"] or len(test) != split["prueba"]:
        raise ValueError("Particiones solapadas o tamaños incorrectos")
    manifest = pd.read_csv(project_root / MANIFEST_PATH, sep=";", dtype=str)
    _identifiers(manifest)
    for label, identifiers in [("entrenamiento", train_ids), ("prueba", test_ids)]:
        if set(_identifiers(manifest[manifest.conjunto == label])) != identifiers:
            raise ValueError("El manifiesto no corresponde a las particiones")
    if len(manifest) != len(train) + len(test):
        raise ValueError("El manifiesto contiene filas adicionales")
    with warnings.catch_warnings():
        warnings.simplefilter("error", InconsistentVersionWarning)
        model = joblib.load(model_path)
    if not isinstance(model, Pipeline) or not isinstance(model.named_steps.get("classifier"), RandomForestClassifier):
        raise ValueError("Se requiere el pipeline completo de Random Forest")
    if list(model.feature_names_in_) != list(PREDICTOR_COLUMNS):
        raise ValueError("Esquema de entrada inesperado")
    classes = list(model.classes_)
    if classes != selection["clases"]:
        raise ValueError("Orden de clases inesperado")
    for key, expected in metadata["mejores_parametros"].items():
        if model.get_params()[key] != expected:
            raise ValueError("Hiperparámetros diferentes a los seleccionados")
    predictors = select_predictors(test)
    # Únicas operaciones del pipeline sobre los datos: inferencia.
    predicted = model.predict(predictors)
    probabilities = model.predict_proba(predictors)
    metrics, roc, reliability = final_metrics(
        test["categoria_riesgo"].to_numpy(), predicted, probabilities, classes
    )
    _verify_hash(model_path, selection["sha256_modelo"])
    report = {
        "etapa": "prueba_final", "evaluado_en_prueba_final": True,
        "fecha_utc": datetime.now(timezone.utc).isoformat(),
        "id_experimento": selection["id_experimento"],
        "sha256_modelo": selection["sha256_modelo"],
        "sha256_prueba": split["sha256_artefactos"][TEST_PATH.as_posix()],
        "sha256_seleccion": _digest((project_root / SELECTION_PATH).read_bytes()),
        "sha256_script": _digest(Path(__file__).read_bytes()),
        "estado_integridad_elegible": eligible_status,
        "versiones": runtime | {p: version(p) for p in ["numpy", "scipy", "joblib"]},
        "metricas": metrics,
    }
    output.mkdir(parents=True, exist_ok=False)
    (output / "metrics.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    pd.DataFrame(metrics["matriz_confusion"], index=classes, columns=classes).to_csv(
        output / "confusion.csv", sep=";", index_label="clase_real"
    )
    pd.DataFrame(roc, columns=["categoria", "fpr", "tpr", "umbral"]).to_csv(output / "roc.csv", sep=";", index=False)
    pd.DataFrame(reliability, columns=["categoria", "intervalo", "limite_inferior", "limite_superior", "n", "probabilidad_media", "fraccion_positivos"]).to_csv(output / "reliability.csv", sep=";", index=False)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    args = parser.parse_args()
    print(f"Evaluación final guardada en: {evaluate_final(args.project_root)}")


if __name__ == "__main__":
    main()
