"""Muestra en consola la validación comparable de KNN, SVM y Random Forest.

Lee resultados fuera de pliegue ya guardados. No reentrena modelos ni consulta
el conjunto de prueba final reservado para después de la selección.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from contextlib import redirect_stdout
from dataclasses import dataclass
from io import StringIO
from pathlib import Path

from src.data_loader import CATEGORIES, ELIGIBLE_PATH, PROJECT_ROOT
from src.split_data import TRAIN_PATH


@dataclass(frozen=True)
class Experiment:
    """Metadatos, métricas y puntos ROC de un candidato validado."""

    name: str
    metadata: dict
    metrics: dict
    roc: dict[str, list[tuple[float, float]]]


def _file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _metadata_path(root: Path, prefix: str, requested: Path | None) -> Path:
    """Exige un candidato inequívoco cuando se omite su ruta."""

    if requested is not None:
        path = root / requested
        if not path.is_file():
            raise FileNotFoundError(f"No existen los metadatos: {path}")
        return path

    candidates = root / "models/candidates"
    available = []
    for path in sorted(candidates.glob(f"{prefix}*_metadata.json")):
        metadata = json.loads(path.read_text(encoding="utf-8"))
        if (root / metadata.get("modelo", "")).is_file():
            available.append(path)
    if len(available) != 1:
        raise ValueError(
            f"Se esperaba un candidato {prefix.rstrip('_')} con modelo disponible; "
            f"se encontraron {len(available)}. Indique su archivo de metadatos."
        )
    return available[0]


def _read_roc(path: Path, classes: list[str]) -> dict[str, list[tuple[float, float]]]:
    """Lee las curvas ROC OvR y verifica sus AUC por integración."""

    points = {category: [] for category in classes}
    with path.open("r", encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source, delimiter=";")
        if reader.fieldnames != ["categoria", "fpr", "tpr", "umbral"]:
            raise ValueError(f"Columnas ROC inesperadas en {path}")
        for row in reader:
            category = row["categoria"]
            if category not in points:
                raise ValueError(f"Categoría ROC inesperada en {path}: {category}")
            fpr, tpr = float(row["fpr"]), float(row["tpr"])
            if not 0 <= fpr <= 1 or not 0 <= tpr <= 1:
                raise ValueError(f"Punto ROC fuera de rango en {path}")
            points[category].append((fpr, tpr))
    if any(len(points[category]) < 2 for category in classes):
        raise ValueError(f"Faltan puntos de alguna curva ROC en {path}")
    return points


def _load_experiment(
    root: Path, name: str, algorithm: str, prefix: str, requested: Path | None
) -> Experiment:
    """Carga un resultado y comprueba su procedencia y estructura básica."""

    metadata_path = _metadata_path(root, prefix, requested)
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if metadata.get("algoritmo") != algorithm or metadata.get("estado") != "candidato":
        raise ValueError(f"Metadatos incompatibles con {name}: {metadata_path}")
    if metadata.get("conjunto_prueba_evaluado") is not False:
        raise ValueError(f"{name} indica que se consultó la prueba final")
    if metadata.get("metrica_seleccion") != "f1_macro":
        raise ValueError(f"{name} no usó F1 macro para elegir hiperparámetros")
    if not (root / metadata["modelo"]).is_file():
        raise FileNotFoundError(f"Falta el modelo candidato de {name}")

    paths = metadata["resultados"]
    metrics = json.loads((root / paths["metricas_validacion"]).read_text(encoding="utf-8"))
    classes = metrics.get("clases")
    if (
        not isinstance(classes, list)
        or len(classes) != len(CATEGORIES)
        or set(classes) != set(CATEGORIES)
        or metrics.get("n_observaciones") != metadata.get("filas_entrenamiento")
    ):
        raise ValueError(f"Clases o cantidad de observaciones incompatibles en {name}")
    matrix = metrics.get("matriz_confusion")
    if (
        not isinstance(matrix, list)
        or len(matrix) != len(classes)
        or any(not isinstance(row, list) or len(row) != len(classes) for row in matrix)
        or sum(sum(row) for row in matrix) != metrics["n_observaciones"]
    ):
        raise ValueError(f"Matriz de confusión inválida en {name}")
    for category, row in zip(classes, matrix, strict=True):
        expected_count = metadata["conteos_clase_entrenamiento"][category]
        if sum(row) != expected_count or metrics["por_clase"][category]["soporte"] != expected_count:
            raise ValueError(f"Soporte de {category} incompatible en {name}")

    roc = _read_roc(root / paths["curvas_roc"], classes)
    for category in classes:
        points = roc[category]
        auc = sum(
            (right[0] - left[0]) * (left[1] + right[1]) / 2
            for left, right in zip(points, points[1:])
        )
        reported = metrics["por_clase"][category]["roc_auc_ovr"]
        if abs(auc - reported) > 1e-6:
            raise ValueError(f"AUC y curva ROC no coinciden para {name}/{category}")
    return Experiment(name, metadata, metrics, roc)


def _validate_comparability(root: Path, experiments: list[Experiment]) -> None:
    """Impide comparar experimentos basados en particiones diferentes."""

    fields = (
        "sha256_conjunto_elegible",
        "sha256_entrenamiento",
        "semilla",
        "filas_entrenamiento",
        "conteos_clase_entrenamiento",
        "pliegues_validacion",
    )
    reference = experiments[0]
    for experiment in experiments[1:]:
        if any(reference.metadata.get(field) != experiment.metadata.get(field) for field in fields):
            raise ValueError("Los modelos no comparten datos y validación")
        if reference.metrics["clases"] != experiment.metrics["clases"]:
            raise ValueError("Las métricas utilizan distinto orden de clases")
    if _file_hash(root / ELIGIBLE_PATH) != reference.metadata["sha256_conjunto_elegible"]:
        raise ValueError("El conjunto elegible cambió desde el entrenamiento")
    if _file_hash(root / TRAIN_PATH) != reference.metadata["sha256_entrenamiento"]:
        raise ValueError("El conjunto de entrenamiento cambió desde la validación")


def _percent(value: float) -> str:
    return f"{100 * value:8.3f}%"


def _print_summary(experiments: list[Experiment]) -> None:
    print("\nRESUMEN DE VALIDACIÓN (80 % de entrenamiento; prueba final no utilizada)")
    print(f"{'Métrica':28}" + "".join(f"{item.name:>17}" for item in experiments))
    print("-" * (28 + 17 * len(experiments)))
    rows = (
        ("Exactitud", lambda m: m["exactitud"]),
        ("Precisión macro", lambda m: m["promedio_macro"]["precision"]),
        ("Sensibilidad macro", lambda m: m["promedio_macro"]["sensibilidad"]),
        ("Especificidad macro", lambda m: m["promedio_macro"]["especificidad"]),
        ("F1 macro", lambda m: m["promedio_macro"]["f1"]),
        ("ROC/AUC OvR macro", lambda m: m["promedio_macro"]["roc_auc_ovr"]),
    )
    for label, value in rows:
        print(f"{label:28}" + "".join(f"{_percent(value(item.metrics)):>17}" for item in experiments))
    print(
        f"{'Brier multiclase':28}"
        + "".join(f"{item.metrics['brier_multiclase']:17.6f}" for item in experiments)
    )


def _print_model(experiment: Experiment) -> None:
    metadata, metrics = experiment.metadata, experiment.metrics
    classes = metrics["clases"]
    print(f"\n{experiment.name.upper()} | {metadata['id_experimento']}")
    print(f"Filas: {metrics['n_observaciones']} | Pliegues: {metadata['pliegues_validacion']}")
    print(f"Hiperparámetros: {json.dumps(metadata['mejores_parametros'], ensure_ascii=False)}")
    print(f"F1 macro de búsqueda CV: {metadata['mejor_f1_macro_cv']:.6f}")
    print(f"Probabilidades: {metadata['probabilidades']}")
    print("\nPor clase (ROC/AUC uno contra el resto):")
    print(
        f"{'Clase':<12} {'n':>6} {'Precisión':>11} {'Sensib.':>11} "
        f"{'Especif.':>11} {'F1':>11} {'AUC OvR':>11}"
    )
    for category in classes:
        values = metrics["por_clase"][category]
        print(
            f"{category:<12} {values['soporte']:6d} "
            f"{values['precision']:11.6f} {values['sensibilidad']:11.6f} "
            f"{values['especificidad']:11.6f} {values['f1']:11.6f} "
            f"{values['roc_auc_ovr']:11.6f}"
        )
    for label, key in (("Macro", "promedio_macro"), ("Ponderado", "promedio_ponderado")):
        values = metrics[key]
        auc = f"{values['roc_auc_ovr']:11.6f}" if "roc_auc_ovr" in values else f"{'—':>11}"
        print(
            f"{label:<12} {'':6} {values['precision']:11.6f} "
            f"{values['sensibilidad']:11.6f} {values['especificidad']:11.6f} "
            f"{values['f1']:11.6f} {auc}"
        )
    print("\nMatriz de confusión (filas reales, columnas predichas):")
    print(f"{'Real / Pred.':<16}" + "".join(f"{category:>10}" for category in classes))
    for category, counts in zip(classes, metrics["matriz_confusion"], strict=True):
        print(f"{category:<16}" + "".join(f"{count:10d}" for count in counts))
    print(f"Brier multiclase: {metrics['brier_multiclase']:.6f}")
    print(f"Curvas ROC completas: {metadata['resultados']['curvas_roc']}")


def _roc_chart(category: str, experiments: list[Experiment]) -> None:
    """Dibuja en texto las curvas ROC de una categoría."""

    width, height = 25, 11
    canvas = [[" " for _ in range(width)] for _ in range(height)]
    for symbol, experiment in zip(("K", "S", "R"), experiments, strict=True):
        points = experiment.roc[category]
        for left, right in zip(points, points[1:]):
            steps = max(
                1,
                int(
                    4 * max(
                        abs(right[0] - left[0]) * (width - 1),
                        abs(right[1] - left[1]) * (height - 1),
                    )
                ),
            )
            for step in range(steps + 1):
                fraction = step / steps
                x = round((left[0] + fraction * (right[0] - left[0])) * (width - 1))
                y = round((left[1] + fraction * (right[1] - left[1])) * (height - 1))
                row = height - 1 - y
                old = canvas[row][x]
                canvas[row][x] = symbol if old in (" ", symbol) else "X"
    print(f"\nCurva ROC OvR: {category} (K=KNN, S=SVM, R=Random Forest, X=superposición)")
    for index, row in enumerate(canvas):
        label = "1.0" if index == 0 else "0.0" if index == height - 1 else "   "
        print(f"TPR {label} |{''.join(row)}")
    print("        +" + "-" * width)
    print("         0.0" + " " * (width - 6) + "1.0 FPR")


def compare_models(
    project_root: Path = PROJECT_ROOT,
    svm_metadata: Path | None = None,
    forest_metadata: Path | None = None,
    knn_metadata: Path | None = None,
) -> None:
    """Verifica y presenta las ocho métricas de los tres candidatos."""

    knn = _load_experiment(project_root, "KNN", "KNeighborsClassifier", "knn_", knn_metadata)
    svm = _load_experiment(project_root, "SVM", "SVC", "svm_", svm_metadata)
    forest = _load_experiment(
        project_root, "Random Forest", "RandomForestClassifier", "random_forest_", forest_metadata
    )
    experiments = [knn, svm, forest]
    _validate_comparability(project_root, experiments)
    print("Categorías: AR=alto, MR=medio, BR=bajo (clasificación operativa).")
    print("Los tres modelos usan la misma partición, semilla y cinco pliegues estratificados.")
    _print_summary(experiments)
    for experiment in experiments:
        _print_model(experiment)
    for category in knn.metrics["clases"]:
        _roc_chart(category, experiments)


def main() -> None:
    parser = argparse.ArgumentParser(description="Compara KNN, SVM y Random Forest en consola")
    parser.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--knn-metadata", type=Path)
    parser.add_argument("--svm-metadata", type=Path)
    parser.add_argument("--random-forest-metadata", type=Path)
    parser.add_argument("--guardar-salida", type=Path)
    args = parser.parse_args()
    if args.guardar_salida is None:
        compare_models(args.project_root, args.svm_metadata, args.random_forest_metadata, args.knn_metadata)
        return
    output = StringIO()
    with redirect_stdout(output):
        compare_models(args.project_root, args.svm_metadata, args.random_forest_metadata, args.knn_metadata)
    report = output.getvalue()
    destination = args.project_root / args.guardar_salida
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(report, encoding="utf-8")
    print(report, end="")


if __name__ == "__main__":
    main()
