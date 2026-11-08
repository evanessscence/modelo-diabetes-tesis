"""Figuras de la evaluación v2 a partir de los CSV de ``results/v2/``.

Script independiente: no importa código del proyecto ni carga modelos, por lo que
puede ejecutarse en Google Colab o Jupyter, fuera del entorno de la API.
Requiere solo pandas, numpy y matplotlib.

Uso en terminal:
    python scripts/generar_figuras_v2.py --resultados results/v2
    python scripts/generar_figuras_v2.py --resultados results/v2/complementario --sufijo "(exploratorio, 7 variables)"

Uso en Colab/Jupyter (después de subir o montar la carpeta results/v2):
    from generar_figuras_v2 import generar_figuras
    generar_figuras("results/v2")

Genera en ``<resultados>/figuras/``:
    matrices_confusion.png, roc_<clase>.png, roc_todas.png, calibracion.png y,
    si existe scores_prueba.csv, calibracion_uniforme.png (ancho fijo + histograma)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

MODELOS = {"knn": "KNN", "svm": "SVM", "random_forest": "Random Forest"}
CLASES = ("AR", "MR", "BR")
NOMBRE_CLASE = {"AR": "riesgo alto", "MR": "riesgo medio", "BR": "riesgo bajo"}
ESTILOS = {"knn": "-", "svm": "--", "random_forest": ":"}


def _leer(base: Path, modelo: str, archivo: str, **kwargs) -> pd.DataFrame | None:
    ruta = base / modelo / archivo
    return pd.read_csv(ruta, sep=";", **kwargs) if ruta.is_file() else None


def _auc(base: Path, modelo: str, clase: str, roc: pd.DataFrame) -> float:
    """AUC registrado en metricas_prueba.json; si no existe, trapecios sobre la curva."""
    ruta = base / modelo / "metricas_prueba.json"
    if ruta.is_file():
        datos = json.loads(ruta.read_text(encoding="utf-8"))
        return float(datos["prueba_etiqueta_modelo"]["por_clase"][clase]["roc_auc_ovr"])
    integrar = getattr(np, "trapezoid", None) or np.trapz  # NumPy < 2 usa trapz
    return float(integrar(roc["tpr"], roc["fpr"]))


def matrices_confusion(base: Path, salida: Path, sufijo: str) -> None:
    modelos = [m for m in MODELOS if (base / m / "confusion_prueba.csv").is_file()]
    figura, ejes = plt.subplots(1, len(modelos), figsize=(5 * len(modelos), 4.4), squeeze=False)
    for eje, modelo in zip(ejes[0], modelos):
        matriz = _leer(base, modelo, "confusion_prueba.csv", index_col=0).to_numpy()
        filas = matriz.sum(axis=1, keepdims=True)
        porcentaje = np.divide(matriz, filas, out=np.zeros_like(matriz, dtype=float), where=filas > 0) * 100
        eje.imshow(porcentaje, cmap="Blues", vmin=0, vmax=100)
        for i in range(len(CLASES)):
            for j in range(len(CLASES)):
                color = "white" if porcentaje[i, j] > 60 else "black"
                eje.text(j, i, f"{matriz[i, j]:,}\n{porcentaje[i, j]:.1f} %", ha="center", va="center",
                         color=color, fontsize=9)
        eje.set_xticks(range(3), CLASES)
        eje.set_yticks(range(3), CLASES)
        eje.set_xlabel("Categoría estimada")
        eje.set_ylabel("Categoría de referencia")
        eje.set_title(MODELOS[modelo])
    figura.suptitle(f"Matrices de confusión en prueba {sufijo}".strip())
    figura.tight_layout()
    figura.savefig(salida / "matrices_confusion.png", dpi=200)
    plt.close(figura)


def curvas_roc(base: Path, salida: Path, sufijo: str) -> None:
    modelos = [m for m in MODELOS if (base / m / "roc_prueba.csv").is_file()]
    figura_todas, ejes = plt.subplots(1, 3, figsize=(15, 4.6))
    for eje_conjunto, clase in zip(ejes, CLASES):
        figura, eje = plt.subplots(figsize=(6.5, 5))
        for destino in (eje, eje_conjunto):
            for modelo in modelos:
                roc = _leer(base, modelo, "roc_prueba.csv")
                roc = roc[roc["categoria"] == clase]
                destino.plot(roc["fpr"], roc["tpr"], ESTILOS[modelo], linewidth=1.8,
                             label=f"{MODELOS[modelo]}  AUC = {_auc(base, modelo, clase, roc):.4f}")
            destino.plot([0, 1], [0, 1], color="grey", linestyle=(0, (3, 3)), linewidth=1, label="Referencia aleatoria")
            destino.set_xlabel("Tasa de falsos positivos (1 − especificidad)")
            destino.set_ylabel("Sensibilidad")
            destino.set_xlim(-0.01, 1.01)
            destino.set_ylim(-0.01, 1.01)
            destino.grid(alpha=0.3)
            destino.legend(loc="lower right", fontsize=8)
            destino.set_title(f"ROC {NOMBRE_CLASE[clase]} ({clase} contra el resto)")
        figura.suptitle(sufijo) if sufijo else None
        figura.tight_layout()
        figura.savefig(salida / f"roc_{clase}.png", dpi=200)
        plt.close(figura)
    figura_todas.suptitle(f"Curvas ROC uno contra el resto en prueba {sufijo}".strip())
    figura_todas.tight_layout()
    figura_todas.savefig(salida / "roc_todas.png", dpi=200)
    plt.close(figura_todas)


def calibracion(base: Path, salida: Path, sufijo: str) -> None:
    modelos = [m for m in MODELOS if (base / m / "calibracion_prueba.csv").is_file()]
    figura, ejes = plt.subplots(1, 3, figsize=(15, 4.8))
    for eje, clase in zip(ejes, CLASES):
        for modelo in modelos:
            tabla = _leer(base, modelo, "calibracion_prueba.csv")
            tabla = tabla[tabla["categoria"] == clase]
            eje.plot(tabla["probabilidad_media_estimada"], tabla["frecuencia_observada"], ESTILOS[modelo],
                     marker="o", markersize=4, label=MODELOS[modelo])
        eje.plot([0, 1], [0, 1], color="grey", linestyle=(0, (3, 3)), linewidth=1, label="Calibración perfecta")
        eje.set_xlabel("Probabilidad media estimada (por intervalo)")
        eje.set_ylabel("Frecuencia observada")
        eje.set_xlim(-0.02, 1.02)
        eje.set_ylim(-0.02, 1.02)
        eje.grid(alpha=0.3)
        eje.legend(fontsize=8, loc="upper left")
        nota = " — exploratoria" if clase == "BR" else ""
        eje.set_title(f"{NOMBRE_CLASE[clase].capitalize()} ({clase}){nota}")
    figura.suptitle(f"Calibración por clase en prueba, intervalos por cuantiles {sufijo}".strip())
    figura.tight_layout()
    figura.savefig(salida / "calibracion.png", dpi=200)
    plt.close(figura)


def calibracion_desde_scores(base: Path, salida: Path, sufijo: str, n_intervalos: int = 10) -> bool:
    """Calibración con intervalos de ancho fijo a partir de ``scores_prueba.csv``.

    Arriba: curva de calibración (solo intervalos con ≥ 5 observaciones).
    Abajo: histograma de scores (escala logarítmica) para ver cuántas
    observaciones respaldan cada punto. Devuelve False si no hay scores.
    """
    modelos = [m for m in MODELOS if (base / m / "scores_prueba.csv").is_file()]
    if not modelos:
        return False
    bordes = np.linspace(0, 1, n_intervalos + 1)
    figura, ejes = plt.subplots(2, 3, figsize=(15, 7.5), gridspec_kw={"height_ratios": [3, 1.2]}, sharex="col")
    for columna, clase in enumerate(CLASES):
        curva, histograma = ejes[0, columna], ejes[1, columna]
        for modelo in modelos:
            scores = _leer(base, modelo, "scores_prueba.csv")
            referencia = scores["etiqueta_modelo"] if "etiqueta_modelo" in scores else scores["referencia"]
            estimado = scores[clase].to_numpy()
            observado = (referencia.to_numpy() == clase).astype(float)
            intervalo = np.clip(np.digitize(estimado, bordes[1:-1]), 0, n_intervalos - 1)
            puntos = [(estimado[intervalo == i].mean(), observado[intervalo == i].mean())
                      for i in range(n_intervalos) if (intervalo == i).sum() >= 5]
            if puntos:
                x, y = zip(*puntos)
                curva.plot(x, y, ESTILOS[modelo], marker="o", markersize=4, label=MODELOS[modelo])
            histograma.hist(estimado, bins=bordes, histtype="step", linewidth=1.5, label=MODELOS[modelo])
        curva.plot([0, 1], [0, 1], color="grey", linestyle=(0, (3, 3)), linewidth=1, label="Calibración perfecta")
        curva.set_xlim(-0.02, 1.02)
        curva.set_ylim(-0.02, 1.02)
        curva.set_ylabel("Frecuencia observada")
        curva.grid(alpha=0.3)
        curva.legend(fontsize=8, loc="upper left")
        nota = " — exploratoria" if clase == "BR" else ""
        curva.set_title(f"{NOMBRE_CLASE[clase].capitalize()} ({clase}){nota}")
        histograma.set_yscale("log")
        histograma.set_xlabel("Score estimado")
        histograma.set_ylabel("Observaciones")
        histograma.grid(alpha=0.3)
    figura.suptitle(f"Calibración por clase en prueba, {n_intervalos} intervalos de ancho fijo {sufijo}".strip())
    figura.tight_layout()
    figura.savefig(salida / "calibracion_uniforme.png", dpi=200)
    plt.close(figura)
    return True


def generar_figuras(resultados: str | Path = "results/v2", sufijo: str = "") -> Path:
    base = Path(resultados)
    if not any((base / m).is_dir() for m in MODELOS):
        raise FileNotFoundError(f"No se encontraron carpetas de modelos en {base}")
    salida = base / "figuras"
    salida.mkdir(parents=True, exist_ok=True)
    matrices_confusion(base, salida, sufijo)
    curvas_roc(base, salida, sufijo)
    calibracion(base, salida, sufijo)
    calibracion_desde_scores(base, salida, sufijo)
    return salida


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--resultados", default="results/v2")
    parser.add_argument("--sufijo", default="")
    argumentos, _ = parser.parse_known_args()  # tolera argumentos extra de Jupyter
    print("Figuras en:", generar_figuras(argumentos.resultados, argumentos.sufijo))
