"""Validación externa de la API v2 con los 144 pacientes de Clínica Sonoimagen.

Ejecutar desde la raíz del proyecto:
    conda run -n tesis-diabetes python -m scripts.validacion_externa_v2 data/private/sonoimagen_144.csv

El CSV de entrada es privado (``data/private/``, ignorado por git). Este script:
1. Revisa qué variables tiene cada paciente y cuántos cumplen las 9 obligatorias.
2. Envía a la API v2 (uvicorn real, cliente HTTP) a los que las cumplen y
   compara ``categoria_final`` con la clasificación de la especialista.
3. Aplica la regla de etiquetado v2 a los mismos pacientes, para separar los
   errores del modelo de las diferencias de criterio.
4. Análisis de sensibilidad: repite la regla con HDL y LDL intercambiados,
   porque el archivo tiene HDL > LDL en la mayoría de las filas.

No se corrige ningún dato. Salidas agregadas en ``results/v2/validacion_externa/``.
Los valores individuales (discordancias) van a ``.../privado/``, ignorado por git.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path

import httpx
import numpy as np
import pandas as pd

from scripts.servidor_api_v2 import PROJECT_ROOT, servidor
from src.data_loader import V2_REQUIRED_COLUMNS, apply_ptog_rule, classify_v2_without_ptog

URL = "/api/v2/estimaciones"
SALIDA = PROJECT_ROOT / "results/v2/validacion_externa"
PRIVADO = SALIDA / "privado"
CLASES = ["AR", "MR", "BR"]
COLUMNAS = {
    "EDAD EN AÑOS": "edad_anios",
    "SEXO": "sexo",
    "GLICEMIA AYUNO mg/dl": "glucemia_ayuno_mg_dl",
    "HBA1C %": "hba1c_porcentaje",
    "PTOG 2 hrs.  mg/dl": "ptog_2h_mg_dl",
    "INSULINA DE AYUNO  µUI/mL": "insulina_ayuno_uU_ml",
    "COLESTEROL TOTAL mg/dl": "colesterol_total_mg_dl",
    "COLESTEROL LDL": "ldl_mg_dl",
    "COLESTEROL HDL": "hdl_mg_dl",
    "TRIGLICERIDOS mg/dl": "trigliceridos_mg_dl",
    "GLUCOSA AL AL AZAR mg/dl": "glucosa_azar_mg_dl",
    "CLASIFICACIÓN": "clasificacion_especialista",
}


def cargar(ruta: Path) -> tuple[pd.DataFrame, dict]:
    datos = pd.read_csv(ruta, sep=";").rename(columns=COLUMNAS)
    calidad = {}
    for columna in [c for c in COLUMNAS.values() if c not in ("sexo", "clasificacion_especialista")]:
        numerico = pd.to_numeric(datos[columna], errors="coerce")
        no_numericos = datos[columna].notna() & numerico.isna()
        calidad[columna] = {"presentes": int(numerico.notna().sum()), "no_numericos_tratados_como_ausentes": int(no_numericos.sum())}
        datos[columna] = numerico
    return datos, calidad


def regla(fila: pd.Series, intercambiar_hdl_ldl: bool = False) -> str:
    valores = {c: Decimal(str(fila[c])) for c in V2_REQUIRED_COLUMNS if c not in ("sexo", "edad_anios")}
    if intercambiar_hdl_ldl:
        valores["hdl_mg_dl"], valores["ldl_mg_dl"] = valores["ldl_mg_dl"], valores["hdl_mg_dl"]
    ptog = None if pd.isna(fila["ptog_2h_mg_dl"]) else Decimal(str(fila["ptog_2h_mg_dl"]))
    return apply_ptog_rule(classify_v2_without_ptog(valores), ptog)[0]


def matriz(referencia: pd.Series, estimada: pd.Series) -> dict:
    tabla = pd.crosstab(referencia, estimada).reindex(index=CLASES, columns=CLASES, fill_value=0)
    por_clase = {}
    for clase in CLASES:
        total = int(tabla.loc[clase].sum())
        por_clase[clase] = {"n": total, "aciertos": int(tabla.loc[clase, clase]),
                            "sensibilidad": None if total == 0 else float(tabla.loc[clase, clase] / total)}
    return {"filas_especialista_columnas_estimada": CLASES, "matriz": tabla.to_numpy().tolist(),
            "concordancia": float((referencia == estimada).mean()) if len(referencia) else None,
            "n": int(len(referencia)), "por_clase": por_clase}


def main(ruta: Path) -> dict:
    datos, calidad = cargar(ruta)
    obligatorias = [c for c in V2_REQUIRED_COLUMNS]
    completo = datos[obligatorias].notna().all(axis=1)
    faltantes = Counter(" + ".join(c for c in obligatorias if pd.isna(f[c])) for _, f in datos[~completo].iterrows())
    faltante_por_variable = {c: int(datos[c].isna().sum()) for c in obligatorias if datos[c].isna().any()}

    candidatos = datos[completo].copy()
    respuestas = []
    with servidor() as url, httpx.Client(base_url=url, timeout=30) as cliente:
        for _, fila in candidatos.iterrows():
            payload = {c: (int(fila[c]) if c == "edad_anios" else fila[c] if c == "sexo" else float(fila[c])) for c in obligatorias}
            if not pd.isna(fila["ptog_2h_mg_dl"]):
                payload["ptog_2h_mg_dl"] = float(fila["ptog_2h_mg_dl"])
            payload["id_solicitud"] = f"sonoimagen-{int(fila['ID'])}"
            r = cliente.post(URL, json=payload)
            cuerpo = r.json()
            respuestas.append({
                "ID": int(fila["ID"]), "estado_http": r.status_code,
                "categoria_modelo": cuerpo.get("categoria_modelo"), "categoria_final": cuerpo.get("categoria_final"),
                "regla_aplicada": cuerpo.get("regla_aplicada"),
                "campos_rechazados": ",".join(d["campo"] for d in cuerpo.get("detalles", [])),
                "advertencias": " | ".join(cuerpo.get("advertencias", [])),
            })
    resultado = candidatos.merge(pd.DataFrame(respuestas), on="ID")
    estimados = resultado[resultado["estado_http"] == 200].copy()
    rechazados = resultado[resultado["estado_http"] != 200]
    estimados["regla_v2"] = [regla(f) for _, f in estimados.iterrows()]
    estimados["regla_v2_hdl_ldl_intercambiados"] = [regla(f, True) for _, f in estimados.iterrows()]
    esp = estimados["clasificacion_especialista"]

    def origen(f: pd.Series) -> str:
        if f["categoria_final"] == f["clasificacion_especialista"]:
            return "concordante"
        if f["categoria_final"] == f["regla_v2"]:
            return "diferencia de criterio (la regla v2 tampoco coincide con la especialista)"
        if f["regla_v2"] == f["clasificacion_especialista"]:
            return "error del modelo (la regla v2 sí coincide con la especialista)"
        return "error del modelo y diferencia de criterio"

    estimados["origen_discordancia"] = estimados.apply(origen, axis=1)
    resumen = {
        "fecha": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "fuente": "Clínica Sonoimagen, 144 pacientes (archivo privado, no versionado)",
        "pacientes": int(len(datos)),
        "clasificacion_especialista_total": datos["clasificacion_especialista"].value_counts().to_dict(),
        "disponibilidad_por_variable": calidad,
        "cumplen_9_obligatorias": int(completo.sum()),
        "no_estimables_por_variables_faltantes": int((~completo).sum()),
        "pacientes_sin_cada_obligatoria": faltante_por_variable,
        "combinaciones_de_obligatorias_faltantes": dict(faltantes.most_common()),
        "enviados_a_la_api": int(len(resultado)),
        "rechazados_por_la_api": {
            "n": int(len(rechazados)),
            "motivo": rechazados[["estado_http", "campos_rechazados"]].astype(str).agg(": ".join, axis=1).value_counts().to_dict(),
        },
        "estimados": int(len(estimados)),
        "clasificacion_especialista_estimados": esp.value_counts().to_dict(),
        "api_categoria_final_vs_especialista": matriz(esp, estimados["categoria_final"]),
        "regla_v2_vs_especialista": matriz(esp, estimados["regla_v2"]),
        "api_categoria_final_vs_regla_v2": matriz(estimados["regla_v2"], estimados["categoria_final"]),
        "sensibilidad_hdl_ldl_intercambiados_regla_vs_especialista": matriz(esp, estimados["regla_v2_hdl_ldl_intercambiados"]),
        "regla_ptog_aplicada": int((estimados["regla_aplicada"] == "ptog_mayor_140").sum()),
        "con_advertencia_extrapolacion": int((estimados["advertencias"] != "").sum()),
        "filas_con_hdl_mayor_que_ldl": {"n": int((datos["hdl_mg_dl"] > datos["ldl_mg_dl"]).sum()),
                                         "evaluables": int((datos["hdl_mg_dl"].notna() & datos["ldl_mg_dl"].notna()).sum())},
        "origen_discordancias": estimados["origen_discordancia"].value_counts().to_dict(),
        "nota": ("Validación externa descriptiva con muestra pequeña y concentrada en AR; "
                 "no se corrigió ningún dato del archivo."),
    }
    SALIDA.mkdir(parents=True, exist_ok=True)
    PRIVADO.mkdir(parents=True, exist_ok=True)
    (SALIDA / "resumen_validacion_externa.json").write_text(json.dumps(resumen, indent=2, ensure_ascii=False), encoding="utf-8")
    columnas_privadas = ["ID", "clasificacion_especialista", "categoria_final", "categoria_modelo", "regla_aplicada",
                         "regla_v2", "regla_v2_hdl_ldl_intercambiados", "origen_discordancia", "advertencias",
                         *[c for c in obligatorias], "ptog_2h_mg_dl"]
    estimados[columnas_privadas].to_csv(PRIVADO / "estimados_con_valores.csv", sep=";", index=False)
    estimados.loc[estimados["origen_discordancia"] != "concordante", columnas_privadas].to_csv(
        PRIVADO / "discordancias.csv", sep=";", index=False)
    rechazados[["ID", "estado_http", "campos_rechazados", *obligatorias]].to_csv(PRIVADO / "rechazados.csv", sep=";", index=False)
    return resumen


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("csv", type=Path, help="CSV privado de Sonoimagen (separado por ';')")
    print(json.dumps(main(parser.parse_args().csv), indent=2, ensure_ascii=False))
