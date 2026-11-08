"""Pruebas de punta a punta de la API v2 con uvicorn real y un cliente HTTP.

Ejecutar desde la raíz del proyecto, en el entorno del modelo:
    conda run -n tesis-diabetes python -m scripts.e2e_api_v2

Usa entradas artificiales y registros públicos de NHANES (partición de prueba
v2, solo para paridad y carga; no se calculan métricas de desempeño).
Escribe los resultados en ``results/v2/e2e/``.
"""

from __future__ import annotations

import json
import statistics
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import httpx
import joblib
import numpy as np
import pandas as pd

from scripts.servidor_api_v2 import PROJECT_ROOT, servidor
from src.data_loader import RISK_ORDER, V2_REQUIRED_COLUMNS, clinical_rule_v2
from src.training_v2 import load_partition

URL = "/api/v2/estimaciones"
SALIDA = PROJECT_ROOT / "results/v2/e2e"
BR = {"edad_anios": 40, "sexo": "F", "glucemia_ayuno_mg_dl": 90.0, "hba1c_porcentaje": 5.0,
      "insulina_ayuno_uU_ml": 8.0, "colesterol_total_mg_dl": 180.0, "hdl_mg_dl": 55.0,
      "ldl_mg_dl": 65.0, "trigliceridos_mg_dl": 100.0}
MR = BR | {"ldl_mg_dl": 120.0, "edad_anios": 52, "sexo": "M"}
AR = BR | {"glucemia_ayuno_mg_dl": 112.0, "hba1c_porcentaje": 6.1, "ldl_mg_dl": 132.0, "edad_anios": 58}

casos: list[dict] = []


def registrar(codigo: str, grupo: str, descripcion: str, esperado: str, obtenido: str, aprobado: bool, nota: str = "") -> None:
    casos.append({"codigo": codigo, "grupo": grupo, "descripcion": descripcion, "esperado": esperado,
                  "obtenido": obtenido, "resultado": "aprobado" if aprobado else "fallido", "nota": nota})


def regla(payload: dict) -> str:
    """Categoría según la regla de la especialista (9 variables + PTOG)."""
    return clinical_rule_v2(payload)[0]


def mayor(a: str, b: str) -> str:
    return max(a, b, key=RISK_ORDER.get)


def post(cliente: httpx.Client, cuerpo: dict | str) -> httpx.Response:
    if isinstance(cuerpo, str):
        return cliente.post(URL, content=cuerpo, headers={"Content-Type": "application/json"})
    return cliente.post(URL, json=cuerpo)


def casos_validos(c: httpx.Client) -> None:
    for codigo, nombre, payload in (("E2E-01", "AR", AR), ("E2E-02", "MR", MR), ("E2E-03", "BR", BR)):
        r = post(c, payload); b = r.json()
        ok = r.status_code == 200 and b["categoria_final"] == nombre == b["categoria_modelo"] and b["regla_aplicada"] is None
        registrar(codigo, "válido", f"Ejemplo representativo {nombre}", f"200, {nombre}",
                  f"{r.status_code}, {b.get('categoria_final')}", ok)
    r = post(c, BR); b = r.json()
    registrar("E2E-04", "válido", "PTOG ausente", "200, regla null, final = modelo",
              f"{r.status_code}, regla={b['regla_aplicada']}, final={b['categoria_final']}",
              r.status_code == 200 and b["regla_aplicada"] is None and b["categoria_final"] == b["categoria_modelo"])
    sin = b
    r = post(c, BR | {"ptog_2h_mg_dl": 120.0}); b = r.json()
    registrar("E2E-05", "válido", "PTOG < 140 (120)", "200, sin regla, mismo score que sin PTOG",
              f"{r.status_code}, regla={b['regla_aplicada']}, final={b['categoria_final']}",
              r.status_code == 200 and b["regla_aplicada"] is None and b["score_estimado"] == sin["score_estimado"])
    r = post(c, BR | {"ptog_2h_mg_dl": 165.0}); b = r.json()
    registrar("E2E-06", "válido", "PTOG ≥ 140 (165) con paciente que el modelo estima BR", "200, modelo BR, final AR, ptog_mayor_140",
              f"{r.status_code}, modelo={b['categoria_modelo']}, final={b['categoria_final']}, regla={b['regla_aplicada']}",
              r.status_code == 200 and b["categoria_modelo"] == "BR" and b["categoria_final"] == "AR"
              and b["regla_aplicada"] == "ptog_mayor_140")
    r = post(c, BR | {"trigliceridos_mg_dl": 600.0}); b = r.json()
    registrar("E2E-07", "válido", "Valor dentro del límite técnico y fuera del rango de entrenamiento (TG 600)",
              "200 con advertencia de extrapolación", f"{r.status_code}, advertencias={len(b.get('advertencias', []))}",
              r.status_code == 200 and any("trigliceridos" in a for a in b["advertencias"]))


def casos_error(c: httpx.Client) -> None:
    errores = [
        ("E2E-10", "JSON mal formado", '{"edad_anios": 40,', 400),
        ("E2E-11", "Obligatoria ausente (hba1c)", {k: v for k, v in BR.items() if k != "hba1c_porcentaje"}, 422),
        ("E2E-12", "Obligatoria null (ldl)", BR | {"ldl_mg_dl": None}, 422),
        ("E2E-13", "Tipo incorrecto (glucemia como texto)", BR | {"glucemia_ayuno_mg_dl": "90"}, 422),
        ("E2E-14", "Tipo incorrecto (edad decimal)", BR | {"edad_anios": 40.5}, 422),
        ("E2E-15", "Sexo inválido ('X')", BR | {"sexo": "X"}, 422),
        ("E2E-16", "Sexo en minúscula ('f')", BR | {"sexo": "f"}, 422),
        ("E2E-17", "Fuera del límite técnico (HbA1c 81)", BR | {"hba1c_porcentaje": 81.0}, 422),
        ("E2E-18", "Fuera del límite técnico (edad 15)", BR | {"edad_anios": 15}, 422),
        ("E2E-19", "Campo desconocido ('nombre')", BR | {"nombre": "PRUEBA"}, 422),
        ("E2E-20", "Campo desconocido ('glucosa_azar_mg_dl')", BR | {"glucosa_azar_mg_dl": 140.0}, 422),
        ("E2E-21", "NaN en un campo numérico", json.dumps(BR | {"hdl_mg_dl": float("nan")}), 422),
    ]
    for codigo, descripcion, cuerpo, esperado in errores:
        r = post(c, cuerpo)
        sin_eco = "PRUEBA" not in r.text and "81.0" not in r.text
        registrar(codigo, "error", descripcion, str(esperado), str(r.status_code), r.status_code == esperado and sin_eco,
                  "" if sin_eco else "la respuesta repite el valor recibido")


limites: list[dict] = []


def casos_limite(c: httpx.Client) -> None:
    """Valores en el límite de cada umbral, con piso de seguridad.

    Aprobado: categoria_final = máx(modelo, regla) y nunca por debajo de la
    regla; regla_aplicada informada solo cuando la regla eleva. Se registra
    aparte si categoria_final coincide exactamente con la regla.
    """
    pares = [
        ("glucemia_ayuno_mg_dl", [99.9, 100.0], [99.0, 100.0]),
        ("hba1c_porcentaje", [5.59, 5.6], [5.5, 5.6]),
        ("insulina_ayuno_uU_ml", [10.0, 10.01], [10.0, 10.01]),
        ("colesterol_total_mg_dl", [200.0, 200.1], [200.0, 201.0]),
        ("hdl_mg_dl", [50.0, 49.9], [50.0, 49.0]),
        ("ldl_mg_dl", [70.0, 70.1], [70.0, 71.0]),
        ("trigliceridos_mg_dl", [150.0, 150.1], [150.0, 151.0]),
        ("ptog_2h_mg_dl", [139.9, 140.0], [139.0, 140.0]),
    ]
    numero = 30
    for campo, exactos, resolucion in pares:
        for grupo, valores, nota in (("límite exacto", exactos, "valor con decimales entre dos valores medibles en NHANES"),
                                     ("límite (resolución del laboratorio)", resolucion, "valores con la resolución con que NHANES reporta")):
            for valor in valores:
                payload = BR | {campo: valor}
                r = post(c, payload); b = r.json()
                criterio = regla(payload)
                esperado = mayor(b["categoria_modelo"], criterio)
                eleva = RISK_ORDER[criterio] > RISK_ORDER[b["categoria_modelo"]]
                ok = (r.status_code == 200 and b["categoria_final"] == esperado
                      and RISK_ORDER[b["categoria_final"]] >= RISK_ORDER[criterio]
                      and (b["regla_aplicada"] is not None) == eleva
                      and b["categoria_criterio_clinico"] == criterio)
                relacion = ("coincide con la regla" if b["categoria_final"] == criterio else
                            "por encima de la regla (modelo más conservador)" if RISK_ORDER[b["categoria_final"]] > RISK_ORDER[criterio]
                            else "POR DEBAJO de la regla")
                numero += 1
                limites.append({"campo": campo, "valor": valor, "grupo": grupo, "modelo": b["categoria_modelo"],
                                "regla": criterio, "final": b["categoria_final"], "regla_aplicada": b["regla_aplicada"],
                                "relacion": relacion})
                registrar(f"E2E-{numero}", grupo, f"{campo} = {valor}", f"200, final = máx(modelo, regla {criterio}), nunca < regla",
                          f"{r.status_code}, final={b['categoria_final']} (modelo={b['categoria_modelo']}, regla_aplicada={b['regla_aplicada']}); {relacion}",
                          ok, nota)


def payload_desde_fila(fila: pd.Series, con_ptog: bool = True) -> dict:
    payload = {k: (int(fila[k]) if k == "edad_anios" else fila[k] if k == "sexo" else float(fila[k])) for k in V2_REQUIRED_COLUMNS}
    if con_ptog and not pd.isna(fila["ptog_2h_mg_dl"]):
        payload["ptog_2h_mg_dl"] = float(fila["ptog_2h_mg_dl"])
    return payload


def paridad(c: httpx.Client) -> dict:
    """API13: 50 registros de la prueba, artefacto directo frente a la API."""
    config = json.loads((PROJECT_ROOT / "configs/v2/api_model.json").read_text(encoding="utf-8"))
    metadatos = json.loads((PROJECT_ROOT / config["metadatos"]).read_text(encoding="utf-8"))
    modelo = joblib.load(PROJECT_ROOT / metadatos["modelo"])
    muestra = load_partition(PROJECT_ROOT, "prueba").sample(50, random_state=13)
    directo_scores = modelo.predict_proba(muestra[list(V2_REQUIRED_COLUMNS)])
    directo_cat = modelo.predict(muestra[list(V2_REQUIRED_COLUMNS)])
    diferencias, iguales = [], 0
    for (_, fila), scores, categoria in zip(muestra.iterrows(), directo_scores, directo_cat):
        payload = payload_desde_fila(fila)
        b = post(c, payload).json()
        diferencia = max(abs(b["score_estimado"][k] - s) for k, s in zip(modelo.classes_, scores))
        diferencias.append(diferencia)
        final_directo = mayor(categoria, regla(payload))
        iguales += b["categoria_modelo"] == categoria and b["categoria_final"] == final_directo
    maxima = max(diferencias)
    registrar("E2E-API13", "paridad", "50 registros de prueba: artefacto directo frente a la API",
              "misma categoría (50/50) y diferencia de score ≤ 1e-6", f"{iguales}/50 iguales; diferencia máxima {maxima:.2e}",
              iguales == 50 and maxima <= 1e-6)
    return {"registros": 50, "categorias_iguales": iguales, "diferencia_maxima_score": maxima}


def repeticion(c: httpx.Client) -> None:
    claves = ("score_estimado", "categoria_modelo", "categoria_final", "regla_aplicada", "version_modelo")
    a = post(c, MR | {"ptog_2h_mg_dl": 150.0}).json()
    b = post(c, MR | {"ptog_2h_mg_dl": 150.0}).json()
    registrar("E2E-API15a", "repetición", "Misma solicitud dos veces", "misma salida",
              "igual" if all(a[k] == b[k] for k in claves) else "distinta", all(a[k] == b[k] for k in claves))
    invertido = json.dumps(dict(reversed(list((MR | {"ptog_2h_mg_dl": 150.0}).items()))))
    d = post(c, invertido).json()
    registrar("E2E-API15b", "repetición", "JSON con claves en orden inverso", "misma salida",
              "igual" if all(a[k] == d[k] for k in claves) else "distinta", all(a[k] == d[k] for k in claves))


def rendimiento(url: str) -> dict:
    filas = load_partition(PROJECT_ROOT, "prueba").sample(100, random_state=21)
    payloads = [payload_desde_fila(f) for _, f in filas.iterrows()]

    def medir(cliente: httpx.Client, payload: dict) -> tuple[float, bool]:
        inicio = time.perf_counter()
        try:
            ok = cliente.post(URL, json=payload).status_code == 200
        except httpx.HTTPError:
            ok = False
        return time.perf_counter() - inicio, ok

    resultados = {}
    with httpx.Client(base_url=url, timeout=30) as c:
        for p in payloads[:10]:
            c.post(URL, json=p)  # calentamiento
    for clientes in (1, 5):
        clientes_http = [httpx.Client(base_url=url, timeout=30) for _ in range(clientes)]
        inicio = time.perf_counter()
        with ThreadPoolExecutor(max_workers=clientes) as pool:
            medidas = list(pool.map(lambda ip: medir(clientes_http[ip[0] % clientes], ip[1]), enumerate(payloads)))
        total = time.perf_counter() - inicio
        for cliente in clientes_http:
            cliente.close()
        tiempos = [t for t, _ in medidas]
        errores = sum(not ok for _, ok in medidas)
        resultados[f"{clientes}_clientes"] = {
            "solicitudes": len(medidas), "mediana_s": statistics.median(tiempos),
            "p95_s": float(np.percentile(tiempos, 95)), "maximo_s": max(tiempos),
            "tasa_errores": errores / len(medidas), "duracion_total_s": total,
            "solicitudes_por_s": len(medidas) / total,
        }
        r = resultados[f"{clientes}_clientes"]
        registrar(f"E2E-NF01-{clientes}", "rendimiento", f"100 solicitudes con {clientes} cliente(s) tras 10 de calentamiento",
                  "p95 ≤ 3 s y 0 % de errores", f"mediana {r['mediana_s']*1000:.1f} ms, p95 {r['p95_s']*1000:.1f} ms, errores {r['tasa_errores']:.0%}",
                  r["p95_s"] <= 3 and errores == 0)
    return resultados


def main() -> None:
    SALIDA.mkdir(parents=True, exist_ok=True)
    with servidor() as url:
        with httpx.Client(base_url=url, timeout=30) as c:
            salud = c.get("/api/v2/health").json()
            registrar("E2E-00", "salud", "GET /api/v2/health con modelo cargado", "200, listo, v2-random_forest",
                      json.dumps(salud), salud["listo"] and salud["version_modelo"] == "v2-random_forest")
            casos_validos(c)
            casos_error(c)
            casos_limite(c)
            datos_paridad = paridad(c)
            repeticion(c)
        datos_rendimiento = rendimiento(url)
    # Servidor detenido: el cliente debe recibir un error de conexión.
    try:
        httpx.post(f"{url}{URL}", json=BR, timeout=3)
        registrar("E2E-90", "disponibilidad", "API detenida", "error de conexión", "respondió", False)
    except httpx.ConnectError:
        registrar("E2E-90", "disponibilidad", "API detenida", "error de conexión", "httpx.ConnectError", True)
    # Modelo no cargado: raíz vacía, el servicio arranca pero responde 503.
    with tempfile.TemporaryDirectory() as vacia, servidor(puerto=8002, raiz_modelo=Path(vacia)) as url_vacia:
        salud = httpx.get(f"{url_vacia}/api/v2/health", timeout=5)
        estimacion = httpx.post(f"{url_vacia}{URL}", json=BR, timeout=5)
        registrar("E2E-91", "disponibilidad", "Modelo no cargado: GET /health", "503", str(salud.status_code), salud.status_code == 503)
        registrar("E2E-92", "disponibilidad", "Modelo no cargado: POST estimación", "503, sin categoría",
                  f"{estimacion.status_code}, categoria={'categoria_final' in estimacion.text}",
                  estimacion.status_code == 503 and "categoria_final" not in estimacion.text)

    tabla = pd.DataFrame(casos)
    tabla.to_csv(SALIDA / "casos_e2e.csv", sep=";", index=False)
    pd.DataFrame(limites).to_csv(SALIDA / "limites_piso_seguridad.csv", sep=";", index=False)
    resumen = {
        "fecha": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "servidor": "uvicorn api.v2.main:app, 1 worker, 127.0.0.1",
        "casos": len(tabla), "aprobados": int((tabla.resultado == "aprobado").sum()),
        "fallidos": int((tabla.resultado == "fallido").sum()),
        "fallidos_por_grupo": tabla[tabla.resultado == "fallido"].groupby("grupo").size().to_dict(),
        "paridad": datos_paridad, "rendimiento": datos_rendimiento,
        "limites_relacion_con_regla": pd.DataFrame(limites)["relacion"].value_counts().to_dict(),
        "limites_piso_activado": int(sum(l["regla_aplicada"] is not None for l in limites)),
    }
    (SALIDA / "resumen_e2e.json").write_text(json.dumps(resumen, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(resumen, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
