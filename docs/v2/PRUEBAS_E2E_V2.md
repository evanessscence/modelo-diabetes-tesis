# Pruebas de punta a punta de la API v2

**Ejecución:**
- **Script:** `scripts/e2e_api_v2.py` (con el auxiliar `scripts/servidor_api_v2.py`).
- **Servidor:** uvicorn real, `api.v2.main:app`, 1 worker, en 127.0.0.1.
- **Cliente:** HTTP real (`httpx`), no `TestClient`.
- **Resultados:** `results/v2/e2e/casos_e2e.csv` (cada caso) y `results/v2/e2e/resumen_e2e.json`.
- **Fecha:** 2026-11-07.

```bash
conda run -n tesis-diabetes python -m scripts.e2e_api_v2
```

**Resultado global: 60 casos, 50 aprobados, 10 fallidos.** Los 10 fallidos son casos en el límite exacto de un umbral clínico (sección 3).

## 1. Casos funcionales, errores, paridad y disponibilidad: 28 de 28 aprobados

| Código | Caso | Esperado | Obtenido | Resultado |
|---|---|---|---|---|
| E2E-00 | GET /api/v2/health | 200, listo | 200, listo, v2-random_forest | aprobado |
| E2E-01/02/03 | Ejemplos representativos AR / MR / BR | AR / MR / BR | AR / MR / BR | aprobado |
| E2E-04 | PTOG ausente | regla null; final = modelo | regla null, BR | aprobado |
| E2E-05 | PTOG 120 (< 140) | sin regla; mismo score que sin PTOG | sin regla, mismo score | aprobado |
| E2E-06 | PTOG 165 con paciente que el modelo estima BR | modelo BR, final AR, `ptog_mayor_140` | modelo BR, final AR, `ptog_mayor_140` | aprobado |
| E2E-07 | TG 600 (dentro del límite técnico, fuera del entrenamiento) | 200 con advertencia | 200, 1 advertencia | aprobado |
| E2E-10 | JSON mal formado | 400 | 400 | aprobado |
| E2E-11/12 | Obligatoria ausente / null | 422 | 422 | aprobado |
| E2E-13/14 | Tipo incorrecto (texto, edad decimal) | 422 | 422 | aprobado |
| E2E-15/16 | Sexo inválido ("X", "f") | 422 | 422 | aprobado |
| E2E-17/18 | Fuera del límite técnico (HbA1c 81, edad 15) | 422, sin repetir el valor | 422 | aprobado |
| E2E-19/20 | Campo desconocido (`nombre`, `glucosa_azar_mg_dl`) | 422 | 422 | aprobado |
| E2E-21 | NaN | 422 | 422 | aprobado |
| E2E-API13 | Paridad: 50 registros de prueba, artefacto directo frente a la API | 50/50 categorías iguales; diferencia ≤ 1e-6 | 50/50; diferencia máxima 0.0 | aprobado |
| E2E-API15a/b | Solicitud repetida; claves reordenadas | misma salida | misma salida | aprobado |
| E2E-90 | API detenida | error de conexión | `httpx.ConnectError` | aprobado |
| E2E-91/92 | Modelo no cargado (raíz vacía) | 503 en health y en estimación, sin categoría | 503 / 503 | aprobado |

## 2. Rendimiento (NF01): aprobado

Condiciones: 10 solicitudes de calentamiento y luego 100 solicitudes con registros de prueba variados; 1 worker en el mismo equipo. Meta: p95 ≤ 3 s.

| Escenario | Mediana | p95 | Máximo | Errores | Solicitudes/s |
|---|---|---|---|---|---|
| 1 cliente | 11.4 ms | 12.5 ms | 13.7 ms | 0 % | 86 |
| 5 clientes concurrentes | 71.4 ms | 89.9 ms | 121.5 ms | 0 % | 69 |

Las cifras se midieron en el equipo de desarrollo, en loopback y sin Laravel. Describen esta capacidad observada; no acreditan disponibilidad continua ni escalabilidad.

## 3. Valores en el límite de los umbrales clínicos: 22 de 32 aprobados

- **Base:** un paciente BR artificial; se cambia una variable por vez.
- **Referencia:** la regla de la especialista (AR, MR o BR según la Tabla 1).
- **Grupos de casos:**
  - *límite exacto*: decimales justo a cada lado del umbral, como pediste (99.9 y 100, 5.59 y 5.6, …);
  - *resolución del laboratorio*: valores con la precisión con que NHANES reporta (glucemia entera, HbA1c con un decimal, …).

| Variable | Valores | Regla | Modelo (`categoria_final`) | Resultado |
|---|---|---|---|---|
| Glucemia | 99.9 | BR | **AR** | fallido |
| | 99 / 100 | BR / AR | BR / AR | aprobado |
| HbA1c | 5.59 | BR | **AR** | fallido |
| | 5.5 / 5.6 | BR / AR | BR / AR | aprobado |
| Insulina | 10 | BR | BR | aprobado |
| | 10.01 | MR | **BR** | fallido (en ambos grupos) |
| Colesterol total | 200 | BR | BR | aprobado |
| | 200.1 / 201 | MR | **BR** | fallido (en ambos grupos) |
| HDL | 50 / 49 | BR / MR | BR / MR | aprobado |
| | 49.9 | MR | **BR** | fallido |
| LDL | 70 / 71 | BR / MR | BR / MR | aprobado |
| | 70.1 | MR | **BR** | fallido |
| Triglicéridos | 150 | BR | **MR** | fallido (en ambos grupos) |
| | 150.1 / 151 | MR | MR | aprobado |
| PTOG (regla en la API) | 139.9 / 139 / 140 | BR / BR / AR | BR / BR / AR | aprobado |

### Interpretación (problema encontrado)

1. **El Random Forest no aprendió los umbrales exactos.** Corta donde los datos de entrenamiento dejan un hueco.
   - NHANES reporta glucemia en enteros y HbA1c con un decimal, así que el árbol separa 99 de 100 en algún punto intermedio (≈ 99.5), y lo mismo con 5.5 y 5.6.
   - Un valor con decimales que el laboratorio de la UAM sí podría reportar (99.9 o 5.59) queda del lado AR, aunque la regla lo pone en BR.
   - La desviación es **conservadora**: clasifica en riesgo más alto.
2. **Hay fallos incluso con la resolución del laboratorio:** insulina 10.01 → BR, colesterol total 201 → BR, triglicéridos 150 → MR.
   - Hay pocos pacientes BR en entrenamiento (204), de modo que cerca de esos umbrales el bosque se apoya en otras variables.
   - Dos de esos fallos **subestiman** el riesgo (MR estimado como BR).
3. **Esto no contradice la prueba perfecta** (F1 = 1.0 con 1,976 registros): estos puntos exactos casi no aparecen en NHANES. La prueba mide el desempeño sobre la distribución de los datos, no en cada borde.
4. **La regla de PTOG no tiene este problema,** porque es una comparación exacta en la API.

Opciones para el equipo (no se aplicó ninguna; la selección del modelo se mantiene según `DECISIONES_V2.md`):

| Opción | En qué consiste |
|---|---|
| (a) | Documentarlo como limitación. |
| (b) | Mostrar en el reporte una advertencia cuando algún valor esté a ± 1 unidad de un umbral. |
| (c) | Como la etiqueta es una regla determinista, calcular la categoría aplicando la regla de la especialista en la API y conservar el modelo como dato secundario. |
