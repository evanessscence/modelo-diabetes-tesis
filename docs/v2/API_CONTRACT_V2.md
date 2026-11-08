# Contrato de la API v2

El contrato v1 (`docs/API_CONTRACT.md`, `POST /estimar`) se conserva sin cambios.

## Arranque

```bash
conda run --no-capture-output -n tesis-diabetes python -B -m uvicorn api.v2.main:app --host 127.0.0.1 --port 8001 --workers 1 --no-access-log
```

- **Modelo que carga:** el indicado en `configs/v2/api_model.json`: `v2-random_forest`, seleccionado por el equipo (ver `docs/v2/DECISIONES_V2.md`).
- **Raíz alternativa:** la variable de entorno `LABDIABETES_V2_ROOT` permite apuntar a otra raíz del proyecto; se usa en la prueba de modelo no disponible.
- **Verificaciones al cargar:** SHA-256, versiones de las bibliotecas, entradas del pipeline y clases.
- **Entrenamiento:** la API no entrena ni ejecuta scripts de entrenamiento.

## `POST /api/v2/estimaciones`

| Campo | Tipo | Obligatorio | Límite técnico* |
|---|---|---|---|
| id_solicitud | cadena `[A-Za-z0-9_.:-]`, 1–64 | no (se genera UUID) | — |
| edad_anios | entero | sí | 18–120 |
| sexo | "F" o "M" | sí | — |
| glucemia_ayuno_mg_dl | número | sí | 20–1000 |
| hba1c_porcentaje | número | sí | 2.5–20 |
| insulina_ayuno_uU_ml | número | sí | 0.1–500 |
| colesterol_total_mg_dl | número | sí | 50–1000 |
| hdl_mg_dl | número | sí | 5–250 |
| ldl_mg_dl | número | sí | 10–500 |
| trigliceridos_mg_dl | número | sí | 10–5000 |
| ptog_2h_mg_dl | número o null | **no** | 20–1000 |

\* **Límites técnicos de plausibilidad**, inclusivos. Son una decisión técnica del equipo, **no criterios clínicos**: solo rechazan datos imposibles o mal digitados. Contienen todos los valores observados en NHANES 2013–2023. Un valor dentro del límite técnico pero fuera del rango de entrenamiento se acepta con una advertencia de extrapolación.

**Validación de la entrada**
- **Error HTTP 400:** JSON mal formado (sintaxis inválida).
- **Errores HTTP 422:** obligatoria ausente o null, tipo incorrecto, sexo distinto de F o M, valor fuera del límite técnico, NaN o infinito, o campo desconocido (incluidos `seqn`, nombre y `ptog`).
- **PTOG:** es el único campo opcional aceptado. No entra al modelo.

**Piso de seguridad clínico** (ver `DECISIONES_V2.md`, sección 7):
- La API calcula `categoria_criterio_clinico` con la regla de la especialista (9 variables y PTOG si existe).
- `categoria_final` es la de mayor riesgo entre `categoria_modelo` y `categoria_criterio_clinico`. Nunca se baja la categoría del modelo.
- Si la regla eleva la categoría, `regla_aplicada` lista los criterios que la elevaron, separados por coma (por ejemplo `"ptog_mayor_140"` o `"colesterol_total_mayor_200"`), y `advertencias` explica la discrepancia.
- Si no la eleva, `regla_aplicada` = null. Si el modelo da más riesgo que la regla, también se agrega una advertencia.

### Respuesta 200

```json
{
  "id_solicitud": "lab-001",
  "estado": "completada",
  "score_estimado": {"AR": 0.0, "BR": 1.0, "MR": 0.0},
  "categoria_modelo": "BR",
  "categoria_final": "AR",
  "categoria_criterio_clinico": "AR",
  "regla_aplicada": "ptog_mayor_140",
  "version_modelo": "v2-random_forest",
  "fecha_estimacion": "2026-11-08T00:30:00Z",
  "advertencias": ["PTOG 2 h ≥ 140 mg/dL: criterio clínico que el modelo no recibe; eleva la categoría del modelo (BR) a AR."],
  "aviso": "Estimación de riesgo; no constituye un diagnóstico."
}
```

Notas sobre la respuesta:
- `score_estimado` es el score por clase del modelo. No es una probabilidad clínica validada y no incorpora PTOG.
- `advertencias` se llena cuando el modelo y el criterio clínico difieren, o cuando un valor válido queda fuera del rango observado en entrenamiento (extrapolación). En ambos casos se devuelve igual una estimación, no un error.
- `advertencias` y `aviso` son campos adicionales a los especificados, tomados del plan de pruebas (API08 y RF-11).

### Errores

| Código | Caso |
|---|---|
| 400 | JSON mal formado. |
| 422 | Entrada inválida. Incluye `detalles[].campo` y `detalles[].tipo`, sin devolver el valor recibido. |
| 503 | Modelo no disponible. |
| 500 | Fallo de inferencia. |

## `GET /api/v2/health`

Responde 200 (`listo`) o 503 (`no_disponible`), con `version_modelo`.

## Casos de prueba (Tabla 9) que cambian

| Caso | Cambio |
|---|---|
| API02 | JSON mal formado → 400. |
| API04 | Incluye los límites técnicos; fuera del límite → 422 y en el límite → 200. |
| API05 | **Ajustado:** PTOG es un campo opcional aceptado (ausente, null, < 140 o ≥ 140 → 200). Otro campo desconocido → 422. |
| API08 | Valor plausible fuera del rango de entrenamiento → 200 con advertencia. |
| Nuevos | PTOG ausente, PTOG < 140 (sin regla, mismo score), PTOG = 140 y PTOG ≥ 140 (AR por regla). |
| Piso | Cada tipo de discordancia: el modelo bajo la regla (eleva, con el criterio en `regla_aplicada`), el modelo sobre la regla (se conserva) y concordancia (sin advertencia). Ver `tests/test_safety_floor_v2.py`. |
