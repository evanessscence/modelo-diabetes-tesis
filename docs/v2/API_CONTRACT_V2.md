# Contrato de la API v2

El contrato v1 (`docs/API_CONTRACT.md`, `POST /estimar`) se conserva sin cambios.

## Arranque

```bash
conda run --no-capture-output -n tesis-diabetes python -B -m uvicorn api.v2.main:app --host 127.0.0.1 --port 8001 --workers 1 --no-access-log
```

- **Modelo que carga:** el indicado en `configs/v2/api_model.json`. Por ahora es `v2-random_forest`, como candidato provisional y no como selección definitiva.
- **Verificaciones al cargar:** SHA-256, versiones de las bibliotecas, entradas del pipeline y clases.
- **Entrenamiento:** la API no entrena ni ejecuta scripts de entrenamiento.

## `POST /api/v2/estimaciones`

| Campo | Tipo | Obligatorio | Rango provisional* |
|---|---|---|---|
| id_solicitud | cadena `[A-Za-z0-9_.:-]`, 1–64 | no (se genera UUID) | — |
| edad_anios | entero | sí | 18–120 |
| sexo | "F" o "M" | sí | — |
| glucemia_ayuno_mg_dl | número | sí | 20–1000 |
| hba1c_porcentaje | número | sí | 2.5–20 |
| insulina_ayuno_uU_ml | número | sí | 0.1–500 |
| colesterol_total_mg_dl | número | sí | 50–700 |
| hdl_mg_dl | número | sí | 5–250 |
| ldl_mg_dl | número | sí | 5–500 |
| trigliceridos_mg_dl | número | sí | 10–5000 |
| ptog_2h_mg_dl | número o null | **no** | 20–1000 |

\* Rangos **provisionales, pendientes de revisión por la especialista**. Solo detectan errores de digitación o de unidades; no son umbrales clínicos.

**Validación de la entrada**
- **Errores con HTTP 422:** obligatoria ausente o null, tipo incorrecto, valor fuera de rango, NaN o infinito, JSON mal formado, o campo desconocido (incluidos `seqn`, nombre y `ptog`).
- **PTOG:** es el único campo opcional aceptado. No entra al modelo.

**Regla clínica:** si llega `ptog_2h_mg_dl` ≥ 140, `categoria_final` = AR y `regla_aplicada` = `"ptog_mayor_140"`. Esto ocurre aunque el modelo ya haya estimado AR. La regla nunca baja una categoría.

### Respuesta 200

```json
{
  "id_solicitud": "lab-001",
  "estado": "completada",
  "score_estimado": {"AR": 0.0, "BR": 1.0, "MR": 0.0},
  "categoria_modelo": "BR",
  "categoria_final": "AR",
  "regla_aplicada": "ptog_mayor_140",
  "version_modelo": "v2-random_forest",
  "fecha_estimacion": "2026-11-08T00:30:00Z",
  "advertencias": [],
  "aviso": "Estimación de riesgo; no constituye un diagnóstico."
}
```

Notas sobre la respuesta:
- `score_estimado` es el score por clase del modelo. No es una probabilidad clínica validada y no incorpora PTOG.
- `advertencias` se llena cuando un valor válido queda fuera del rango observado en entrenamiento (extrapolación). Se devuelve igual una estimación, no un error.
- `advertencias` y `aviso` son campos adicionales a los especificados, tomados del plan de pruebas (API08 y RF-11).

### Errores

| Código | Caso |
|---|---|
| 422 | Entrada inválida. Incluye `detalles[].campo` y `detalles[].tipo`, sin devolver el valor recibido. |
| 503 | Modelo no disponible. |
| 500 | Fallo de inferencia. |

## `GET /api/v2/health`

Responde 200 (`listo`) o 503 (`no_disponible`), con `version_modelo`.

## Casos de prueba (Tabla 9) que cambian

| Caso | Cambio |
|---|---|
| API04 | Ahora incluye los rangos provisionales; fuera de rango → 422. |
| API05 | **Ajustado:** PTOG es un campo opcional aceptado (ausente, null, < 140 o ≥ 140 → 200). Otro campo desconocido → 422. |
| API08 | Valor plausible fuera del rango de entrenamiento → 200 con advertencia. |
| Nuevos | PTOG ausente, PTOG < 140 (sin regla, mismo score), PTOG = 140 y PTOG ≥ 140 (AR por regla). |
