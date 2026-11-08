# Parche descartado: PTOG opcional en la API v1

**Archivo:** `parche_descartado_ptog_opcional.patch`, el diff sin commit que se descartó en la rama `modelo-v2`.

## Qué hacía
Volvía opcional `ptog_2h_mg_dl` en la API v1 (`POST /estimar`). Tocaba cinco archivos:

| Archivo | Cambio |
|---|---|
| `api/schemas.py` | El campo admite null o puede omitirse. |
| `api/predictor.py` | Convierte la ausencia en `NaN`. |
| `tests/test_api.py` | Agrega las pruebas correspondientes. |
| `docs/API_CONTRACT.md` y `docs/PROJECT_CONTEXT.md` | Documentan el cambio. |

Al recibir `NaN`, el pipeline v1 imputaba PTOG con la mediana de entrenamiento (109 mg/dL) y activaba su indicador de faltante.

## Por qué se descartó
- **El indicador de faltante actúa como fuga.** En el conjunto de entrenamiento de v1, todos los registros MR y BR tenían PTOG medida (el etiquetado lo exigía para darles etiqueta definitiva). En cambio, el 79 % de los AR no la tenían. El modelo aprendió que "PTOG ausente" significa AR.
- **Efecto observado en un paciente artificial claramente BR** (glucemia 90, HbA1c 5.0, lípidos normales):

  | PTOG enviada | Estimación de la API v1 |
  |---|---|
  | Ninguna | AR (0.60) |
  | 110 | BR (0.61) |

- **Efecto sobre la prueba completa de v1:** el F1 macro pasa de 1.0 a 0.315 al forzar PTOG ausente, y el modelo estima AR en los 2,576 registros.
- **Consecuencia:** activar este parche haría que la API v1 sobreclasificara como AR a casi cualquier paciente sin PTOG, que es el caso habitual en el laboratorio.

## Decisión
- **v1:** sigue exigiendo PTOG. Su contrato vigente es el del último commit, con los diez campos obligatorios.
- **v2:** la PTOG opcional existe solo aquí (`POST /api/v2/estimaciones`). No es variable del modelo; se aplica como regla clínica de la especialista (PTOG ≥ 140 → AR). Ver `docs/v2/API_CONTRACT_V2.md` y `docs/v2/RESULTADOS_V2.md`.

El parche se conserva solo como evidencia del análisis. No debe aplicarse.
