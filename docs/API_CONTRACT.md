# Contrato de API — SVM v4

Arranque desde la raíz: `python -m uvicorn api.main:app --host 127.0.0.1 --port 8000`, con el entorno `labdiabetes` activado. OpenAPI se encuentra en `/docs`.

## Solicitud

`POST /estimar`, `Content-Type: application/json`. Se rechazan campos adicionales, cadenas en campos numéricos, booleanos y valores no finitos.

| Campo | Tipo y unidad | Intervalo técnico inclusivo |
|---|---|---|
| edad_anios | entero, años | 18–120 |
| sexo | cadena | F o M |
| ptog_2h_mg_dl | número, mg/dL; omitible o null | 20–1000 |
| insulina_ayuno_uU_ml | número, µU/mL | 0,1–500 |
| colesterol_total_mg_dl | número, mg/dL | 50–1000 |
| hdl_mg_dl | número, mg/dL | 5–250 |
| ldl_mg_dl | número, mg/dL | 10–500 |
| trigliceridos_mg_dl | número, mg/dL | 10–5000 |

Todos salvo PTOG son obligatorios. El pipeline imputa PTOG cuando falta. Glucemia, HbA1c, identificadores y etiquetas no se aceptan como entradas. Los límites proceden de la decisión técnica del equipo en `docs/v2/DECISIONES_V2.md`, commit `4be47fb`; no son umbrales para clasificar riesgo. No se aplica la regla clínica adicional de v2.

## Respuesta

HTTP 200, ejemplo de estructura (la categoría depende del modelo):

```json
{"categoria_riesgo":"MR","estado_procesamiento":"exitoso","error":null}
```

Categorías operativas: `AR`, `MR`, `BR`. No constituyen diagnóstico. La cabecera `X-Model-Version` identifica el artefacto; no se publican probabilidades.

Los errores de `/estimar` mantienen los tres campos: categoría `null`, estado `error` y mensaje genérico. HTTP 400 indica JSON mal formado; 422, entradas inválidas; 503, modelo no disponible; 500, fallo de inferencia. Tras un fallo de inferencia el servicio queda no disponible hasta reiniciar y verificar su causa. No se reflejan datos de entrada ni excepciones internas.

`GET /health` devuelve `listo`, `version_modelo` y `estado_procesamiento`, con HTTP 200 o 503. Laravel debe comprobar disponibilidad y manejar errores; una respuesta fallida nunca debe interpretarse como riesgo bajo.

El modelo se carga una vez por proceso desde `configs/model_registry.json`, verificando integridad, evidencia, esquema y versiones. La API no entrena ni lee los datasets. La configuración y los artefactos deben proceder del repositorio confiable. Este servicio no implementa autenticación; su publicación requiere la infraestructura de acceso del sistema integrador.
