# Contrato de inferencia local de Random Forest

Este contrato actualiza la respuesta de integración del contexto original por
solicitud explícita: devuelve `categoria` original y `probabilidades` además de
versión y estado. Laravel traduce las etiquetas. No cambia entrenamiento,
umbrales de etiquetado, artefactos ni resultados de evaluación.

## Arranque

Desde la raíz del repositorio:

```bash
conda run --no-capture-output -n tesis-diabetes python -B -m uvicorn api.main:app --host 127.0.0.1 --port 8000 --workers 1 --no-access-log
```

OpenAPI y formulario local: `http://127.0.0.1:8000/docs`.
Detener con Ctrl+C. El servicio se limita a loopback en esta etapa; no se ha
desplegado ni aprobado para producción. No añade autenticación ni integración
con Laravel en esta fase. Usar un solo proceso carga una sola copia del pipeline;
cada proceso adicional tendría su propia instancia. No usar `--reload` para
esta ejecución reproducible.

Dependencias directas de API verificadas: FastAPI 0.138.0, Pydantic 2.14.1,
Uvicorn 0.52.4, HTTPX 0.28.1 (pruebas). Se conservan las versiones del modelo
fijadas en `environment.yml`. Pydantic es una dependencia directa nueva; los
otros tres paquetes ya estaban declarados y ahora están fijados e instalados.
El entorno local es `tesis-diabetes`; el nombre del YAML sigue siendo `labdiabetes`.

## Entrada: POST /estimar

Enviar un objeto JSON, con `Content-Type: application/json`.
**`edad_anios` y `sexo` son obligatorios y no admiten null** (si faltan: 422).
Las ocho pruebas de laboratorio son opcionales: pueden omitirse o enviarse como
null, y el pipeline guardado las imputa con la mediana aprendida en el
entrenamiento. Se exige **al menos una prueba con valor**: si todas faltan, la
API responde 422 con estado `error`, `error="Se requiere al menos un resultado
de laboratorio para generar la estimación"` y `detalles` de tipo
`sin_resultados_laboratorio`, sin estimación. Este mínimo es una regla operativa
de la API; no se ha validado metodológicamente el desempeño con faltantes.

| Campo | Tipo JSON | Unidad / valores |
|---|---|---|
| edad_anios | entero | años |
| sexo | cadena | exactamente F o M |
| glucemia_ayuno_mg_dl | número | mg/dL |
| hba1c_porcentaje | número | % |
| ptog_2h_mg_dl | número | mg/dL |
| insulina_ayuno_uU_ml | número | µU/mL |
| colesterol_total_mg_dl | número | mg/dL |
| hdl_mg_dl | número | mg/dL |
| ldl_mg_dl | número | mg/dL |
| trigliceridos_mg_dl | número | mg/dL |

Se rechazan campos adicionales (incluidos `seqn`, nombre y etiqueta), cadenas
numéricas, booleanos como números, listas, objetos, NaN e infinitos. Edad exige
entero; no se normalizan sexo ni unidades. No se interpretan los umbrales de
etiquetado como límites de aceptación. La validación no certifica plausibilidad
clínica. El consumidor debe enviar las unidades indicadas.

### Valores de las pruebas de laboratorio

1. **Vacío (null u omitido):** se acepta y se imputa (ver arriba).
2. **0 o negativo:** 422, estado `error`, `error="El valor de <prueba> debe ser
   mayor que 0"` y `detalles` con el `campo` y `tipo="valor_no_positivo"`. Si hay
   varias pruebas inválidas, los mensajes se unen con `; `.
3. **Mayor que 0:** se usa tal cual. Si está fuera del rango de referencia, se
   estima igualmente (200), la prueba se lista en `variables_fuera_de_rango` y
   se añade a `advertencias`, por ejemplo: "Triglicéridos = 600 mg/dL está fuera
   del rango observado en los datos de entrenamiento (10–399 mg/dL). Interprete
   el resultado con mayor cautela." Los límites son inclusivos.

Rangos de referencia en `configs/rangos_referencia_laboratorio.json`. Fuente:
Tabla 20 de la tesis, `v4dataset_NHANES_entrenamiento.csv`, 9 876 registros,
SHA-256 `9ab0031027cb802e60f3b69e5b1c92bd4eaefa0265c7461205104a87563c1729`
(archivo no incluido en el repositorio).

| Prueba | Mínimo | Máximo | Unidad |
|---|---|---|---|
| glucemia_ayuno_mg_dl | 47 | 454 | mg/dL |
| hba1c_porcentaje | 2.8 | 16.5 | % |
| ptog_2h_mg_dl | 35 | 542 | mg/dL |
| insulina_ayuno_uU_ml | 0.14 | 256.88 | µU/mL |
| colesterol_total_mg_dl | 69 | 463 | mg/dL |
| hdl_mg_dl | 6 | 226 | mg/dL |
| ldl_mg_dl | 14 | 375 | mg/dL |
| trigliceridos_mg_dl | 10 | 399 | mg/dL |

Edad y sexo conservan sus reglas: no tienen rango de referencia.

El DataFrame se construye en el orden de las diez columnas del artefacto.
No se replica la imputación, codificación ni estandarización: el pipeline
guardado aplica sus transformaciones mediante inferencia.

## Ejemplo sintético ejecutado

```bash
curl -sS http://127.0.0.1:8000/estimar \
  -H 'Content-Type: application/json' \
  -d '{"edad_anios":40,"sexo":"F","glucemia_ayuno_mg_dl":90,"hba1c_porcentaje":5.0,"ptog_2h_mg_dl":110,"insulina_ayuno_uU_ml":8,"colesterol_total_mg_dl":180,"hdl_mg_dl":55,"ldl_mg_dl":65,"trigliceridos_mg_dl":100}'
```

Respuesta real obtenida con TestClient sobre la API y el artefacto seleccionado
(HTTP 200, entrada artificial; no constituye evaluación de desempeño):

```json
{
  "categoria": "BR",
  "probabilidades": {
    "AR": 0.06393819770738524,
    "BR": 0.6089619425439612,
    "MR": 0.32709985974865363
  },
  "version_modelo": "SVM",
  "estado_procesamiento": "exitoso",
  "variables_imputadas": [],
  "variables_fuera_de_rango": [],
  "advertencias": [
    "Estimación de riesgo; no constituye un diagnóstico médico."
  ],
  "fecha_estimacion": "2026-11-29T18:41:55-06:00"
}
```

`advertencias` siempre incluye la advertencia de no diagnóstico como primer
elemento. Si hubo
pruebas null, `variables_imputadas` las lista en el orden del contrato y se
añade, por ejemplo: "La estimación se generó con 2 pruebas imputadas con la
mediana del entrenamiento: ptog_2h_mg_dl, insulina_ayuno_uU_ml. Interprete el
resultado con mayor cautela."

`fecha_estimacion` (RF-07) es la fecha y hora en que la API procesó la solicitud,
en ISO 8601 con precisión de segundos y zona `America/Managua` (UTC-06:00, sin
horario de verano). Se genera en el servidor; no es la fecha de toma de muestra
ni de realización del examen.

`categoria` proviene de `predict()`. Las probabilidades se vinculan mediante
`classes_` (actualmente AR, BR, MR), no por un orden supuesto ni por umbrales
añadidos. Son probabilidades no calibradas de categorías operativas; no son
riesgos clínicos validados ni un diagnóstico. Laravel debe consumirlas por clave.

## Disponibilidad, errores e integridad

`GET /health` devuelve 200 con `listo=true`, versión y
`estado_procesamiento="listo"` cuando el pipeline está cargado. Si no pudo
cargarse, devuelve 503 con `listo=false`, versión null y estado `no_disponible`.
No es una aprobación de producción ni una evaluación clínica.

El arranque consulta `configs/random_forest_selection.json`, exige selección y
prueba final ejecutada, verifica SHA-256 de los bytes del modelo antes de
deserializar, integridad e identidad del reporte final, versiones originales
Python/pandas/scikit-learn y NumPy/SciPy/joblib de la evaluación. Verifica tipo
del pipeline, entradas, clases e hiperparámetros. Se deserializan exactamente los
bytes verificados, una sola vez; las solicitudes reutilizan el objeto en memoria.
No se lee el conjunto reservado ni se ejecuta código de entrenamiento.

Todas las respuestas de error (422, 503 y 500) siguen el esquema `ErrorResponse`:
`estado_procesamiento="error"`, `error`, `fecha_estimacion` (mismo formato que
en la respuesta exitosa) y, en 422, `detalles`. Nunca incluyen categoría ni
probabilidades.

- 422: solicitud inválida; `error="Solicitud inválida"` (o el mensaje de falta
  de resultados de laboratorio) y lista `detalles` con `campo` y `tipo` de
  error (sin valores recibidos).
- 503: modelo no disponible; no se devuelve categoría ni probabilidades.
- 500: fallo de inferencia; mensaje genérico sin detalles internos. Se retira
  el predictor de servicio: health pasa a 503 y las siguientes estimaciones
  también devuelven 503. Es necesario revisar la causa y reiniciar para recargar.

Los logs propios solo registran mensajes genéricos de fallo. No se registran
cuerpos, variables clínicas, errores internos con datos ni identificadores.
El comando de arranque desactiva además el access log de Uvicorn.

## Pruebas

```bash
conda run -n tesis-diabetes python -B -m pytest -q -p no:cacheprovider
```

Las pruebas de API cargan el pipeline verificado y usan únicamente entradas
artificiales para comparar categoría y probabilidades con inferencia directa.
Comprueban carga única, ausencia de `fit`, contrato estricto, faltantes,
integridad, incompatibilidad de versiones, estado 503 y ausencia de datos en
errores/logs. Las simulaciones de corrupción se hacen sobre copias temporales.
También verifican que los hashes del modelo y evidencias finales permanecen
intactos. No vuelven a evaluar el conjunto de prueba ni reajustan el modelo.

## Prototipo local de la interfaz

Desde la raíz del repositorio, con el mismo entorno:

```bash
conda run --no-capture-output -n tesis-diabetes python -B -m uvicorn api.demo:app --host 127.0.0.1 --port 8000 --workers 1 --no-access-log
```

Abrir `http://127.0.0.1:8000/demo/` y usar únicamente datos ficticios. El
prototipo y `POST /estimar` comparten origen. El formulario envía exclusivamente
las diez variables del contrato: edad y sexo son obligatorios y las pruebas de
laboratorio vacías se envían como null. Un valor no numérico en una prueba se
rechaza en el navegador indicando el campo. Si solo hay edad y sexo, se muestra
el mensaje devuelto por la API. El informe muestra la categoría, el nombre del
modelo como etiqueta fija "SVM" (texto del prototipo; la
estimación proviene del modelo que carga la API, Random Forest), fecha y hora de la estimación (dd/mm/aaaa hh:mm, hora de
Managua), estado del procesamiento y la advertencia de no diagnóstico (no
muestra versión del modelo ni probabilidades); si hubo pruebas imputadas, un recuadro de aviso separado con la
advertencia y la lista de pruebas; en ese mismo recuadro se muestran las
advertencias y la lista de valores fuera del rango de referencia. Un 0 o
negativo muestra el mensaje de error de la API. Si la API no responde, indica que la
estimación no se completó y no muestra categoría. Los datos administrativos y la glucosa al azar se muestran en el
informe local. El punto de entrada para consumir solo la API sigue siendo
`api.main:app`.
