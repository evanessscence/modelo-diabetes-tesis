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
**Los diez campos son obligatorios, completos y no admiten null.** El contrato
previo no establecía información mínima suficiente para estimar con faltantes;
por instrucción del proyecto se adopta esta condición inicial. La presencia de
imputadores en el pipeline no autoriza combinaciones de datos ausentes.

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
entero; no se normalizan sexo ni unidades. No hay rangos clínicos de entrada
documentados: esta versión no añade mínimos ni máximos, ni interpreta los
umbrales de etiquetado como límites de aceptación. La validación de tipos no
certifica plausibilidad clínica. El consumidor debe enviar las unidades indicadas.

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
  "version_modelo": "random_forest_38672661_dbe8497b",
  "estado_procesamiento": "exitoso"
}
```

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

- 422: solicitud inválida; `error="Solicitud inválida"`, estado `error` y
  lista `detalles` con `campo` y `tipo` de error (sin valores recibidos).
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
las diez variables del contrato y muestra la categoría devuelta por la API
junto al nombre del modelo, Random Forest. Los datos administrativos y la glucosa al azar se muestran en el
informe local. El punto de entrada para consumir solo la API sigue siendo
`api.main:app`.
