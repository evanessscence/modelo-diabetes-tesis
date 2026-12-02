# LabDiabetes

Modelo de aprendizaje automático y API REST para estimar una categoría operativa de riesgo de diabetes mellitus tipo 2. Proyecto de tesis de Ingeniería en Sistemas de la Información para el Laboratorio Clínico de la Universidad Americana, Managua.

La entrega integra **SVM v4** y conserva los tres modelos entrenados —KNN, SVM y Random Forest—, los datos utilizados, sus particiones y los resultados que permiten documentar la comparación. La API recibe ocho predictores y devuelve `AR`, `MR` o `BR`. **La estimación no constituye un diagnóstico médico ni una escala de riesgo clínicamente validada.**

## Inicio rápido

Desde la raíz del repositorio, con Conda instalado:

```powershell
conda env create -f environment.yml
conda activate labdiabetes
python -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```

Si el entorno ya existe, actualízalo con `conda env update -n labdiabetes -f environment.yml`. Utiliza Python 3.11 y las versiones fijadas en el entorno: los modelos serializados dependen de esas versiones. En Windows activa el entorno o usa `conda run -n labdiabetes`; invocar directamente su `python.exe` puede dejar sin resolver las DLL numéricas.

- Documentación interactiva: <http://127.0.0.1:8000/docs>.
- Disponibilidad del servicio: `GET /health`.
- Estimación individual: `POST /estimar`.

Ejemplo con valores artificiales para comprobar la integración:

```powershell
$entrada = @{
    edad_anios = 45
    sexo = "F"
    ptog_2h_mg_dl = $null
    insulina_ayuno_uU_ml = 9.5
    colesterol_total_mg_dl = 180
    hdl_mg_dl = 55
    ldl_mg_dl = 100
    trigliceridos_mg_dl = 110
} | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/estimar -ContentType "application/json" -Body $entrada
```

La respuesta contiene `categoria_riesgo`, `estado_procesamiento` y `error`; la cabecera `X-Model-Version` identifica el modelo. No se devuelven probabilidades ni scores. Consulta tipos, unidades, límites y errores en el [contrato de la API](docs/API_CONTRACT.md).

## Qué contiene esta entrega

```text
api/                 Servicio FastAPI de inferencia
configs/             Registro del único modelo integrado
data/raw/            Conjunto NHANES v4 utilizado como origen
data/processed/      Entrenamiento, prueba, manifiesto y hashes de la partición
models/candidates/   Tres pipelines entrenados y sus metadatos
results/metrics/     Validación de los tres modelos y prueba registrada de SVM
src/                 Lectura, preparación, entrenamiento y evaluación
tests/               Pruebas funcionales y de integridad
docs/                Metodología, contrato y decisiones del release
environment.yml      Entorno Conda reproducible
```

El [registro del modelo](configs/model_registry.json) apunta a `svm_9ab00310_af8282e1`, con sus hashes y evidencias. Se reutiliza el binario original de `models/candidates/` para evitar copias divergentes. La API carga únicamente ese modelo al iniciar; no entrena ni necesita leer los CSV durante una solicitud.

## Datos y entrenamiento

El conjunto v4 contiene **9 876 registros NHANES**: 7 900 para entrenamiento y 1 976 para prueba, con partición estratificada y semilla 42. Glucemia y HbA1c permanecen en los CSV para documentar la etiqueta, pero se excluyen de los predictores. `seqn` solo identifica observaciones. PTOG es el único predictor opcional y se imputa mediante el pipeline entrenado.

Para consultar la comparación conservada, sin entrenar ni evaluar nuevamente la prueba:

```powershell
python -m src.compare_models --dataset v4
```

Los comandos para reproducir el entrenamiento en una carpeta de experimentación separada están en [V4_RETRAINING.md](docs/V4_RETRAINING.md). Se mantienen scripts independientes para cada algoritmo y funciones comunes de preparación y métricas. Reentrenar genera candidatos; no cambia automáticamente el modelo de la API.

## Evidencia y alcance

SVM obtuvo F1 macro de **0,5430** en validación interna. La evaluación registrada el **26 de noviembre de 2026**, sobre las 1 976 observaciones de prueba, conserva estos resultados:

| Métrica de prueba | Valor |
|---|---:|
| Exactitud | 0,5526 |
| F1 macro | 0,5434 |
| AUC OvR macro | 0,7389 |
| Brier multiclase | 0,5646 |
| Sensibilidad AR | 0,6414 |
| Sensibilidad MR | 0,3700 |

Fuente: [reporte de prueba SVM](results/metrics/svm_9ab00310_af8282e1_test.json). Estos valores se conservan como evidencia; no se recalcularon para preparar la entrega.

El responsable del proyecto eligió SVM v4 para esta integración el **2 de diciembre de 2026**. Este registro es posterior a la prueba y **no acredita una selección formal previa a su consulta**. La definición oficial de la etiqueta v4 sigue pendiente de contraste; la validación interna reutiliza los pliegues de búsqueda y puede ser optimista. La sensibilidad de la categoría intermedia es limitada y no existe validación clínica externa de esta versión. Véanse el [contexto vigente](docs/PROJECT_CONTEXT.md) y el [informe experimental](docs/V4_RETRAINING.md).

## Verificación y documentación

```powershell
python -m pytest -q
```

Las pruebas funcionales utilizan entradas controladas y datos artificiales; sus resultados no son evidencia de desempeño clínico. El script de evaluación final conserva una protección contra repetir la prueba ya registrada.

- [Contexto y metodología vigente](docs/PROJECT_CONTEXT.md).
- [Entrenamiento y resultados v4](docs/V4_RETRAINING.md).
- [Contrato para integración con Laravel](docs/API_CONTRACT.md).
- [Ramas revisadas y depuración del release](docs/RELEASE.md).