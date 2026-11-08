# Contexto del proyecto — LabDiabetes

## 1. Información general

**Alcance vigente de la entrega:** API v2 conectada a interfaces de simulación
de formularios del repositorio `evanessscence/interfaces-modelo-diabetes`.
La integración con Laravel queda como trabajo futuro; las referencias a Laravel
en este contexto describen esa arquitectura futura. El contrato vigente está en
`docs/v2/API_CONTRACT_V2.md` y la preparación de la interfaz se documenta en
`docs/v2/FRONTEND_SIMULACION_V2.md`.

**Nombre del repositorio:** `modelo-diabetes-tesis`

**Título de la investigación:** Desarrollo de un modelo de aprendizaje automático para la estimación del riesgo de diabetes mellitus tipo 2 en el sistema de gestión del Laboratorio Clínico de la Universidad Americana.

**Institución:** Universidad Americana (UAM), Managua, Nicaragua.

**Área de investigación:** Ingeniería en Sistemas de la Información, aprendizaje automático supervisado y sistemas de información en salud.

El proyecto consiste en desarrollar un componente de aprendizaje automático que permita estimar una categoría de riesgo de diabetes mellitus tipo 2 a partir de resultados bioquímicos y características del paciente.

El modelo seleccionado será integrado mediante una API REST al sistema de gestión del Laboratorio Clínico UAM, desarrollado en Laravel. Su función será proporcionar información complementaria para la evaluación clínica, sin constituir un diagnóstico médico ni sustituir el criterio de los profesionales de salud.

## 2. Objetivo del componente de aprendizaje automático

Desarrollar, entrenar, comparar y evaluar tres algoritmos supervisados de clasificación para seleccionar el que presente el desempeño más adecuado en la estimación de categorías de riesgo de diabetes mellitus tipo 2.

Los algoritmos establecidos son:

1. K-Nearest Neighbors (KNN).
2. Support Vector Machine (SVM).
3. Random Forest.

Cada algoritmo tendrá su propio archivo de entrenamiento y configuración de hiperparámetros. Los tres utilizarán un procedimiento común de preparación de datos, división del conjunto de observaciones y evaluación.

La selección se realizará posteriormente, a partir de los resultados cuantitativos obtenidos. Únicamente el algoritmo seleccionado será integrado a la API.

## 3. Características del conjunto de datos

### 3.1. Origen y tamaño

El conjunto de datos utilizado en la investigación contiene **22,143 registros** y comprende características de los pacientes y resultados de laboratorio.

Los criterios de clasificación proporcionados corresponden a una tabla identificada como "Criterios de clasificación y disponibilidad de datos NHANES".

No se utilizarán datos sintéticos para el entrenamiento, validación o evaluación de los algoritmos.

Antes de entrenar, se verificará la integridad del archivo, la cantidad efectiva de observaciones, los valores faltantes y la disponibilidad de las variables.

### 3.2. Variables del conjunto de datos

El conjunto de datos contiene las siguientes variables:

| Variable | Descripción | Unidad |
|---|---|---|
| `edad_anio` | Edad del paciente | Años |
| `sexo` | Sexo del paciente | Categórica |
| `glucemia_ayuno_mg_dl` | Glucemia en ayunas | mg/dL |
| `hba1c_por` | Hemoglobina glicosilada (HbA1c) | % |
| `ptog_2h_mg_dl` | Glucosa a las dos horas de la prueba de tolerancia oral | mg/dL |
| `insulina_ayuno_uU_ml` | Insulina en ayunas | µU/mL |
| `colesterol_total_mg_dl` | Colesterol total | mg/dL |
| `hdl_mg_dl` | Colesterol HDL | mg/dL |
| `ldl_mg_dl` | Colesterol LDL | mg/dL |
| `trigliceridos_mg_dl` | Triglicéridos | mg/dL |

Los nombres presentados constituyen el esquema de referencia para el desarrollo. Antes de implementar la lectura del dataset deberán contrastarse con los encabezados exactos del archivo Excel, incluyendo mayúsculas, caracteres especiales y sufijos.

Las variables disponibles se utilizarán como candidatas para el entrenamiento, previa evaluación de calidad, disponibilidad y pertinencia.

La variable `sexo` deberá codificarse según los valores reales encontrados en el dataset. No se asumirá una codificación específica sin examinar los registros.

### 3.3. Calidad y disponibilidad de los datos

Antes de entrenar los algoritmos se realizará un análisis exploratorio dirigido a identificar:

- Valores faltantes por variable.
- Registros duplicados.
- Tipos de datos y consistencia de unidades.
- Valores fuera de rangos plausibles.
- Distribución de las variables numéricas.
- Frecuencia de las categorías de riesgo.
- Disponibilidad conjunta de los predictores.
- Posibles relaciones entre las variables.

La tabla de clasificación presenta distintos números de participantes con datos disponibles para cada prueba de laboratorio. Por tanto, no debe asumirse que las 22,143 observaciones tienen información completa en todas las columnas.

El procedimiento de tratamiento de valores faltantes deberá definirse antes del entrenamiento y documentarse como parte de la metodología experimental.

### 4. Criterios de clasificación y prioridad de riesgo

El proyecto empleará los umbrales definidos en la tabla original de criterios de clasificación y disponibilidad de datos NHANES. Estos umbrales responden al propósito de identificar alteraciones glucémicas y metabólicas de manera temprana, antes de que necesariamente se alcancen los valores diagnósticos de diabetes mellitus tipo 2.

La clasificación se realizará mediante una regla jerárquica, con prioridad **ALTO > MEDIO > BAJO**.

**Riesgo alto:** se asignará cuando al menos una de las siguientes condiciones se cumpla:

- Glucemia en ayunas ≥ 100 mg/dL.
- HbA1c ≥ 5.6 %.
- PTOG a las dos horas ≥ 140 mg/dL.

**Riesgo medio:** se asignará cuando no se cumpla ningún criterio de riesgo alto y al menos uno de los siguientes indicadores presente una alteración:

- Insulina en ayunas > 10 µU/mL.
- Colesterol total > 200 mg/dL.
- Colesterol HDL < 50 mg/dL.
- Colesterol LDL > 70 mg/dL.
- Triglicéridos > 150 mg/dL.

**Riesgo bajo:** se asignará cuando todos los indicadores bioquímicos estén disponibles y ninguno cumpla los criterios de riesgo alto o medio.

Los valores exactamente iguales a los umbrales de insulina y perfil lipídico se considerarán dentro del intervalo no alterado de la clasificación operativa.

En registros incompletos, la categoría solo se asignará cuando la información disponible permita determinarla sin contradicción. Los registros restantes se identificarán como no clasificables y no se utilizarán para entrenar algoritmos supervisados hasta que se establezca su tratamiento metodológico.

Las variables de edad y sexo se conservarán como predictores, sin aplicarles umbrales adicionales, debido a que la tabla original no establece criterios específicos para ellas.

Los algoritmos KNN, SVM y Random Forest serán entrenados para reproducir las categorías construidas mediante estas reglas. El objetivo experimental será comparar su concordancia con la clasificación operativa definida, sin pretender descubrir nuevas relaciones clínicas entre las variables.

Los umbrales son propios de la operacionalización del proyecto y no deberán presentarse como una escala de riesgo oficialmente validada por la American Diabetes Association.

La estimación resultante será una herramienta complementaria de apoyo a la evaluación clínica y no constituirá un diagnóstico médico.

## 5. Preparación y separación de los datos

### 5.1. Distribución del conjunto de datos

Se utilizará una distribución de:

- **80 % para entrenamiento:** 17,714 observaciones.
- **20 % para evaluación final:** 4,429 observaciones.

Estas cantidades corresponden a la división inicial prevista de las 22,143 filas, siempre que todas resulten elegibles para el análisis.

La separación se realizará mediante `train_test_split` de scikit-learn, utilizando una semilla aleatoria documentada.

Se priorizará la estratificación por categoría de riesgo para conservar proporciones similares entre los conjuntos, siempre que las frecuencias de cada clase lo permitan.

### 5.2. Validación durante el entrenamiento

Dentro del 80 % destinado al entrenamiento se realizará la validación cruzada necesaria para ajustar hiperparámetros y comparar los algoritmos.

El 20 % reservado para evaluación final permanecerá separado durante todo el proceso de entrenamiento y selección.

No se utilizará el conjunto de evaluación final para optimizar los algoritmos ni decidir cuál debe seleccionarse.

### 5.3. Preprocesamiento

La preparación incluirá los procedimientos que resulten necesarios después de analizar el dataset:

- Validación y conversión de tipos de datos.
- Tratamiento de valores faltantes.
- Codificación de variables categóricas.
- Estandarización de variables numéricas cuando corresponda.
- Verificación de variables predictoras y objetivo.
- Prevención de fuga de información.

Se utilizarán pipelines de scikit-learn para asegurar que las transformaciones aprendidas se ajusten únicamente con los datos de entrenamiento de cada partición o pliegue.

La preparación aplicada durante la inferencia deberá ser idéntica a la utilizada durante el entrenamiento.

## 6. Entrenamiento independiente de algoritmos

### 6.1. K-Nearest Neighbors

El archivo `src/trainknn.py` contendrá la implementación del clasificador KNN.

El entrenamiento contemplará la evaluación de hiperparámetros como el número de vecinos, la ponderación y la métrica de distancia, mediante procedimientos de validación definidos.

Debido a que KNN depende de distancias entre observaciones, la estandarización de variables numéricas formará parte de su pipeline.

### 6.2. Support Vector Machine

El archivo `src/trainsvm.py` contendrá el entrenamiento del clasificador SVM.

Se evaluarán configuraciones pertinentes del algoritmo, considerando parámetros como `C`, el tipo de kernel y otros asociados a la configuración seleccionada.

La estandarización será incorporada dentro de su pipeline de preprocesamiento.

### 6.3. Random Forest

El archivo `src/trainrandomforest.py` contendrá el entrenamiento del clasificador Random Forest.

La optimización contemplará parámetros como el número de árboles, la profundidad máxima y las restricciones para división y tamaño mínimo de hojas.

Se utilizará el mismo conjunto de entrenamiento y procedimiento de validación establecido para los demás algoritmos.

## 7. Métricas de evaluación

Los tres modelos serán evaluados mediante las ocho métricas establecidas en la investigación:

1. **Matriz de confusión:** identificación de clasificaciones correctas e incorrectas entre las categorías bajo, medio y alto.
2. **Exactitud (Accuracy):** proporción global de observaciones correctamente clasificadas.
3. **Precisión (Precision):** proporción de predicciones de una categoría que corresponden realmente a ella.
4. **Sensibilidad (Recall):** capacidad para identificar correctamente los casos pertenecientes a cada categoría.
5. **Especificidad (Specificity):** capacidad para reconocer observaciones que no pertenecen a una categoría determinada.
6. **F1-Score:** media armónica de precisión y sensibilidad.
7. **Curva ROC y área bajo la curva (AUC):** evaluación de la capacidad discriminativa del clasificador.
8. **Brier Score:** evaluación del error de las probabilidades estimadas por el modelo.

### 7.1. Evaluación multiclase

Debido a que existen tres categorías, las métricas que originalmente se definen para clasificación binaria deberán adaptarse a un problema multiclase.

Para precisión, sensibilidad, especificidad y F1-Score se deberán documentar los resultados por categoría y los promedios apropiados, tales como macro y ponderado cuando correspondan.

Para ROC/AUC se establecerá una estrategia multiclase, por ejemplo uno contra el resto (One-vs-Rest).

La evaluación mediante Brier Score requerirá probabilidades por categoría. Si un algoritmo no proporciona probabilidades directamente, se definirá un procedimiento apropiado de calibración dentro del conjunto de entrenamiento.

No se confundirán puntuaciones de decisión con probabilidades calibradas.

### 7.2. Comparación y selección del modelo

Los resultados se consolidarán mediante `src/comparemodels.py`.

La elección del algoritmo final considerará conjuntamente las métricas, con especial atención a la sensibilidad por categoría, los errores de clasificación relevantes y la confiabilidad de las probabilidades estimadas cuando corresponda.

Los criterios de selección deberán definirse antes de utilizar el conjunto de evaluación final.

El algoritmo seleccionado se registrará y exportará mediante `src/select_model.py`.

Se conservarán las métricas y configuraciones de los tres modelos para documentar la comparación experimental en la tesis.

## 8. Arquitectura del repositorio

La organización propuesta es:

```text
modelo-diabetes-tesis/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── src/
│   ├── dataloader.py
│   ├── preprocessing.py
│   ├── splitdata.py
│   ├── trainknn.py
│   ├── trainsvm.py
│   ├── trainrandomforest.py
│   ├── evaluation.py
│   ├── comparemodels.py
│   └── selectmodel.py
│
├── api/
│   ├── main.py
│   ├── schemas.py
│   └── predictor.py
│
├── models/
│   ├── candidates/
│   └── production/
│
├── results/
│   ├── metrics/
│   └── figures/
│
├── configs/
│   ├── training.yaml
│   └── model_registry.json
│
├── tests/
│
├── docs/
│   └── PROJECT_CONTEXT.md
│
├── AGENTS.md
├── environment.yml
├── .gitignore
└── README.md
```

Cada archivo deberá mantener una responsabilidad definida.

Las funciones compartidas se implementarán en módulos reutilizables para evitar duplicación de procedimientos.

La API se desarrollará independientemente del entrenamiento y no incluirá la lógica necesaria para volver a entrenar los clasificadores.

## 9. Integración mediante API REST

### 9.1. Arquitectura

La comunicación prevista es:

**Sistema Laravel → API FastAPI → Modelo seleccionado → Respuesta JSON → Laravel**

Laravel será responsable de recuperar los resultados registrados del paciente y solicitar la estimación.

FastAPI validará los datos recibidos y ejecutará únicamente el modelo seleccionado.

El modelo cargado por la API deberá conservar el mismo preprocesamiento aplicado durante su entrenamiento.

### 9.2. Respuesta de la API

El contrato vigente para la integración local está en [API_CONTRACT.md](API_CONTRACT.md).
Por solicitud explícita del proyecto, sustituye la respuesta inicialmente
prevista: `POST /estimar` devuelve `categoria` con la etiqueta original AR, BR
o MR, `probabilidades` asociadas mediante `classes_`, `version_modelo` y
`estado_procesamiento`. Laravel traduce las etiquetas a alto, medio y bajo.
Las probabilidades no están calibradas ni equivalen a riesgo clínico validado.

`GET /health` informa disponibilidad del pipeline. La entrada inicial exige
las diez variables completas, dado que no se definió un mínimo de información
para inferencia con faltantes. Los errores usan códigos HTTP apropiados y no
exponen valores recibidos ni detalles internos. Véanse reglas y ejemplos en el
contrato vigente.

### 9.3. Condiciones de inferencia

La API deberá:

- Aceptar únicamente variables definidas en el esquema del modelo seleccionado.
- Validar tipos de datos y unidades esperadas.
- Aplicar las transformaciones del pipeline entrenado.
- Rechazar las solicitudes que no puedan procesarse de forma válida.
- Devolver categoría original, probabilidades, versión y estado conforme al contrato vigente.
- Mantener el entrenamiento separado del proceso de inferencia.

Se exponen únicamente las probabilidades solicitadas en el contrato; no se devuelven métricas de evaluación ni datos individuales del entrenamiento.

## 10. Pruebas y reproducibilidad

Se utilizará pytest para verificar las funciones implementadas y el comportamiento de la API.

Las pruebas deberán utilizar los datos disponibles conforme a las autorizaciones del proyecto.

No se generarán datasets sintéticos ni observaciones artificiales para entrenar, validar o evaluar los clasificadores.

Las pruebas funcionales de la API deberán utilizar entradas controladas y autorizadas que no comprometan información sensible de pacientes.

Se conservarán las configuraciones de entrenamiento, versiones de dependencias, semillas aleatorias, resultados de validación y artefactos pertinentes para asegurar la trazabilidad del proceso.

## 11. Consideraciones metodológicas

La comparación de los tres algoritmos constituye una parte central de la investigación y deberá documentarse con resultados verificables.

El desempeño obtenido se interpretará considerando las limitaciones del conjunto de datos y la forma en que se construyeron las categorías de referencia.

Dado que varios predictores también forman parte de los criterios de clasificación, se evaluará expresamente el riesgo de que los modelos aprendan a reproducir las reglas de etiquetado, en lugar de identificar relaciones predictivas independientes.

No se interpretará una exactitud elevada como evidencia suficiente de utilidad clínica.

La evaluación con los datos disponibles tampoco equivale a una validación clínica externa.

## 12. Tecnologías utilizadas

- Python 3.11.
- Anaconda y entorno Conda `labdiabetes`.
- Visual Studio Code.
- NumPy.
- Pandas.
- SciPy.
- Scikit-learn.
- Matplotlib.
- Seaborn.
- Openpyxl.
- Joblib.
- FastAPI.
- Uvicorn.
- HTTPX.
- Pytest.
- Git y GitHub.

## 13. Estado actual del desarrollo

El entorno de desarrollo se encuentra preparado y las dependencias iniciales han sido instaladas.

El repositorio `modelo-diabetes-tesis` está destinado al código de entrenamiento, evaluación y futura API.

Se han establecido las variables del dataset, los criterios de clasificación, los tres algoritmos de entrenamiento y las ocho métricas de evaluación.

La distribución prevista es de 80 % para entrenamiento y 20 % para evaluación final.

La siguiente etapa consiste en verificar el contenido del dataset y establecer la generación de etiquetas de referencia antes de implementar el preprocesamiento y entrenamiento.

Codex deberá revisar este documento antes de realizar modificaciones que afecten la metodología del proyecto.
