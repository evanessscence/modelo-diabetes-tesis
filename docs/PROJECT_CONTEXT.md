# Contexto del proyecto — LabDiabetes

Este documento describe el alcance vigente de la entrega `release`, actualizado el **2 de diciembre de 2026**. Debe leerse antes de modificar datos, metodología, entrenamiento o inferencia. Los experimentos anteriores permanecen en el historial de Git y no definen el comportamiento de esta versión.

## 1. Investigación y objetivo

**Título:** Desarrollo de un modelo de aprendizaje automático para la estimación del riesgo de diabetes mellitus tipo 2 en el sistema de gestión del Laboratorio Clínico de la Universidad Americana.

**Institución:** Universidad Americana, Managua, Nicaragua. Tesis de Ingeniería en Sistemas de la Información.

Se desarrollaron y compararon K-Nearest Neighbors (KNN), Support Vector Machine (SVM) y Random Forest, con preparación y particiones comunes. El responsable del proyecto eligió **SVM v4** para la API del release. Los tres artefactos y sus métricas de validación se conservan para la tesis.

La estimación es una categoría operativa de apoyo. No constituye un diagnóstico médico, una probabilidad de desarrollar diabetes en un plazo definido ni una escala de riesgo clínicamente validada.

## 2. Datos y variables vigentes

El origen es `data/raw/v4dataset_NHANES_entrenamiento.csv`: **9 876 registros NHANES** con etiqueta existente `clasificacion` y categorías `AR`, `MR`, `BR`. Se conservan los bytes originales de los datos y artefactos. El identificador público `seqn` permite comprobar disjunción y trazabilidad; no es predictor.

| Rol | Columnas |
|---|---|
| Predictores numéricos | `edad_anios`, `ptog_2h_mg_dl`, `insulina_ayuno_uU_ml`, `colesterol_total_mg_dl`, `hdl_mg_dl`, `ldl_mg_dl`, `trigliceridos_mg_dl` |
| Predictor categórico | `sexo`: `F` o `M` |
| Variables excluidas del modelo | `glucemia_ayuno_mg_dl`, `hba1c_porcentaje` |
| Objetivo | `clasificacion`: `AR`, `MR`, `BR` |
| Trazabilidad | `seqn` |

Edad se expresa en años, insulina en µU/mL y las restantes pruebas predictoras en mg/dL. PTOG es el único predictor con faltantes (6 216 de 9 876 observaciones). El resto debe estar completo. Los esquemas y rutas están centralizados en `src/dataset_config.py`.

La selección original exige disponibilidad de edad, sexo, glucemia, HbA1c, insulina y perfil lipídico; puede introducir sesgo por casos completos. Los datos completos y la auditoría histórica permanecen en el commit `5325cc9`; el release conserva únicamente el conjunto utilizado por v4 y sus particiones.

## 3. Etiqueta y alcance metodológico

El código utiliza las etiquetas existentes del CSV; **no las genera ni aplica umbrales clínicos durante inferencia**. Glucemia y HbA1c se excluyen porque definen la etiqueta del experimento. La auditoría histórica encontró concordancia con una regla basada en ambas variables, detallada en [V4_RETRAINING.md](V4_RETRAINING.md).

Esa regla fue **inferida de los datos**. Su correspondencia con la definición metodológica oficial del proyecto sigue pendiente de confirmación. No debe presentarse como criterio diagnóstico, recomendación médica ni regla validada por una entidad clínica.

Las etiquetas y predictores v4 difieren de v2 y del experimento original. No se mezclan sus modelos, particiones ni métricas. La regla adicional que elevaba categorías en la antigua API v2 no se aplica al SVM v4. La categoría pública procede del modelo calibrado conservado, sin modificaciones posteriores de umbrales.

## 4. Preparación, entrenamiento y evaluación

La partición v4 es estratificada por clase, con semilla **42**, **7 900 observaciones de entrenamiento (80 %)** y **1 976 de prueba (20 %)**. Se comparte entre los tres algoritmos. El manifiesto por `seqn`, los conteos y los SHA-256 están en `data/processed/v4_NHANES_particiones_metadata.json` y archivos asociados.

La validación se realiza dentro del entrenamiento mediante cinco pliegues estratificados. Los pipelines ajustan imputación, codificación y estandarización solo con el entrenamiento de cada pliegue. Las variables numéricas se imputan con mediana y un indicador de faltante; `sexo`, con moda y codificación one-hot. SVM utiliza `CalibratedClassifierCV` con calibración sigmoide y tres pliegues internos que envuelven el pipeline completo.

Los scripts independientes son `src/train_knn.py`, `src/train_svm.py` y `src/train_random_forest.py`. La evaluación de KNN se ejecuta mediante `src/evaluate_knn.py`; SVM y Random Forest conservan sus métricas de validación durante el entrenamiento. `src/evaluation.py` centraliza métricas y `src/compare_models.py` presenta la comparación.

Las ocho métricas son matriz de confusión, exactitud, precisión, sensibilidad, especificidad, F1, ROC/AUC OvR y Brier multiclase. Se conservan resultados por clase y promedios pertinentes. El Brier es la media de la suma de errores cuadrados de las tres probabilidades, con rango 0–2. F1 macro orienta la búsqueda de hiperparámetros; la exactitud por sí sola no justifica una selección.

## 5. Modelo integrado y cronología

El artefacto integrado es `models/candidates/svm_9ab00310_af8282e1.joblib`. Sus metadatos originales y las métricas no se reescriben. `configs/model_registry.json` registra la selección para integración y enlaza el binario, sus hashes y la evaluación conservada.

- **26 de noviembre de 2026:** evaluación SVM registrada en `results/metrics/svm_9ab00310_af8282e1_test*`, con 1 976 observaciones y sin reajuste del modelo.
- **2 de diciembre de 2026:** elección explícita del responsable del proyecto de usar SVM v4 en el release.

El registro actual es **posterior a la evaluación**. No demuestra que existiera un acta o criterio formal de selección antes de consultar la prueba. Esta limitación no se corrige retroactivamente ni se oculta modificando fechas o métricas. La integración no repite la evaluación, no ajusta hiperparámetros y no selecciona algoritmos mediante resultados de prueba.

`src/evaluate_test_svm.py` se conserva para trazabilidad de la evaluación realizada y bloquea una nueva ejecución cuando existen sus salidas. Las pruebas automatizadas verifican ese comportamiento con entradas controladas.

## 6. Arquitectura de inferencia

**Laravel → API FastAPI → SVM v4 calibrado → respuesta JSON.**

La API carga una única vez el artefacto indicado en el registro, verifica integridad, versiones, esquema y evidencia asociada y aplica su preprocesamiento entrenado. No importa ni ejecuta scripts de entrenamiento; tampoco requiere los CSV para atender solicitudes.

`POST /estimar` acepta ocho predictores. PTOG puede omitirse o ser `null`; los siete restantes son obligatorios. Se rechazan campos adicionales, tipos incompatibles, valores no finitos y entradas fuera de los límites técnicos documentados. Estos límites proceden de una decisión técnica anterior y no son umbrales de clasificación.

La respuesta tiene tres campos: `categoria_riesgo` (`AR`, `MR`, `BR` o `null` ante error), `estado_procesamiento` y `error`. La versión se comunica en `X-Model-Version` y `/health`. No se exponen probabilidades, scores, datos de entrada ni detalles internos de errores. El [contrato de la API](API_CONTRACT.md) define el comportamiento de integración.

## 7. Reproducibilidad y mantenimiento

Se utiliza Python 3.11 y el entorno Conda `labdiabetes`, con versiones fijadas en `environment.yml`. Los artefactos serializados solo deben cargarse desde las rutas verificadas del repositorio. La separación entre código de inferencia y entrenamiento debe mantenerse.

La depuración del código puede cambiar el hash de implementación y, por tanto, los identificadores de futuros experimentos. Esto no autoriza a modificar los metadatos o resultados de los candidatos históricos. Para una reproducción exacta del código original se conserva la referencia `5325cc9`.

Las pruebas con pytest utilizan datos artificiales para verificar funcionamiento, separación de particiones, prevención de fuga, integridad y contrato HTTP. Sus métricas no representan desempeño clínico. No se incorporan datos clínicos identificables, credenciales ni archivos privados.

## 8. Limitaciones vigentes

- La definición oficial de la etiqueta debe contrastarse con el CSV v4 y documentarse.
- La búsqueda y la evaluación interna usan los mismos cinco pliegues, por lo que las métricas de validación pueden ser optimistas.
- La sensibilidad para `MR` es limitada; las métricas no justifican uso diagnóstico.
- La abundancia de PTOG faltante y la selección por casos completos condicionan la generalización.
- El registro de selección para integración es posterior a la prueba conservada.
- Esta entrega no aporta validación clínica externa del SVM v4.

Cambios en etiquetas, predictores, particiones, métricas de selección o comportamiento médico requieren explicar sus implicaciones antes de implementarlos. La descripción detallada del experimento y sus resultados se mantiene en [V4_RETRAINING.md](V4_RETRAINING.md); la procedencia de la consolidación está en [RELEASE.md](RELEASE.md).