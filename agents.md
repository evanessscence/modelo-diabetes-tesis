1. Contexto general

Este repositorio corresponde a una tesis universitaria de Ingeniería en Sistemas de la Información titulada:

"Desarrollo de un modelo de aprendizaje automático para la estimación del riesgo de diabetes mellitus tipo 2 en el sistema de gestión del Laboratorio Clínico de la Universidad Americana".

El proyecto se desarrolla en Python y posteriormente se integrará a una aplicación web existente, desarrollada en Laravel, mediante una API REST.

Antes de realizar cambios, leer docs/PROJECT_CONTEXT.md.

2. Objetivo técnico

Desarrollar, entrenar, evaluar y comparar tres algoritmos supervisados de clasificación:

K-Nearest Neighbors (KNN).

Support Vector Machine (SVM).

Random Forest.

Los tres algoritmos deben entrenarse de forma independiente, utilizando una estrategia común de preparación y evaluación de datos.

Al finalizar la comparación, se seleccionará un único modelo conforme a criterios previamente establecidos. Solamente ese modelo será utilizado por la API.

No asumir anticipadamente cuál será el algoritmo seleccionado.

3. Principios de desarrollo

Utilizar Python 3.11 y el entorno Conda labdiabetes.

Priorizar scikit-learn, pandas, NumPy, SciPy, Matplotlib, Seaborn y joblib.

Utilizar FastAPI para la futura API de inferencia.

Mantener una arquitectura modular, con responsabilidades bien definidas.

Implementar cada algoritmo en un archivo independiente.

Centralizar las funciones reutilizables para evitar duplicación.

Utilizar nombres descriptivos, convenciones PEP 8 y anotaciones de tipos cuando aporten claridad.

Mantener el código comprensible, trazable y apropiado para una tesis universitaria.

Documentar funciones y componentes relevantes en español.

Evitar dependencias innecesarias y abstracciones excesivas.

4. Reglas de aprendizaje automático

Separar datos de entrenamiento, validación y prueba.

Mantener las mismas particiones para los tres algoritmos.

Utilizar semillas aleatorias explícitas cuando corresponda.

Evitar fuga de información durante el preprocesamiento.

Ajustar imputadores, escaladores y transformaciones utilizando exclusivamente datos de entrenamiento dentro de pipelines.

Utilizar validación cruzada estratificada cuando resulte apropiada.

Evaluar métricas de clasificación acordes con el número de clases y su distribución.

Considerar matriz de confusión, exactitud, precisión, sensibilidad, especificidad, F1, ROC/AUC y calibración cuando correspondan.

No seleccionar un modelo únicamente por su exactitud.

No utilizar el conjunto de prueba para optimizar hiperparámetros o seleccionar el algoritmo.

Conservar los resultados de los experimentos para su documentación.

No modificar ni fabricar resultados para obtener métricas favorables.

No asignar etiquetas clínicas ni definir umbrales de riesgo sin fundamento y validación metodológica.

5. Organización del repositorio

Utilizar la siguiente estructura como referencia:

data/raw/: datos originales.

data/processed/: datos preparados.

src/data_loader.py: lectura y validación inicial de datos.

src/preprocessing.py: preparación de variables.

src/split_data.py: separación reproducible de datos.

src/train_knn.py: entrenamiento KNN.

src/train_svm.py: entrenamiento SVM.

src/train_random_forest.py: entrenamiento Random Forest.

src/evaluation.py: funciones comunes de evaluación.

src/compare_models.py: comparación de resultados.

src/select_model.py: promoción del modelo seleccionado.

api/: servicio de inferencia FastAPI.

models/candidates/: artefactos experimentales.

models/production/: artefacto del modelo seleccionado.

results/: métricas y figuras.

tests/: pruebas automatizadas.

configs/: parámetros y configuración.

docs/: documentación técnica y metodológica.

No crear archivos vacíos solamente para completar la estructura si todavía no se necesitan.

6. Arquitectura de la API

La API debe mantenerse independiente de los procesos de entrenamiento.

No entrenar modelos durante una solicitud HTTP.

Cargar solamente el modelo seleccionado y validado.

Exportar el pipeline completo, incluyendo las transformaciones utilizadas.

Validar variables de entrada, tipos de datos y rangos razonables.

Utilizar solicitudes y respuestas JSON.

Incorporar versión del modelo y estado de procesamiento.

No presentar la estimación como diagnóstico médico.

No ejecutar archivos de entrenamiento desde los endpoints.

No cargar modelos serializados procedentes de fuentes desconocidas.

7. GitHub y colaboración

Trabajar sobre ramas específicas para cambios relevantes.

Mantener commits descriptivos.

No subir datos clínicos identificables, credenciales, archivos .env ni información sensible.

Respetar .gitignore.

Documentar nuevas dependencias.

Conservar environment.yml actualizado.

No modificar archivos ajenos a la tarea sin una justificación técnica.

No realizar commits o push automáticamente sin autorización.

8. Pruebas y calidad

Utilizar pytest para pruebas automatizadas.

Comprobar que los cambios no afecten otros componentes.

Evitar pruebas que utilicen información clínica sensible.

Utilizar datos artificiales para pruebas funcionales cuando corresponda.

No confundir resultados obtenidos con datos artificiales con evidencia de desempeño clínico.

Informar qué pruebas se ejecutaron y sus resultados.

9. Forma de trabajo con Codex

Antes de implementar una tarea:

Revisar el código y la documentación existentes.

Identificar los archivos afectados.

Explicar brevemente el enfoque técnico.

Implementar únicamente el alcance solicitado.

Ejecutar las pruebas pertinentes.

Resumir los cambios y cualquier limitación identificada.

Si una decisión afecta la metodología de investigación, el etiquetado clínico, las variables predictoras, las métricas de selección o el comportamiento médico de la solución, explicar sus implicaciones antes de implementarla.

No inventar requisitos que no estén definidos en la documentación.

Responder en español, utilizando un lenguaje técnico claro y directo.