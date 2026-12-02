# Entrenamiento y evaluación v4

El experimento utiliza 9 876 registros NHANES con etiqueta existente `clasificacion`: BR 4 002, MR 3 362 y AR 2 512. La auditoría del origen y las versiones anteriores permanecen en el commit `5325cc9`. La selección por casos completos puede introducir sesgo.

## Variables y partición

Glucemia y HbA1c definen la etiqueta y se excluyen del modelo. Los ocho predictores son edad, sexo, PTOG, insulina y cuatro lípidos; `seqn` solo permite trazabilidad. Solo PTOG tiene faltantes (6 216 registros). La etiqueta se toma del archivo, sin regenerarla. La regla inferida de glucemia/HbA1c debe contrastarse con la definición metodológica oficial; no se presenta como una escala clínica validada.

Partición estratificada 80/20, semilla 42: 7 900 filas de entrenamiento y 1 976 de prueba. Los tres algoritmos usan las mismas particiones y cinco pliegues. No cruzar datos de versiones anteriores: 1 237 filas de prueba v4 estuvieron en entrenamiento v3.

La preparación ajusta mediana, indicador de faltantes, estandarización y codificación de sexo dentro de los pipelines. SVM envuelve el pipeline completo en calibración sigmoide con tres pliegues internos, evitando ajustar el preprocesamiento con los datos del pliegue de calibración.

## Configuraciones y resultados conservados

Las rejillas están en los scripts independientes de entrenamiento. La búsqueda utiliza F1 macro. Parámetros ganadores:

| Modelo | Parámetros |
|---|---|
| KNN | 15 vecinos, ponderación uniforme, distancia Manhattan |
| SVM | RBF, gamma scale, C=1, class_weight balanced |
| Random Forest | 100 árboles, profundidad sin límite, min_samples_split=2, min_samples_leaf=4, balanced_subsample |

| Métrica de validación | KNN | SVM | Random Forest |
|---|---:|---:|---:|
| Exactitud | 0,52595 | 0,55608 | 0,54266 |
| F1 macro | 0,51000 | 0,54301 | 0,53285 |
| AUC OvR macro | 0,70405 | 0,72957 | 0,72580 |
| Brier multiclase | 0,575723 | 0,564364 | 0,554108 |

Las ocho métricas y matrices completas se conservan en [MODEL_EVALUATION_OUTPUT_V4.txt](MODEL_EVALUATION_OUTPUT_V4.txt) y `results/metrics/`. Brier es la media de la suma de errores cuadrados de las tres probabilidades (rango 0–2). Los mismos pliegues sirven para búsqueda y predicciones fuera de pliegue, por lo que las métricas pueden ser optimistas. La sensibilidad MR es moderada y las diferencias entre SVM y RF no acreditan superioridad clínica.

La prueba SVM se realizó el 26 de noviembre de 2026 y se conserva íntegra en `results/metrics/svm_9ab00310_af8282e1_test*`. No se repitió para esta entrega. La decisión de integrar SVM se registró el 2 de diciembre, después de esa evaluación; no demuestra selección formal previa a consultar prueba. Ninguna métrica constituye validación clínica externa.

## Ejecución

Activar `conda activate labdiabetes`. Consultar resultados existentes:

```powershell
python -m src.compare_models --dataset v4
python -m pytest -q
```

Reproducir entrenamiento en una carpeta separada, desde la raíz del código:

```powershell
New-Item -ItemType Directory -Force experiments/data/raw
Copy-Item data/raw/v4dataset_NHANES_entrenamiento.csv experiments/data/raw/
python -m src.split_data --project-root experiments --dataset v4
python -m src.train_knn --project-root experiments --dataset v4
python -m src.evaluate_knn --project-root experiments --dataset v4
python -m src.train_svm --project-root experiments --dataset v4
python -m src.train_random_forest --project-root experiments --dataset v4
python -m src.compare_models --project-root experiments --dataset v4
```

Los identificadores incorporan el hash de implementación y cambian al depurar el código. No se sobrescriben los artefactos históricos ni se cambia automáticamente el modelo de la API. KNN separa entrenamiento y evaluación de validación; los otros scripts hacen ambos pasos.

`src.evaluate_test_svm` se conserva para trazabilidad y rechaza salidas existentes: no repetir la evaluación final. Para inferencia utilizar la API y su [contrato](API_CONTRACT.md). El registro `configs/model_registry.json` selecciona el binario original con sus hashes y evidencia.
