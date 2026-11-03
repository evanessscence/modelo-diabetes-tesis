# Partición compartida y experimento SVM

Este experimento mide concordancia con las categorías operativas `AR`, `MR` y
`BR`. No constituye validación clínica ni diagnóstico médico.

## Datos y partición

La entrada es `data/processed/dataset_NHANES_elegible.csv`, que contiene solo
etiquetas definitivas. `src/split_data.py` valida nuevamente esas etiquetas y
crea una partición estratificada del 80 % para entrenamiento y 20 % para prueba
con semilla 42. La estratificación conserva aproximadamente las proporciones de
cada categoría; no iguala las cantidades de casos entre categorías.

| Categoría | Entrenamiento | Prueba final |
|---|---:|---:|
| AR | 9 234 | 2 309 |
| MR | 991 | 248 |
| BR | 78 | 19 |
| Total | 10 303 | 2 576 |

Se generan `dataset_NHANES_entrenamiento.csv`, `dataset_NHANES_prueba.csv`,
`dataset_NHANES_particiones.csv` y `dataset_NHANES_particiones_metadata.json`
en `data/processed/`. El manifiesto conserva `seqn` y la asignación de cada
observación. Los metadatos registran semilla, conteos y hashes SHA-256. Si los
archivos existentes difieren del origen o de la configuración, el proceso se
detiene; `--regenerate` debe indicarse expresamente para reemplazarlos.

KNN y Random Forest deben leer estos mismos archivos y utilizar
`make_stratified_cv` de `src/evaluation.py` con la misma semilla y cantidad de
pliegues. `seqn` se conserva solo para trazabilidad; no es predictor.

## Preprocesamiento y SVM

Los diez predictores son edad, sexo y ocho resultados bioquímicos. Las nueve
variables numéricas se imputan por mediana, se añaden indicadores de faltantes
y se estandarizan. `sexo` se imputa por la categoría más frecuente y se codifica
con *one-hot*. Todas estas operaciones se ajustan dentro del pipeline de cada
pliegue, exclusivamente con sus filas de entrenamiento.

`src/train_svm.py` utiliza un SVM de kernel RBF con `gamma="scale"`. Evalúa
`C` en `{0.1, 1, 10}` y `class_weight` en `{None, "balanced"}` mediante cinco
pliegues estratificados. La configuración se elige por F1 macro; también se
registra *balanced accuracy*. Para ROC/AUC y Brier, las probabilidades se
calibran con método sigmoide en tres pliegues internos del entrenamiento.

La disponibilidad de pruebas está asociada a la forma de construir las
etiquetas definitivas: muchos registros `AR` pueden ser definitivos aunque
falten pruebas, mientras `MR` y `BR` requieren más resultados observados.
Los indicadores de faltantes pueden ayudar al modelo a reconocer ese patrón.
Por ello, la concordancia obtenida no demuestra relaciones clínicas
independientes. La futura API deberá validar si una entrada incompleta puede
procesarse conforme a la metodología, antes de invocar el modelo.

El script genera predicciones fuera de pliegue para informar matriz de
confusión, exactitud, precisión, sensibilidad, especificidad, F1, ROC/AUC y
Brier multiclase. Como los hiperparámetros se eligieron con el mismo 80 %, estas
métricas pueden ser optimistas. El 20 % de prueba final **no se consulta** en
esta etapa y solo debe usarse tras comparar y seleccionar el algoritmo conforme
a criterios fijados previamente.

Los resultados agregados se guardan en `results/metrics/` con un identificador
de experimento que incluye hashes del origen, el entrenamiento y el código.
El pipeline completo y sus metadatos se guardan en
`models/candidates/`; los archivos `.joblib` permanecen fuera de Git.

## Ejecución

Desde la raíz del repositorio, con el entorno `labdiabetes` activado:

```powershell
python -m src.split_data
python -m src.train_svm
python -m pytest -q
```

Si `conda` no está en `PATH` en Windows, se puede usar directamente:

```powershell
& 'C:\Users\xlust\anaconda3\Scripts\conda.exe' run --no-capture-output -n labdiabetes python -m src.train_svm
```

El archivo `dataset_NHANES_prueba.csv` debe permanecer reservado hasta la
evaluación final del modelo seleccionado.
