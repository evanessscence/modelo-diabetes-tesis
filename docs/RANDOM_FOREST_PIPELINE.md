# Experimento Random Forest

Random Forest reproduce las categorías operativas `AR`, `MR` y `BR` del
proyecto. Estas categorías no constituyen un diagnóstico ni una escala clínica
validada externamente.

## Datos y preparación

`src/train_random_forest.py` comprueba la partición compartida y lee únicamente
`data/processed/dataset_NHANES_entrenamiento.csv`, el mismo archivo usado por
SVM. En la partición actual contiene 10 303 filas: 9 234 `AR`, 991 `MR` y 78
`BR`. La semilla es 42. El archivo `dataset_NHANES_prueba.csv` (2 576 filas)
permanece reservado para la evaluación posterior a la selección del algoritmo.

Se usan los mismos diez predictores y el mismo preprocesador que SVM:
imputación numérica por mediana con indicadores de valores faltantes,
estandarización, imputación de `sexo` por moda y codificación *one-hot*. La
estandarización no es necesaria para un bosque, pero reutilizarla conserva la
misma representación de entrada. Todas las transformaciones se ajustan dentro
del pipeline, en cada pliegue de entrenamiento. `seqn` y `categoria_riesgo` no
son predictores.

## Entrenamiento y evaluación

Se utiliza `RandomForestClassifier` con `random_state=42` y
`class_weight="balanced_subsample"`. La búsqueda de rejilla evalúa 16
configuraciones: `n_estimators` en `{100, 200}`, `max_depth` en `{None, 16}`,
`min_samples_split` en `{2, 8}` y `min_samples_leaf` en `{1, 4}`. Usa los mismos
cinco pliegues estratificados y la misma semilla que SVM. La configuración se
elige por F1 macro; también se registra *balanced accuracy*. El conjunto de
prueba final no interviene en la búsqueda ni en la selección.

El script genera predicciones fuera de pliegue del 80 % de entrenamiento con
los mejores hiperparámetros para registrar matriz de confusión, exactitud,
precisión, sensibilidad, especificidad, F1, ROC/AUC y Brier multiclase. Como
los parámetros se eligieron sobre ese mismo 80 %, estas métricas pueden ser
optimistas. Las probabilidades provienen directamente del bosque y no se han
calibrado; el Brier describe su error en estos datos, sin demostrar
calibración clínica.

La fuerte diferencia entre cantidades de `AR`, `MR` y `BR` exige interpretar
las métricas por clase. Además, varios predictores participan en las reglas
que generaron las etiquetas; una concordancia alta no demuestra capacidad
predictiva clínica independiente.

## Artefactos y ejecución

Desde la raíz del repositorio y con el entorno Conda `labdiabetes` activado:

```powershell
python -m src.train_random_forest
python probar_random_forest.py
python -m pytest -q
```

El entrenamiento guarda el pipeline completo en
`models/candidates/random_forest_<hash>.joblib`, su archivo de metadatos JSON y
los resultados en `results/metrics/`. El artefacto queda como **candidato**;
su creación no selecciona el algoritmo para producción ni modifica la API.
El `.joblib` está excluido de Git por `.gitignore`. Los metadatos incluyen el
SHA-256 del artefacto, que el script manual verifica antes de cargarlo.

`probar_random_forest.py` solicita los diez predictores de una sola entrada
controlada e imprime la categoría estimada. Si existe más de un candidato,
requiere elegir uno con
`--modelo models/candidates/<archivo>.joblib`. Solo carga archivos del directorio
local de candidatos. Esta prueba manual verifica la inferencia, pero no mide
el desempeño del modelo.
