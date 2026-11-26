# Reentrenamiento con el conjunto v4

Este experimento mide la concordancia de KNN, SVM y Random Forest con la
categoría operativa `clasificacion` (`AR`, `MR`, `BR`) del archivo
`data/raw/v4dataset_NHANES_entrenamiento.csv`. No constituye validación
clínica ni diagnóstico médico.

## 1. Datos

| Aspecto | Valor |
|---|---|
| Registros | 9 876 (sin `seqn` duplicados ni filas duplicadas) |
| Variable objetivo | `clasificacion` |
| Distribución | BR 4 002 · MR 3 362 · AR 2 512 |
| Faltantes | Solo `ptog_2h_mg_dl`: 6 216 (62,9 %) |
| Sexo | F 5 267 · M 4 609 |

Los valores de las diez variables coinciden exactamente, por `seqn`, con
`data/raw/dataset_NHANES_limpio.csv`. Solo cambia la etiqueta. Las 9 876 filas
son exactamente los registros de ese archivo que tienen completas edad, sexo,
glucemia, HbA1c, insulina y los cuatro lípidos (PTOG puede faltar). Es una
selección por casos completos: 380 registros con glucemia y HbA1c quedaron
fuera por faltarles otro laboratorio. Puede introducir sesgo de selección y
debe declararse en la metodología.

### 1.1. Variables de etiquetado y predictores

Según la definición del experimento, la etiqueta se construye con **glucemia en
ayunas** y **HbA1c**. Ambas se **excluyen** de los predictores, porque
incluirlas permitiría al modelo reproducir la regla de etiquetado en lugar de
estimarla a partir de otras variables (fuga de información).

| Rol | Variables |
|---|---|
| Etiquetado (excluidas) | `glucemia_ayuno_mg_dl`, `hba1c_porcentaje` |
| Predictores (8) | `edad_anios`, `sexo`, `ptog_2h_mg_dl`, `insulina_ayuno_uU_ml`, `colesterol_total_mg_dl`, `hdl_mg_dl`, `ldl_mg_dl`, `trigliceridos_mg_dl` |
| Trazabilidad | `seqn` (no es predictor) |

La exclusión está definida en `src/dataset_config.py` (`V4`). Se verifica al
cargar el entrenamiento (`load_training_partition`) y al cargar cada modelo,
cuyos `feature_names_in_` deben coincidir exactamente con los ocho predictores.

### 1.2. Observación sobre la etiqueta

Como auditoría, se comprobó que la etiqueta del archivo se reproduce en las
9 876 filas (100 %) con esta regla jerárquica sobre glucemia (G) y HbA1c (H):

| Categoría | Condición observada |
|---|---|
| AR | G ≥ 110 mg/dL **o** H ≥ 6,0 % |
| MR | sin AR, y G ≥ 100 mg/dL **o** H ≥ 5,7 % |
| BR | G < 100 mg/dL **y** H < 5,7 % |

Esta regla se **infirió de los datos** y no se usa en el código: las etiquetas
se toman tal como vienen en el archivo. Debe contrastarse con la definición
metodológica oficial del proyecto. `docs/PROJECT_CONTEXT.md` (§4) aún describe
los criterios anteriores (v3).

## 2. Partición

`python -m src.split_data --dataset v4` crea una partición estratificada
**80 % entrenamiento / 20 % prueba** con semilla 42:

| Categoría | Entrenamiento | Prueba final |
|---|---:|---:|
| AR | 2 010 | 502 |
| MR | 2 689 | 673 |
| BR | 3 201 | 801 |
| Total | 7 900 | 1 976 |

Archivos en `data/processed/`: `v4_NHANES_entrenamiento.csv`,
`v4_NHANES_prueba.csv`, `v4_NHANES_particiones.csv` (manifiesto por `seqn`) y
`v4_NHANES_particiones_metadata.json` (semilla, conteos, predictores,
variables excluidas y hashes SHA-256). La partición v3 anterior no se modifica.

Las particiones v3 y v4 **no están anidadas**: 1 237 de las 1 976 filas de
prueba v4 estuvieron en el entrenamiento v3. Por ello, la prueba v4 solo debe
usarse con candidatos v4, y la prueba v3 solo con candidatos v3.

## 3. Entrenamiento

Se conservan sin cambios el preprocesamiento, las rejillas de hiperparámetros,
la métrica de selección (F1 macro) y los cinco pliegues estratificados de los
experimentos anteriores, para que los resultados sean comparables:

- **Preprocesamiento común** (ajustado dentro de cada pliegue): mediana con
  indicador de faltantes y estandarización para numéricas; moda y *one-hot*
  para `sexo`. En v4 solo PTOG tiene faltantes, por lo que se añade un único
  indicador.
- **KNN**: `n_neighbors` ∈ {3, 7, 15}, `weights` ∈ {uniform, distance},
  `metric` ∈ {euclidean, manhattan}.
- **SVM** (RBF, `gamma="scale"`): `C` ∈ {0,1; 1; 10}, `class_weight` ∈
  {None, balanced}; probabilidades calibradas (sigmoide, 3 pliegues internos).
- **Random Forest** (`class_weight="balanced_subsample"`): `n_estimators` ∈
  {100, 200}, `max_depth` ∈ {None, 16}, `min_samples_split` ∈ {2, 8},
  `min_samples_leaf` ∈ {1, 4}.

## 4. Resultados de validación

Validación cruzada estratificada (5 pliegues) sobre las 7 900 filas de
entrenamiento. El 20 % de prueba no se utilizó. Salida completa:
[MODEL_EVALUATION_OUTPUT_V4.txt](MODEL_EVALUATION_OUTPUT_V4.txt).

| Métrica | KNN | SVM | Random Forest |
|---|---:|---:|---:|
| Exactitud | 52,595 % | 55,608 % | 54,266 % |
| Precisión macro | 51,043 % | 53,902 % | 52,938 % |
| Sensibilidad macro | 51,408 % | 55,670 % | 53,842 % |
| Especificidad macro | 75,686 % | 77,657 % | 76,890 % |
| F1 macro | 51,000 % | 54,301 % | 53,285 % |
| ROC/AUC OvR macro | 70,405 % | 72,957 % | 72,580 % |
| Brier multiclase | 0,575723 | 0,564364 | 0,554108 |

El Brier multiclase es la media, por observación, de la suma de los errores
cuadráticos de las tres probabilidades (rango 0-2; menor es mejor). Como
referencia, con la misma validación, un clasificador trivial que asigna siempre
las proporciones de clase obtiene: exactitud 40,5 %, F1 macro 19,2 %, AUC 0,50 y
Brier 0,655. Los tres modelos superan esta referencia en todas las métricas.

Hiperparámetros elegidos por F1 macro:

| Modelo | Candidato | Hiperparámetros |
|---|---|---|
| KNN | `knn_9ab00310_7d98dec4` | `n_neighbors=15`, `weights=uniform`, `metric=manhattan` |
| SVM | `svm_9ab00310_af8282e1` | `C=1`, `class_weight=balanced` |
| Random Forest | `random_forest_9ab00310_723376ee` | `n_estimators=100`, `max_depth=None`, `min_samples_split=2`, `min_samples_leaf=4` |

En Random Forest, `min_samples_split=2` y `=8` empatan cuando
`min_samples_leaf=4`, porque todo nodo dividido ya tiene al menos 8 muestras.
GridSearchCV toma el primero; ambos valores son equivalentes. La búsqueda de
KNN no se exporta a un CSV, a diferencia de SVM y Random Forest.

Sensibilidad por clase:

| Clase | KNN | SVM | Random Forest |
|---|---:|---:|---:|
| AR | 0,509 | 0,654 | 0,581 |
| MR | 0,342 | 0,340 | 0,374 |
| BR | 0,691 | 0,676 | 0,660 |

Observaciones:

- Los tres modelos superan claramente el azar (AUC macro 0,70-0,73), pero su
  capacidad para separar las tres categorías sin glucemia ni HbA1c es moderada.
- `MR` es la categoría más difícil (AUC OvR 0,58-0,61; sensibilidad 0,34-0,37):
  se confunde con `AR` y `BR`, lo que es coherente con que se define por
  intervalos intermedios de las variables excluidas.
- SVM obtiene el mayor F1 macro y la mayor sensibilidad para `AR`. Random
  Forest obtiene el menor Brier. Las diferencias entre SVM y Random Forest son
  pequeñas. La selección final debe aplicar los criterios definidos en la
  metodología y no solo una métrica.
- Los artefactos se generan de forma determinista: al repetir el entrenamiento
  de KNN y Random Forest se obtuvieron los mismos identificadores y archivos de
  métricas idénticos byte a byte.

Archivos por modelo en `results/metrics/`: `<id>_validation.json` (las ocho
métricas, por clase y promedios), `<id>_confusion.csv`, `<id>_roc.csv` y, para
SVM y Random Forest, `<id>_grid.csv` (resultados de la búsqueda). El pipeline
completo y sus metadatos están en `models/candidates/<id>.joblib` y
`<id>_metadata.json`.

## 5. Limitaciones e interpretación

- **Métricas de validación, no de prueba.** Son predicciones fuera de pliegue
  dentro del 80 %, con los **mismos cinco pliegues** usados para elegir los
  hiperparámetros; pueden ser optimistas. La desviación estándar del F1 macro
  entre pliegues es de 0,005 a 0,012, así que diferencias de alrededor de un
  punto (p. ej., SVM frente a Random Forest) no son concluyentes. Una
  validación cruzada anidada daría una estimación sin ese sesgo. El 20 % de
  prueba **no se ha consultado**: debe usarse una sola vez, después de
  seleccionar el algoritmo con criterios fijados de antemano.
- **No comparable con v3.** En v3 los predictores incluían las variables de
  etiquetado; por eso aquellas métricas eran cercanas al 100 %. En v4 el
  problema es genuinamente predictivo y se esperan valores menores.
- **PTOG.** Falta en el 62,9 % de los registros (62,7 % del entrenamiento,
  imputado con la mediana del pliegue más un indicador de faltante). Falta algo
  menos en BR (60,3 %) que en AR (64,8 %) y MR (64,7 %), pero el indicador
  aporta una señal despreciable: V de Cramér 0,05, AUC univariado 0,48-0,52 y la
  menor importancia en Random Forest. En importancia por permutación (caída de
  F1 macro) dominan la edad (0,088) y la insulina (0,078); le sigue PTOG
  (0,026). PTOG es una prueba glucémica (Spearman 0,46 con glucemia y 0,39 con
  HbA1c) incluida como predictor por definición del experimento. No es una fuga
  de la etiqueta, que se explica al 100 % por glucemia y HbA1c. Si la
  metodología lo requiere, puede evaluarse una variante sin PTOG.
- **Rejillas heredadas.** Se mantuvieron por comparabilidad. Si el mejor valor
  queda en el borde de la rejilla (p. ej., `n_neighbors=15` en KNN), ampliar la
  búsqueda es una decisión metodológica pendiente.
- Las probabilidades de KNN y Random Forest no están calibradas; el Brier
  describe su error en estos datos, no una calibración clínica.

## 6. Ejecución

Desde la raíz del repositorio, con el entorno **activado** (en Windows, la
calibración de SVM falla con `0xc06d007f` si se invoca `python.exe` del entorno
sin activarlo, porque no se resuelven sus DLL):

```powershell
conda activate labdiabetes
python -m src.split_data --dataset v4
python -m src.train_knn --dataset v4
python -m src.evaluate_knn --dataset v4
python -m src.train_svm --dataset v4
python -m src.train_random_forest --dataset v4
python -m src.comparemodel --dataset v4 --guardar-salida docs/MODEL_EVALUATION_OUTPUT_V4.txt
python -m pytest -q
```

`--dataset v4` es el valor por defecto. Los resultados v3 se consultan con
`python -m src.comparemodel --dataset v3`. Reentrenar v3 con el código actual
crearía candidatos nuevos (otro identificador) junto a los anteriores; los
scripts pedirían entonces `--modelo` o `--*-metadata` para elegir. Sin activar el
entorno:

```powershell
& 'C:\Users\xlust\anaconda3\Scripts\conda.exe' run --no-capture-output -n labdiabetes python -m src.train_svm
```

### Prueba manual de los modelos

```powershell
python probar_knn.py
python probar_svm.py
python probar_random_forest.py
```

Cada script localiza el único candidato v4 del algoritmo, verifica su SHA-256,
su tipo y sus predictores antes de cargarlo, y solicita los ocho predictores.
PTOG es opcional (Enter si no se realizó); se imputa con la mediana del
entrenamiento. Para elegir otro candidato: `--modelo models/candidates/<archivo>.joblib`.
Una predicción individual comprueba la inferencia, pero no mide el desempeño.
Los scripts no validan rangos clínicos (solo tipo, finitud y no negatividad);
los rangos razonables deberán definirse para la API. `probar_svm.py --dataset v3`
se rechaza porque los metadatos del SVM v3 no registran el SHA-256 del modelo.
