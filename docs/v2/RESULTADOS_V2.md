# Modelo v2 — etiquetado, entrenamiento, evaluación y API

La versión 1 se conserva sin cambios: sus artefactos, contrato y reportes siguen en
`models/candidates/`, `results/metrics/`, `results/final/`, `api/` y `docs/API_CONTRACT.md`.
Todo lo de v2 está separado y versionado.

## 1. Por qué existe v2: hallazgo sobre PTOG en v1

- En v1, PTOG (`ptog_2h_mg_dl`) era una de las 10 columnas del modelo. Se imputaba con la mediana (109 mg/dL) y se marcaba con un indicador de faltante.
- En el conjunto elegible de v1, todos los MR y BR tenían PTOG medida. Esto se debía a que el etiquetado exigía PTOG para dar etiqueta "definitiva" a MR o BR. Los AR, en cambio, tenían PTOG ausente en un 79 %. Por eso, "PTOG ausente" casi implicaba AR.
- En la prueba v1, el Random Forest obtuvo F1 macro = 1.0. Si se fuerza PTOG = NaN en toda la prueba, el F1 macro cae a 0.315 y el modelo clasifica los 2,576 registros como AR.
- Ejemplo con un paciente artificial claramente BR: sin PTOG, la API v1 respondía AR (0.60); con PTOG = 110, respondía BR.

Las métricas de v1 (Tablas 14 y 15 de la tesis) no deben presentarse como evidencia de desempeño.

## 2. Etiquetado v2 (`src/data_loader.py`: `label_dataset_v2`, `build_dataset_v2`)

- **Fuente:** `data/raw/dataset_NHANES_limpio.csv`, con 22,142 registros.
- **Exclusiones:** se excluyen los registros a los que les falta cualquiera de las 9 obligatorias. Son 12,266 registros y no se imputa nada.
- **Conjunto v2:** 9,876 registros, en `data/processed/v2/dataset_NHANES_v2.csv`.
- `etiqueta_modelo` es el objetivo de entrenamiento. Usa las 9 variables, sin PTOG.
- `etiqueta_con_ptog` es la clasificación completa de la especialista: además, PTOG ≥ 140 implica AR.
- Umbrales sin cambios: glucemia ≥ 100, HbA1c ≥ 5.6 y PTOG ≥ 140 dan AR; insulina > 10, CT > 200, HDL < 50, LDL > 70 y TG > 150 dan MR.

| Clase | etiqueta_modelo | etiqueta_con_ptog | con PTOG presente | con PTOG ausente |
|---|---|---|---|---|
| AR | 6,290 (63.7 %) | 6,410 (64.9 %) | 2,348 | 4,062 |
| MR | 3,331 (33.7 %) | 3,218 (32.6 %) | 1,215 | 2,003 |
| BR | 255 (2.6 %) | 248 (2.5 %) | 97 | 151 |
| Total | 9,876 | 9,876 | 3,660 | 6,216 |

La columna de presencia de PTOG se calcula sobre `etiqueta_con_ptog`.

- **Registros que difieren entre ambas etiquetas:** 120. De ellos, 113 pasan de MR a AR y 7 de BR a AR, todos por PTOG ≥ 140.
- **Coincidencia con tu conteo preliminar:** `etiqueta_con_ptog` coincide exactamente con el conteo preliminar (9,876; 6,410 / 3,218 / 248).

## 3. Partición y entrenamiento

- **Partición:** 80/20 estratificada por la combinación `etiqueta_modelo|etiqueta_con_ptog`, con semilla 2026. Es una partición nueva, independiente de la de v1.
  - Entrenamiento: 7,900 registros (AR 5,032 / MR 2,664 / BR 204).
  - Prueba: 1,976 registros (AR 1,258 / MR 667 / BR 51).
- **Preprocesamiento:** sin imputación. Se estandarizan las variables numéricas para KNN y SVM (Random Forest no se escala) y se codifica el sexo con one-hot.
- **Selección de hiperparámetros:** con `GridSearchCV`, validación cruzada estratificada de 5 pliegues (semilla 42) y criterio `f1_macro`. Solo usa la partición de entrenamiento.

| Modelo | Mejores hiperparámetros | Desbalance | F1 macro CV (media ± DE) |
|---|---|---|---|
| KNN | k = 11, Manhattan (p = 1), ponderación por distancia | **No se maneja** (KNN no admite pesos; no se remuestreó) | 0.793 ± 0.022 |
| SVM (RBF) + calibración sigmoide (cv = 3) | C = 10000, γ = 0.1 | `class_weight='balanced'` | 0.906 ± 0.018 |
| Random Forest (300 árboles) | max_depth = None, max_features = None, min_samples_leaf = 1 | `balanced_subsample` | 0.999 ± 0.002 |

Sobre la búsqueda de SVM: C = 10000 está en el borde de la rejilla, que se amplió desde C ≤ 100. La mejora fue marginal (0.897 → 0.906), dentro de la variabilidad entre pliegues.

## 4. Evaluación única en la prueba (`src/compare_models_v2.py`)

- La prueba se evaluó una sola vez y quedó registrada en `results/v2/prueba_evaluada.json`. El script se niega a reevaluarla.
- Los intervalos son IC 95 % por bootstrap percentil con 1,000 réplicas; ninguna réplica se omitió.

| Modelo | Exactitud | F1 macro [IC 95 %] | AUC macro OvR | Brier multiclase [IC 95 %] |
|---|---|---|---|---|
| KNN | 0.892 | 0.825 [0.784, 0.861] | 0.966 | 0.171 [0.159, 0.184] |
| SVM | 0.968 | 0.921 [0.888, 0.949] | 0.991 | 0.055 [0.046, 0.065] |
| Random Forest | 1.000 | 1.000 [1.000, 1.000] | 1.000 | 0.0001 |

Referencias triviales:
- Clase mayoritaria (siempre AR): F1 macro ≈ 0.26.
- Brier de las frecuencias de clase: 0.480.

**Clase BR (51 casos en prueba)**

| Modelo | Precisión | Sensibilidad | Especificidad | F1 |
|---|---|---|---|---|
| KNN | 0.838 [0.711, 0.944] | 0.608 [0.469, 0.738] | 0.997 | 0.705 [0.589, 0.805] |
| SVM | 0.927 [0.837, 1.000] | 0.745 [0.622, 0.867] | 0.998 | 0.826 [0.732, 0.903] |
| Random Forest | 1.000 | 1.000 | 1.000 | 1.000 |

Las métricas completas por clase, con IC, están en `results/v2/metricas_por_clase_prueba.csv`. Las matrices de confusión están en `results/v2/<modelo>/confusion_prueba.csv`; en las filas va la referencia y en las columnas la estimación (AR, MR, BR):

| Modelo | Matriz de confusión |
|---|---|
| KNN | [[1160, 94, 4], [94, 571, 2], [7, 13, 31]] |
| SVM | [[1235, 22, 1], [25, 640, 2], [2, 11, 38]] |
| Random Forest | [[1258, 0, 0], [0, 667, 0], [0, 0, 51]] |

**Error de calibración esperado** (10 intervalos por cuantiles; tablas en `results/v2/<modelo>/calibracion_prueba.csv`):

| Modelo | AR | MR | BR |
|---|---|---|---|
| KNN | 0.063 | 0.064 | 0.004 |
| SVM | 0.029 | 0.032 | 0.003 |
| Random Forest | 0.000 | 0.000 | 0.000 |

Con 51 casos BR, la calibración de BR es exploratoria.

**`categoria_final` frente a `etiqueta_con_ptog` en la prueba** (aplicando la regla de PTOG a la salida del modelo):

| Modelo | Concordancia |
|---|---|
| KNN | 0.898 |
| SVM | 0.970 |
| Random Forest | 1.000 |

La regla en sí es exacta: aplicada a `etiqueta_modelo`, reproduce `etiqueta_con_ptog` en los 9,876 registros (prueba automática).

### Interpretación

- **Random Forest:** reproduce exactamente la regla. Esto es esperable, porque la etiqueta es una función determinista de umbrales sobre las mismas 9 variables, y los árboles representan umbrales rectos. Ya no hay fuga de información (no hay PTOG ni imputación). El 1.0 mide fidelidad a la regla, no utilidad clínica.
- **SVM:** queda en un punto intermedio. El kernel RBF aproxima mal fronteras con forma de escalón.
- **KNN:** es el más débil, sobre todo en BR, porque no maneja el desbalance.
- **Calibración:** las probabilidades del Random Forest son casi 0/1. Su calibración "perfecta" refleja el carácter determinista de la etiqueta.
- **Selección:** ningún modelo se declara definitivo. `configs/v2/api_model.json` fija Random Forest solo como candidato provisional para las pruebas de integración. Se eligió antes de ver la prueba, por tener el mayor F1 macro en la CV.

## 5. API v2

Contrato completo en `docs/v2/API_CONTRACT_V2.md`. Pruebas en `tests/test_api_v2.py` y `tests/test_data_loader_v2.py`.

## 6. Pendiente de validar con la especialista

1. **Umbral LDL > 70 para MR.** Es el que más pesa en la escasez de BR (2.6 %). ALAD (2019) usa < 100 y MINSA usa > 130.
2. **HbA1c ≥ 5.6 % para AR,** frente al 5.7 % de la ADA (2026).
3. **Rangos provisionales de aceptación de la API.**
4. **Criterios de selección definitiva del modelo.** En particular, la meta de sensibilidad por clase y la tolerancia de calibración.
5. **Significado de AR por PTOG ≥ 140 cuando el modelo estima BR.** La API lo eleva a AR; hay que confirmar con ella cómo presentarlo en el reporte.
6. **Población de NHANES.** Todos los registros v2 vienen de la submuestra en ayunas, con TG < 400 y edad truncada en 80. La API advierte si un valor sale de esos rangos.

## 7. Reproducción

```bash
P=/opt/anaconda3/envs/tesis-diabetes/bin/python
$P -c "from src.data_loader import build_dataset_v2; build_dataset_v2()"
$P -c "from src.split_data import split_v2; split_v2()"
$P -m src.train_knn_v2 && $P -m src.train_svm_v2 && $P -m src.train_random_forest_v2
$P -m src.compare_models_v2      # una sola vez; se bloquea si ya se evaluó
$P -m pytest -q
```

Matplotlib no está instalado en el entorno `tesis-diabetes` (aunque figura en `environment.yml`), así que no se generaron las figuras PNG; las tablas CSV de ROC y calibración sí se generaron. No se instaló para evitar alterar las versiones fijadas.
