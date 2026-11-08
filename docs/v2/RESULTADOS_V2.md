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

### 3.1 Rejilla ampliada de SVM (solo CV; `src/explore_svm_grid_v2.py`)

- **Rejilla:** C ∈ {0.1 … 1e5} × γ ∈ {scale, 0.01, 0.1, 0.3, 1}, 35 combinaciones.
- **Alcance:** solo validación cruzada en entrenamiento. No se guardó ni reemplazó artefacto y no se leyó la prueba.
- **Resultados:** en `results/v2/svm_rejilla_ampliada/`.

| | C | γ | F1 macro CV |
|---|---|---|---|
| Artefacto evaluado en prueba | 10000 | 0.1 | 0.906 ± 0.018 |
| Mejor de la rejilla ampliada | 1e5 | 0.01 | 0.922 ± 0.013 |

- **El óptimo sigue en el borde:** queda en una esquina de la rejilla (C máximo y γ mínimo) y sigue desplazándose al ampliarla.
- **Lectura:** el SVM tiende a un régimen de margen duro y casi lineal para aproximar los umbrales en escalón de la regla, es decir, no hay un óptimo estable.
- **Tamaño de la mejora:** +0.016, apenas mayor que una desviación estándar entre pliegues (0.013). La exactitud balanceada no mejora (0.933 frente a 0.934 con C = 1e4 y γ = 0.01).
- **Decisión:** se documenta como limitación del SVM con esta etiqueta. **No se reevaluó la prueba**, y el artefacto `svm_v2.joblib` y sus métricas de prueba (sección 4) se conservan.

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
- **Selección:** el equipo seleccionó Random Forest (`DECISIONES_V2.md`, sección 4). Se fijó en `configs/v2/api_model.json` antes de ver la prueba, por tener el mayor F1 macro en la CV. SVM queda como alternativa documentada.

## 5. API v2

- **Contrato:** `docs/v2/API_CONTRACT_V2.md`.
- **Decisiones y piso de seguridad clínico:** `docs/v2/DECISIONES_V2.md`.
- **Pruebas automáticas:** `tests/test_api_v2.py`, `tests/test_safety_floor_v2.py` y `tests/test_data_loader_v2.py`.
- **Pruebas de punta a punta:** `docs/v2/PRUEBAS_E2E_V2.md`.
- **Validación externa:** `docs/v2/VALIDACION_EXTERNA_V2.md` (resumen en la sección 11).

## 6. Decisiones (antes pendientes con la especialista)

No hubo reunión con la especialista. El equipo cerró las decisiones con fundamento en ADA 2026 y en los criterios de la especialista; ver `DECISIONES_V2.md`.

| Tema | Decisión |
|---|---|
| Umbrales | Se mantienen (LDL > 70, HbA1c ≥ 5.6, etc.). |
| Interpretación B y PTOG ≥ 140 → AR | Se mantienen. |
| Presentación | `categoria_final` con su motivo; `categoria_modelo` como dato secundario. |
| Límites de la API | Límites técnicos de plausibilidad. |
| Modelo | Random Forest, con el piso de seguridad clínico. |
| Insulina | Obligatoria. |
| Autenticación | Fuera del alcance. |

Sigue como limitación: la población de NHANES es la submuestra en ayunas, con TG < 400 y edad truncada en 80. La API advierte si un valor sale de esos rangos.

## 7. Reproducción

```bash
P=/opt/anaconda3/envs/tesis-diabetes/bin/python
$P -c "from src.data_loader import build_dataset_v2; build_dataset_v2()"
$P -c "from src.split_data import split_v2; split_v2()"
$P -m src.train_knn_v2 && $P -m src.train_svm_v2 && $P -m src.train_random_forest_v2
$P -m src.compare_models_v2      # una sola vez; se bloquea si ya se evaluó
$P -m pytest -q
```

## 8. Figuras (`scripts/generar_figuras_v2.py`)

- **Script independiente:** solo usa pandas, numpy y matplotlib, y no importa `src/` ni carga modelos. Sirve para Colab o Jupyter, fuera del entorno de la API (`tesis-diabetes` no tiene matplotlib y no se instaló, para no alterar las versiones fijadas).
- **Entrada:** los CSV de `results/v2/<modelo>/`.
- **Salidas:**
  - `results/v2/figuras/`: `matrices_confusion.png`, `roc_AR.png`, `roc_MR.png`, `roc_BR.png`, `roc_todas.png` y `calibracion.png`.
  - `results/v2/complementario/figuras/`: las mismas figuras, para el análisis exploratorio.

```bash
python scripts/generar_figuras_v2.py --resultados results/v2
python scripts/generar_figuras_v2.py --resultados results/v2/complementario --sufijo "(exploratorio, 7 variables sin glucemia ni HbA1c)"
```

**Limitación de la calibración de BR.** Casi todos los scores de BR están cerca de 0, así que los intervalos por cuantiles colapsan y la curva de BR tiene pocos puntos. Es exploratoria.
- **Modelos principales:** no se guardaron los scores por observación, y rehacer la curva con otros intervalos exigiría volver a predecir sobre la prueba. No se hizo.
- **Análisis complementario:** sí guarda `scores_prueba.csv`, con `seqn`, referencia, estimada y los scores, sin variables clínicas.

## 9. Análisis complementario 4.8.3 — EXPLORATORIO (`src/complementary_v2.py`)

**No es un modelo para la API.** Los metadatos lo marcan como `apto_para_api: false` y la API v2 rechaza cargarlo.

- **Variables (7):** edad, sexo, insulina, colesterol total, HDL, LDL y triglicéridos. **Sin glucemia ni HbA1c.**
- **Objetivo:** `etiqueta_modelo`, con la misma partición v2.
- **Procedimiento:** mismas rejillas que los modelos principales y CV de 5 pliegues solo en entrenamiento.
- **Evaluación en prueba:** una sola vez, registrada en `results/v2/complementario/prueba_evaluada.json`.

| Modelo | Hiperparámetros | F1 macro CV | F1 macro prueba [IC 95 %] | AUC macro [IC 95 %] | Exactitud | Brier [IC 95 %] |
|---|---|---|---|---|---|---|
| KNN (sin manejo del desbalance) | k = 15, Manhattan, distancia | 0.636 | 0.642 [0.594, 0.687] | 0.830 [0.811, 0.847] | 0.722 | 0.382 [0.363, 0.402] |
| SVM | C = 100, γ = 0.1, balanced | 0.683 | 0.707 [0.670, 0.741] | 0.847 [0.832, 0.861] | 0.734 | 0.377 [0.362, 0.392] |
| Random Forest | prof. 16, sqrt, hoja 3, balanced_subsample | 0.714 | 0.734 [0.699, 0.764] | 0.860 [0.845, 0.873] | 0.744 | 0.361 [0.344, 0.378] |

Referencias triviales sobre la misma prueba:
- Clase mayoritaria: F1 macro 0.259.
- Frecuencias de clase: Brier 0.480.

**Métricas por clase en prueba, con IC 95 % por bootstrap**

| Clase | Modelo | Precisión | Sensibilidad | Especificidad | F1 | AUC OvR |
|---|---|---|---|---|---|---|
| AR (1,258) | KNN | 0.759 [0.737, 0.780] | 0.839 [0.818, 0.859] | 0.532 [0.496, 0.570] | 0.797 [0.781, 0.813] | 0.760 [0.737, 0.784] |
| | SVM | 0.814 [0.793, 0.834] | 0.766 [0.742, 0.789] | 0.694 [0.659, 0.725] | 0.789 [0.770, 0.807] | 0.772 [0.748, 0.793] |
| | RF | 0.807 [0.784, 0.828] | 0.788 [0.763, 0.812] | 0.670 [0.634, 0.703] | 0.797 [0.780, 0.813] | 0.787 [0.764, 0.808] |
| MR (667) | KNN | 0.632 [0.591, 0.670] | 0.520 [0.482, 0.558] | 0.846 [0.825, 0.864] | 0.571 [0.537, 0.604] | 0.761 [0.736, 0.783] |
| | SVM | 0.614 [0.579, 0.649] | 0.670 [0.635, 0.704] | 0.785 [0.763, 0.808] | 0.641 [0.611, 0.669] | 0.778 [0.754, 0.800] |
| | RF | 0.640 [0.605, 0.677] | 0.651 [0.613, 0.684] | 0.814 [0.792, 0.837] | 0.645 [0.616, 0.674] | 0.796 [0.775, 0.817] |
| BR (51) | KNN | 0.686 [0.531, 0.839] | 0.471 [0.333, 0.614] | 0.994 [0.991, 0.997] | 0.558 [0.424, 0.680] | 0.970 [0.940, 0.992] |
| | SVM | 0.615 [0.492, 0.733] | 0.784 [0.672, 0.891] | 0.987 [0.982, 0.992] | 0.690 [0.587, 0.781] | 0.992 [0.988, 0.996] |
| | RF | 0.657 [0.544, 0.760] | 0.902 [0.811, 0.978] | 0.988 [0.982, 0.992] | 0.760 [0.667, 0.838] | 0.995 [0.992, 0.997] |

**Matrices de confusión** (filas = referencia, columnas = estimación, en orden AR, MR, BR):

| Modelo | Matriz de confusión |
|---|---|
| KNN | [[1056, 193, 9], [318, 347, 2], [18, 9, 24]] |
| SVM | [[963, 276, 19], [214, 447, 6], [6, 5, 40]] |
| RF | [[991, 244, 23], [232, 434, 1], [5, 0, 46]] |

**Interpretación (exploratoria)**
- **Caída del desempeño:** sin glucemia ni HbA1c, el F1 macro baja de 0.82–1.00 a 0.64–0.73. El problema deja de ser la reproducción de una regla.
- **AR frente a MR es lo difícil:** el AUC queda en ~0.76–0.80 y hay ~20 % de confusión cruzada. La insulina, los lípidos y la edad aportan información moderada sobre el estado glucémico, pero no lo sustituyen.
- **BR sigue siendo separable:** su AUC es ≥ 0.97, porque se define en gran parte por lípidos e insulina normales, que sí están disponibles.
- **Calibración:** el error de calibración esperado es de 0.04 a 0.07 en AR y MR.
- **Alcance de la conclusión:** confirma que el desempeño casi perfecto del análisis principal depende de que glucemia y HbA1c definan la etiqueta. No es evidencia de capacidad predictiva clínica.

## 10. Scores por observación de los modelos principales (`src/export_scores_v2.py`)

**No es una reevaluación.** Es la misma predicción determinista de los artefactos ya evaluados, sobre la misma partición de prueba. No se reentrenó nada ni cambió la selección provisional de la API.

**Qué se verificó antes de escribir** (resultado en `results/v2/scores_exportados.json`), para KNN, SVM y Random Forest:
1. El SHA-256 del artefacto es igual al registrado en `metricas_prueba.json`.
2. La matriz de confusión, las métricas por clase y macro, la exactitud y el Brier son idénticos a los reportados.
3. Los IC bootstrap (1,000 réplicas, semilla 42) son idénticos.
4. La tabla de calibración por cuantiles es idéntica.
5. La concordancia de `categoria_final` con `etiqueta_con_ptog` es idéntica.

Las cinco verificaciones dieron verdadero en los tres modelos. Si alguna fallara, el script no escribe archivos.

**Salidas por modelo** (`results/v2/<modelo>/`):
- `scores_prueba.csv`: contiene `seqn`, `etiqueta_modelo`, `etiqueta_con_ptog`, `estimada`, `categoria_final` y los scores AR, MR y BR. No incluye variables clínicas.
- `calibracion_uniforme_prueba.csv`: 10 intervalos de ancho fijo.

**Figura:** `results/v2/figuras/calibracion_uniforme.png` muestra la curva por clase, usando solo intervalos con ≥ 5 observaciones, y debajo el histograma de scores en escala logarítmica.
- A diferencia de la versión por cuantiles, en BR aparecen varios puntos, porque los intervalos no colapsan.
- **SVM** queda cerca de la diagonal en las tres clases, con dispersión en los intervalos intermedios, que tienen pocas observaciones.
- **KNN** subestima en scores bajos y sobreestima en altos para AR y MR.
- **Random Forest** concentra sus scores en 0 o 1, de modo que su calibración "perfecta" refleja la etiqueta determinista.
- **BR sigue siendo exploratoria:** los intervalos intermedios tienen menos de 30 observaciones.

## 11. Validación externa con Clínica Sonoimagen (resumen)

Detalle completo en `docs/v2/VALIDACION_EXTERNA_V2.md`.

- **Archivo:** se usó el oficial de la clínica, con 144 pacientes (126 AR, 12 MR y 6 BR).
- **Exclusiones:** 2 pacientes por valores imposibles o no numéricos, sin corregir datos.
- **Pacientes estimables:** de los 142 restantes, 33 tienen las 9 obligatorias (22 AR, 7 MR y 4 BR) y 109 no se pudieron estimar, sobre todo por falta de insulina.

**Dos concordancias con la clasificación de la especialista** (IC 95 % de Wilson, n = 33):

| Salida de la API | Concordancia | IC 95 % | Sensibilidad AR | Sensibilidad MR | Sensibilidad BR |
|---|---|---|---|---|---|
| `categoria_final` (con piso de seguridad) | **32/33 = 0.970** | [0.847, 0.995] | 22/22 [0.851, 1.000] | 7/7 [0.646, 1.000] | 3/4 [0.301, 0.954] |
| `categoria_modelo` (solo el modelo) | **29/33 = 0.879** | [0.727, 0.952] | 19/22 [0.667, 0.953] | 7/7 [0.646, 1.000] | 3/4 [0.301, 0.954] |

**Por qué difieren.** La diferencia (3 pacientes) se debe por completo a un criterio que el modelo no ve: la **PTOG**.
- Los 3 pacientes tienen PTOG 2 h ≥ 140 mg/dL y la especialista los clasificó AR.
- Con las 9 variables (sin PTOG), el modelo los estima MR. Es lo correcto según su objetivo de entrenamiento: `etiqueta_modelo` no incluye PTOG.
- El piso de seguridad aplica la regla `ptog_mayor_140` y los eleva a AR.
- En los otros 30 pacientes, el modelo coincide con la regla y el piso no interviene.
- La única discordancia que queda con piso (un hombre con HDL entre 40 y 50: la regla da MR y la especialista, BR) es una diferencia de criterio, compartida por la regla y el modelo, no un error del modelo.

**Limitaciones:**
- Hay pocos pacientes (33, con 4 BR) y los intervalos son amplios.
- La insulina falta en 99 de 144 pacientes.
- HDL > LDL en 48 de 89 pacientes, sin explicación.
- Ver `DECISIONES_V2.md` (sección 8) para la recomendación sobre insulina y el trabajo futuro.
