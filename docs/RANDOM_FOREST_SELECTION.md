# Selección de Random Forest para integración

Se conserva `random_forest_38672661_dbe8497b` como modelo seleccionado de la
tesis para integración posterior. **Seleccionado para integración** no significa
**aprobado para producción**. La prueba final se ejecutó el 6 de noviembre de
2026; sus evidencias se detallan al final de este documento. La decisión se registra en `configs/random_forest_selection.json` sin
reescribir los metadatos históricos del candidato ni modificar su artefacto.

## Evidencia de selección

La comparación existente (`docs/MODEL_EVALUATION_OUTPUT.txt` y los JSON de
`results/metrics/`) utiliza predicciones fuera de pliegue del mismo entrenamiento:

| Métrica | KNN | SVM | Random Forest |
|---|---:|---:|---:|
| F1 macro | 0.810522 | 0.870915 | 0.990559 |
| Sensibilidad macro | 0.820679 | 0.876736 | 0.991008 |
| AUC OvR macro | 0.958421 | 0.985391 | 0.999970 |
| Brier multiclase | 0.071962 | 0.045374 | 0.004835 |

La selección considera F1 macro, sensibilidad por clase y error probabilístico,
no solo exactitud. Random Forest alcanza sensibilidad AR=0.999675,
BR=0.974359 y MR=0.998991. La clase BR tiene únicamente 78 observaciones de
entrenamiento; estas cifras no establecen confiabilidad clínica.

La rejilla de `src/train_random_forest.py` explora 16 combinaciones de árboles
{100,200}, profundidad {None,16}, división mínima {2,8} y hoja mínima {1,4}.
Usa cinco pliegues estratificados, shuffle y semilla 42, eligiendo F1 macro.
Ganó `n_estimators=100`, `max_depth=16`, `min_samples_split=8`,
`min_samples_leaf=1`; mantiene `class_weight=balanced_subsample`,
`max_features=sqrt`, `bootstrap=True`, `criterion=gini`, `random_state=42`.
La media F1 macro de búsqueda es 0.9904869 (desviación 0.004837).
El F1 macro agregado de las predicciones OOF es 0.9905592: son cálculos distintos.

El archivo guardado es `search.best_estimator_`, reajustado sobre las 10,303
filas de entrenamiento, no sobre entrenamiento más prueba. Se conserva la
búsqueda actual: ampliar la rejilla no resuelve el optimismo por selección ni
la dependencia entre predictores y etiquetas.

## Identidad y contrato de entrada

Artefacto: `models/candidates/random_forest_38672661_dbe8497b.joblib`.
Metadatos: mismo nombre con sufijo `_metadata.json`.
SHA-256:

```text
663193953114ae241bbd3fe2d4c6ebd4251b5f6acff6466a1805147f8d9e60f5
```

Python 3.11.18, pandas 3.1.0 y scikit-learn 1.9.1 coinciden con el entrenamiento.
El entorno verificado incorpora NumPy 2.4.6, SciPy 1.17.1 y joblib 1.6.0;
estas últimas versiones no quedaron registradas en el experimento original.
El entorno local se llama `tesis-diabetes`; `environment.yml` conserva el
nombre documental `labdiabetes`.

Entradas en orden:

```text
edad_anios, sexo, glucemia_ayuno_mg_dl, hba1c_porcentaje,
ptog_2h_mg_dl, insulina_ayuno_uU_ml, colesterol_total_mg_dl,
hdl_mg_dl, ldl_mg_dl, trigliceridos_mg_dl
```

Pipeline completo: imputación numérica por mediana con indicadores de faltantes,
StandardScaler, imputación de sexo por moda y OneHotEncoder (F/M), seguido del
bosque. El preprocesamiento se ajusta dentro de cada pliegue. `seqn` y la etiqueta
no son predictores. Las particiones contienen participantes únicos y disjuntos
según `seqn`; también se comprobó la disjunción en los cinco pliegues.

Orden real de `classes_`: **AR, BR, MR**. La futura API devolverá la etiqueta
original, sin conversiones. Laravel traducirá AR/MR/BR a alto/medio/bajo.
Las columnas de `predict_proba` se asociarán mediante `model.classes_`.

## Alcance metodológico

Las reglas de `src/data_loader.py:assess_reference` asignan AR si glucemia ≥100,
HbA1c ≥5.6 o PTOG ≥140; MR si no hay AR y existe alteración de insulina/perfil
lipídico con información suficiente; BR requiere todos los indicadores normales
y disponibles. Solo las etiquetas definitivas integran el conjunto elegible.
Los ocho indicadores bioquímicos usados para etiquetar también son predictores.
Se estudia concordancia con una clasificación operativa, no incidencia futura
ni validación clínica independiente. Los indicadores de faltantes pueden recoger
patrones de disponibilidad asociados a la asignación de etiquetas.

Los hiperparámetros se eligieron sobre el mismo 80 % empleado para las métricas
OOF: no hay validación anidada y puede existir optimismo. No hay calibración
del bosque; un Brier bajo no demuestra calibración clínica. El 20 % (2,576
registros; solo 19 BR) permaneció reservado hasta la evaluación final autorizada.

## Incidencia LF/CRLF

El hash registrado del CSV elegible original CRLF es
`38672661e85f1403fa0e64017276474748b184eb5bf35d3546678e009d5654d2`.
La copia local LF tiene hash
`e1f15a5e2fe32b68eadabe2214ec37e663eb3e82d03000357e42d00958031d4c`.
Cambiar exclusivamente LF a CRLF en memoria reproduce exactamente el hash
original. Los registros no se modifican; tampoco se sobrescriben el CSV, los
metadatos históricos ni los hashes de las particiones.

El evaluador exige el hash original exacto o simultáneamente el hash LF aprobado,
ausencia de CR y reconstrucción exacta del hash CRLF. Cualquier otro contenido
se rechaza. No se desactiva integridad ni se introduce normalización general.
`create_data_split` mantiene su comprobación estricta original; no debe invocarse
para esta evaluación porque la copia LF difiere del origen registrado.

La evaluación final se rige por `docs/RANDOM_FOREST_FINAL_PROTOCOL.md`.

## Constancia de evaluación final

Ejecutada el **2026-11-06 a las 14:25:45, America/Managua**
(`2026-11-06T20:25:45.969340+00:00`), con el comando previsto y sin reajustes.
Se evaluaron 2,576 registros: AR=2,309, BR=19, MR=248. La matriz de confusión
es diagonal (2,309; 19; 248). Exactitud, precisión, sensibilidad, especificidad,
F1 y AUC OvR por clase son 1.0; F1 macro, F1 ponderado y AUC macro son 1.0.
Brier multiclase=0.003787960405544969. Todas las métricas y curvas por clase
fueron calculables; cuatro intervalos de confiabilidad vacíos conservan sus
medias sin valor. Estos resultados no establecen calibración ni utilidad clínica.

Evidencias en `results/final/random_forest_38672661_dbe8497b/`:
`metrics.json`, `confusion.csv`, `roc.csv`, `reliability.csv` y
`selection_before_evaluation.json`. Esta última copia conserva exactamente el
registro previo cuyo SHA aparece en `metrics.json`. El registro actual enlaza
las evidencias y sus hashes, con `evaluado_en_prueba_final=true` y
`aprobado_para_produccion=false`. El SHA del artefacto permanece intacto.
No se modifica la condición histórica de candidato de los metadatos originales.
