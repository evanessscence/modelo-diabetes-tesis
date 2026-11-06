# Protocolo de evaluación final de Random Forest

Estado: **ejecutado el 2026-11-06**, después de fijar la selección y recibir
autorización expresa. Las convenciones siguientes fueron fijadas antes de
consultar sus resultados. No se ampliará la búsqueda, se
ajustarán umbrales ni se calibrará el modelo con la prueba final.

## Comando utilizado en la ejecución autorizada

Desde la raíz del repositorio:

```bash
conda run -n tesis-diabetes python -B -m src.evaluate_random_forest_final
```

El script no llama entrenamiento ni separación de datos. Verifica el SHA del
pipeline y las versiones exactas originales registradas antes de deserializar.
Exige correspondencia entre selección, metadatos, hashes de entrenamiento,
prueba y manifiesto, y el origen elegible auditado (incluida la incidencia LF/CRLF
documentada). Comprueba tamaños e identificadores únicos y disjuntos. Lee solo
identificadores del entrenamiento y el conjunto de prueba para inferencia.

Exige el pipeline completo, sus diez entradas, las clases originales y los
hiperparámetros seleccionados. Ejecuta exclusivamente `predict` y
`predict_proba`: no llama `fit`, `fit_transform`, calibración ni cambio de
parámetros. Las transformaciones aprendidas son las del artefacto. La entrada
numérica se convierte mediante `select_predictors`, que no aprende estadísticas.

## Convenciones fijadas antes de evaluar

- Clases y columnas probabilísticas: orden real `AR, BR, MR`; sin conversiones.
- Matriz de confusión: filas reales, columnas predichas; incluye las tres clases.
- Soporte: número de observaciones reales de cada clase.
- Precisión TP/(TP+FP), sensibilidad TP/(TP+FN), especificidad TN/(TN+FP),
  F1=2TP/(2TP+FP+FN), todos uno contra el resto. Un denominador cero se registra
  como `null` con motivo; F1=0 cuando hay casos reales o predichos pero ningún TP.
- Exactitud: proporción de aciertos. F1 macro: media de las tres clases,
  usando cero en clases sin casos reales ni predichos (`zero_division=0`), para
  mantener comparabilidad con CV. F1 ponderado: media según soporte real.
- AUC ROC: uno contra el resto, calculado a partir de probabilidades, solo con
  positivos y negativos presentes. Macro AUC: media de las tres AUC; si alguna
  es indefinida, macro=`null`. CSV ROC omite clases no calculables; el JSON
  conserva el motivo. Umbral ROC inicial infinito se serializa vacío/`null`.
- Brier multiclase: media por fila de la **suma** de los tres errores cuadrados
  frente a etiquetas one-hot (sin dividir entre tres; rango [0,2]). También se
  guarda Brier binario OvR por clase (rango [0,1]); su suma es el multiclase.
- Confiabilidad por clase: puntos (probabilidad media, fracción positiva) en
  diez intervalos uniformes [0,.1), …, [.9,1]. Se incluyen conteos; intervalos
  vacíos tienen medias `null`. Solo se reporta curva si hay positivos y negativos.
  Son curvas descriptivas; no se entrena un calibrador ni se afirma calibración
  clínica. El CSV contiene los puntos de las curvas, sin requerir gráficos.
- Se rechazan etiquetas desconocidas, probabilidades no finitas, fuera de [0,1],
  dimensiones incorrectas o sumas por fila distintas de 1 (tolerancia 1e-6).

## Salidas y conservación

Directorio exclusivo: `results/final/random_forest_38672661_dbe8497b/`:

- `metrics.json`: métricas, motivos no calculables, fecha UTC, versiones y hashes.
- `confusion.csv`: matriz completa.
- `roc.csv`: puntos ROC OvR.
- `reliability.csv`: puntos de confiabilidad y tamaños de intervalos.

No se guardan identificadores, variables individuales ni predicciones por
participante. No se reescriben los reportes CV ni los metadatos del candidato.
El nuevo reporte identifica explícitamente `evaluado_en_prueba_final=true`.
Tras ejecutar, se conservó una copia exacta del registro de selección previo en
`selection_before_evaluation.json`, coincidente con el hash del reporte, y se
actualizó el registro vigente con fecha, rutas y hashes de evidencias.
La aprobación para producción permanece pendiente.

El evaluador rechaza un directorio de salida existente, incluso si una ejecución
anterior dejó una salida parcial. Ante un error se debe auditar su causa y
conservar los archivos antes de decidir cómo continuar; no borrar reportes para
repetir hasta obtener resultados favorables.

La prueba final describe la concordancia con etiquetas operativas de la misma
fuente. Su clase BR tiene soporte muy reducido; no equivale a validación externa
ni predicción longitudinal de diabetes. Sus resultados no podrán utilizarse para
reabrir la selección de hiperparámetros y seguir llamando al conjunto «reservado».

## Verificación funcional previa

`tests/test_random_forest_final.py` crea un pipeline y particiones exclusivamente
artificiales dentro de un directorio temporal. El entrenamiento de la fixture
sintética es ajeno al script evaluador y no produce evidencia de desempeño.
Durante la evaluación se bloquea `Pipeline.fit` para detectar cualquier reajuste.
Se prueban integridad, versiones, conservación de archivos, orden de clases,
salidas, rechazo de sobrescritura y métricas no calculables. Ninguna prueba usa
el conjunto reservado real.
