# Comparación de modelos

## Conjunto v4 (actual)

Glucemia en ayunas y HbA1c definen la etiqueta y no se usan como predictores.
Detalle metodológico: [V4_RETRAINING.md](V4_RETRAINING.md).

```powershell
python -m src.split_data --dataset v4
python -m src.train_knn --dataset v4
python -m src.evaluate_knn --dataset v4
python -m src.train_svm --dataset v4
python -m src.train_random_forest --dataset v4
python -m src.comparemodel --dataset v4 --guardar-salida docs/MODEL_EVALUATION_OUTPUT_V4.txt
```

[Salida de consola v4](MODEL_EVALUATION_OUTPUT_V4.txt)

## Conjunto v3 (anterior)

Diez predictores, incluidas las pruebas que definieron la etiqueta. Sus
candidatos y métricas ya están guardados; la comparación puede volver a
mostrarse sin reentrenar:

```powershell
python -m src.comparemodel --dataset v3
```

[Salida de consola v3](MODEL_EVALUATION_OUTPUT.txt)
