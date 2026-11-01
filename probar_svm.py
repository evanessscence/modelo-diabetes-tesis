import joblib
import pandas as pd

from src.data_loader import PREDICTOR_COLUMNS
from src.preprocessing import select_predictors

print(f"MODELO SVM")
registro = {}
for nombre in PREDICTOR_COLUMNS:
    texto = input(f"{nombre}: ").strip()
    if nombre == "sexo":
        valor = texto.upper()
        if valor not in {"F", "M"}:
            raise ValueError("sexo debe ser F o M")
    elif nombre == "edad_anios":
        valor = int(texto)
    else:
        valor = float(texto)
    registro[nombre] = valor

modelo = joblib.load("models/candidates/svm_38672661_39a30127.joblib")
entrada = select_predictors(pd.DataFrame([registro]))
categoria = modelo.predict(entrada)[0]

print(f"Categoría operativa estimada: {categoria}")