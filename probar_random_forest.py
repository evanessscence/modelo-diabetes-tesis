"""Prueba manualmente un candidato Random Forest entrenado en este proyecto.

Uso: ``python probar_random_forest.py`` (conjunto v4) o
``--modelo models/candidates/<archivo>.joblib``. Esta predicción de una entrada
controlada no mide desempeño ni es diagnóstico.
"""

from src.manual_prediction import main


if __name__ == "__main__":
    main("random_forest")
