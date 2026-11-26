"""Permite probar manualmente un candidato KNN guardado.

Uso: ``python probar_knn.py`` (conjunto v4) o ``--modelo models/candidates/<archivo>.joblib``.
"""

from src.manual_prediction import main


if __name__ == "__main__":
    main("knn")
