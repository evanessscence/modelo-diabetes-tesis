"""Permite probar manualmente un candidato SVM guardado.

Uso: ``python probar_svm.py`` (conjunto v4) o ``--modelo models/candidates/<archivo>.joblib``.
Solo carga candidatos cuyo SHA-256 esté registrado en sus metadatos.
"""

from src.manual_prediction import main


if __name__ == "__main__":
    main("svm")
