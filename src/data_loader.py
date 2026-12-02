"""Lectura y validación del conjunto NHANES v4, sin generar etiquetas.

La clasificación se conserva tal como figura en el archivo de origen.
Este módulo no entrena modelos ni aplica reglas clínicas.
"""

from __future__ import annotations

import csv
from decimal import Decimal, InvalidOperation
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
GLYCEMIC_COLUMNS = (
    "glucemia_ayuno_mg_dl",
    "hba1c_porcentaje",
    "ptog_2h_mg_dl",
)
METABOLIC_COLUMNS = (
    "insulina_ayuno_uU_ml",
    "colesterol_total_mg_dl",
    "hdl_mg_dl",
    "ldl_mg_dl",
    "trigliceridos_mg_dl",
)
LAB_COLUMNS = GLYCEMIC_COLUMNS + METABOLIC_COLUMNS
PREDICTOR_COLUMNS = ("edad_anios", "sexo") + LAB_COLUMNS
RAW_COLUMNS = ("seqn",) + PREDICTOR_COLUMNS
CATEGORIES = ("AR", "MR", "BR")
INTEGER_COLUMNS = ("seqn", "edad_anios")
NUMERIC_COLUMNS = INTEGER_COLUMNS + LAB_COLUMNS


def read_csv(
    project_root: Path,
    relative_path: Path,
    columns: tuple[str, ...],
) -> list[dict[str, str]]:
    """Lee un CSV UTF-8 separado por punto y coma y valida sus columnas."""

    path = project_root / relative_path
    if not path.is_file():
        raise FileNotFoundError(f"No existe el archivo: {path}")
    with path.open("r", encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source, delimiter=";")
        actual = reader.fieldnames
        valid_columns = (
            actual is not None
            and len(actual) == len(set(actual))
            and set(actual) == set(columns)
        )
        if not valid_columns:
            raise ValueError(f"Columnas inesperadas en {path}: {actual}; se requieren {columns}")
        rows = list(reader)
    if not rows:
        raise ValueError(f"El archivo no contiene registros: {path}")
    if any(None in row or any(value is None for value in row.values()) for row in rows):
        raise ValueError(f"Hay filas con una cantidad incorrecta de campos en {path}")
    return rows


def _number(value: str, column: str, row_number: int) -> Decimal | None:
    """Convierte números decimales y rechaza valores no finitos."""

    if not value.strip():
        return None
    try:
        number = Decimal(value.strip())
    except InvalidOperation as error:
        raise ValueError(f"Valor no numérico en {column}, fila {row_number}") from error
    if not number.is_finite():
        raise ValueError(f"Valor no finito en {column}, fila {row_number}")
    return number


def validate_data(
    rows: list[dict[str, str]],
    *,
    target_column: str = "clasificacion",
) -> None:
    """Valida tipos, identificadores, sexo y etiquetas sin alterar las filas."""

    for row_number, row in enumerate(rows, start=2):
        for column in NUMERIC_COLUMNS:
            number = _number(row[column], column, row_number)
            if column == "seqn" and number is None:
                raise ValueError(f"Identificador vacío en fila {row_number}")
            if number is not None and column in INTEGER_COLUMNS and number != number.to_integral_value():
                raise ValueError(f"Se requiere un entero en {column}, fila {row_number}")
        if row["sexo"].strip() not in {"F", "M"}:
            raise ValueError(f"Valor de sexo inesperado en fila {row_number}")
        if row[target_column].strip() not in CATEGORIES:
            raise ValueError(f"Categoría de riesgo inesperada en fila {row_number}")
