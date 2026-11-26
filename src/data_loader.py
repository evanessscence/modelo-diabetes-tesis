"""Carga y auditoría reproducible del conjunto clasificado de NHANES.

Las reglas siguientes describen la clasificación operativa del proyecto; no son
criterios de diagnóstico médico. Este módulo no entrena ni transforma modelos.
"""

from __future__ import annotations

import argparse
import csv
from collections import Counter
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_PATH = Path("data/raw/dataset_NHANES_limpio.csv")
CLASSIFIED_PATH = Path("data/processed/dataset_NHANES_clasificado.csv")
AUDIT_PATH = Path("results/metrics/auditoria_clasificacion_NHANES.csv")
ELIGIBLE_PATH = Path("data/processed/dataset_NHANES_elegible.csv")
QUALITY_PATH = Path("results/metrics/data_quality_report.csv")
SUMMARY_PATH = Path("results/metrics/classification_summary.csv")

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
CLASSIFIED_COLUMNS = RAW_COLUMNS + ("categoria_riesgo",)
AUDIT_COLUMNS = ("seqn", "categoria_riesgo", "confiabilidad_etiqueta")
CATEGORIES = ("AR", "MR", "BR")
CONFIDENCE_VALUES = ("DEFINITIVA", "PROVISIONAL")
INTEGER_COLUMNS = ("seqn", "edad_anios")
NUMERIC_COLUMNS = INTEGER_COLUMNS + LAB_COLUMNS


@dataclass(frozen=True)
class ReferenceAssessment:
    """Categoría observable y certeza derivadas de las reglas documentadas."""

    category: str
    confidence: str


def read_csv(
    project_root: Path,
    relative_path: Path,
    columns: tuple[str, ...],
    *,
    allow_extra_columns: bool = False,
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
            and (set(columns) <= set(actual) if allow_extra_columns else set(actual) == set(columns))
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
    """Convierte números decimales sin redondear los umbrales de clasificación."""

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
    classified: bool,
    target_column: str = "categoria_riesgo",
) -> None:
    """Valida tipos, identificadores, sexo y categorías sin alterar las filas.

    ``target_column`` permite validar conjuntos cuya etiqueta tiene otro
    nombre, como ``clasificacion`` en el conjunto v4.
    """

    for row_number, row in enumerate(rows, start=2):
        for column in NUMERIC_COLUMNS:
            number = _number(row[column], column, row_number)
            if column == "seqn" and number is None:
                raise ValueError(f"Identificador vacío en fila {row_number}")
            if number is not None and column in INTEGER_COLUMNS and number != number.to_integral_value():
                raise ValueError(f"Se requiere un entero en {column}, fila {row_number}")
        if row["sexo"].strip() not in {"F", "M"}:
            raise ValueError(f"Valor de sexo inesperado en fila {row_number}")
        if classified and row[target_column].strip() not in CATEGORIES:
            raise ValueError(f"Categoría de riesgo inesperada en fila {row_number}")


def assess_reference(row: dict[str, str]) -> ReferenceAssessment:
    """Aplica AR > MR > BR y distingue certeza con las pruebas disponibles."""

    values = {column: _number(row[column], column, 0) for column in LAB_COLUMNS}
    high = (
        (values["glucemia_ayuno_mg_dl"] is not None and values["glucemia_ayuno_mg_dl"] >= 100)
        or (values["hba1c_porcentaje"] is not None and values["hba1c_porcentaje"] >= Decimal("5.6"))
        or (values["ptog_2h_mg_dl"] is not None and values["ptog_2h_mg_dl"] >= 140)
    )
    if high:
        return ReferenceAssessment("AR", "DEFINITIVA")

    medium = (
        (values["insulina_ayuno_uU_ml"] is not None and values["insulina_ayuno_uU_ml"] > 10)
        or (values["colesterol_total_mg_dl"] is not None and values["colesterol_total_mg_dl"] > 200)
        or (values["hdl_mg_dl"] is not None and values["hdl_mg_dl"] < 50)
        or (values["ldl_mg_dl"] is not None and values["ldl_mg_dl"] > 70)
        or (values["trigliceridos_mg_dl"] is not None and values["trigliceridos_mg_dl"] > 150)
    )
    if medium:
        glycemic_complete = all(values[column] is not None for column in GLYCEMIC_COLUMNS)
        return ReferenceAssessment("MR", "DEFINITIVA" if glycemic_complete else "PROVISIONAL")

    all_labs_complete = all(value is not None for value in values.values())
    return ReferenceAssessment("BR", "DEFINITIVA" if all_labs_complete else "PROVISIONAL")


def count_duplicates(rows: list[dict[str, str]], columns: tuple[str, ...]) -> int:
    """Cuenta filas repetidas después de la primera, sin eliminarlas."""

    seen: set[tuple[str, ...]] = set()
    duplicates = 0
    for row in rows:
        key = tuple(row[column] for column in columns)
        if key in seen:
            duplicates += 1
        else:
            seen.add(key)
    return duplicates


def quality_rows(rows: list[dict[str, str]]) -> list[dict[str, object]]:
    """Resume disponibilidad, tipo validado y cardinalidad por columna."""

    result: list[dict[str, object]] = []
    for column in CLASSIFIED_COLUMNS:
        present = [row[column] for row in rows if row[column].strip()]
        missing = len(rows) - len(present)
        data_type = "entero" if column in INTEGER_COLUMNS else "decimal" if column in LAB_COLUMNS else "categorico"
        result.append(
            {
                "variable": column,
                "tipo_dato": data_type,
                "valores_disponibles": len(present),
                "valores_faltantes": missing,
                "porcentaje_faltantes": f"{100 * missing / len(rows):.2f}",
                "valores_unicos": len(set(present)),
            }
        )
    return result


def _index_unique(rows: list[dict[str, str]], source: str) -> dict[str, dict[str, str]]:
    result = {row["seqn"]: row for row in rows}
    if len(result) != len(rows):
        raise ValueError(f"Hay identificadores seqn duplicados en {source}; no se puede vincular con seguridad")
    return result


def _validate_source(raw: list[dict[str, str]], classified: list[dict[str, str]]) -> None:
    """Comprueba que la clasificación conserve los datos originales por seqn."""

    raw_index = _index_unique(raw, str(RAW_PATH))
    classified_index = _index_unique(classified, str(CLASSIFIED_PATH))
    if raw_index.keys() != classified_index.keys():
        raise ValueError("Los identificadores de los archivos original y clasificado no coinciden")
    for seqn, row in classified_index.items():
        if any(row[column] != raw_index[seqn][column] for column in RAW_COLUMNS):
            raise ValueError(f"Los valores originales difieren entre archivos para seqn={seqn}")


def _write_csv(path: Path, columns: tuple[str, ...], rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=columns, delimiter=";")
        writer.writeheader()
        writer.writerows(rows)


def audit_dataset(project_root: Path = PROJECT_ROOT) -> dict[str, int]:
    """Audita las reglas y exporta reportes y filas elegibles, sin tocar entradas."""

    classified = read_csv(project_root, CLASSIFIED_PATH, CLASSIFIED_COLUMNS)
    raw = read_csv(project_root, RAW_PATH, RAW_COLUMNS)
    validate_data(classified, classified=True)
    validate_data(raw, classified=False)
    _validate_source(raw, classified)

    audit_path = project_root / AUDIT_PATH
    audit_index: dict[str, dict[str, str]] | None = None
    if audit_path.is_file():
        audit_rows = read_csv(project_root, AUDIT_PATH, AUDIT_COLUMNS, allow_extra_columns=True)
        audit_index = _index_unique(audit_rows, str(AUDIT_PATH))
        if audit_index.keys() != {row["seqn"] for row in classified}:
            raise ValueError("Los identificadores del archivo de auditoría no coinciden")
        if any(row["categoria_riesgo"] not in CATEGORIES or row["confiabilidad_etiqueta"] not in CONFIDENCE_VALUES for row in audit_rows):
            raise ValueError("La auditoría contiene categorías o niveles de confianza inesperados")

    category_counts: Counter[str] = Counter()
    confidence_counts: Counter[tuple[str, str]] = Counter()
    rule_mismatches = 0
    audit_mismatches = 0
    eligible: list[dict[str, object]] = []
    for row in classified:
        assessment = assess_reference(row)
        category = row["categoria_riesgo"]
        category_counts[category] += 1
        confidence_counts[(category, assessment.confidence)] += 1
        if category != assessment.category:
            rule_mismatches += 1
        if audit_index is not None:
            audit_row = audit_index[row["seqn"]]
            if audit_row["categoria_riesgo"] != category or audit_row["confiabilidad_etiqueta"] != assessment.confidence:
                audit_mismatches += 1
        if category == assessment.category and assessment.confidence == "DEFINITIVA":
            eligible.append(dict(row))

    duplicates = count_duplicates(classified, CLASSIFIED_COLUMNS)
    identifier_duplicates = count_duplicates(classified, ("seqn",))
    summary_columns = (
        "categoria_riesgo", "total", "definitivas", "provisionales",
        "inconsistencias_reglas", "inconsistencias_auditoria",
        "registros_duplicados", "identificadores_duplicados",
    )
    summary: list[dict[str, object]] = []
    for category in CATEGORIES:
        summary.append({
            "categoria_riesgo": category,
            "total": category_counts[category],
            "definitivas": confidence_counts[(category, "DEFINITIVA")],
            "provisionales": confidence_counts[(category, "PROVISIONAL")],
            "inconsistencias_reglas": "",
            "inconsistencias_auditoria": "",
            "registros_duplicados": "",
            "identificadores_duplicados": "",
        })
    summary.append({
        "categoria_riesgo": "TOTAL",
        "total": len(classified),
        "definitivas": sum(confidence_counts[(category, "DEFINITIVA")] for category in CATEGORIES),
        "provisionales": sum(confidence_counts[(category, "PROVISIONAL")] for category in CATEGORIES),
        "inconsistencias_reglas": rule_mismatches,
        "inconsistencias_auditoria": audit_mismatches,
        "registros_duplicados": duplicates,
        "identificadores_duplicados": identifier_duplicates,
    })
    _write_csv(project_root / QUALITY_PATH,
               ("variable", "tipo_dato", "valores_disponibles", "valores_faltantes", "porcentaje_faltantes", "valores_unicos"),
               quality_rows(classified))
    _write_csv(project_root / SUMMARY_PATH, summary_columns, summary)
    if rule_mismatches or audit_mismatches:
        raise ValueError("Hay inconsistencias de clasificación; revise los reportes antes de exportar el conjunto elegible")
    _write_csv(project_root / ELIGIBLE_PATH, CLASSIFIED_COLUMNS, eligible)
    return {
        "total": len(classified),
        "definitivas": len(eligible),
        "provisionales": len(classified) - len(eligible),
        "inconsistencias_reglas": rule_mismatches,
        "inconsistencias_auditoria": audit_mismatches,
        "duplicados": duplicates,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Audita el conjunto clasificado de NHANES")
    parser.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    args = parser.parse_args()
    result = audit_dataset(args.project_root)
    for name, value in result.items():
        print(f"{name}: {value}")


if __name__ == "__main__":
    main()
