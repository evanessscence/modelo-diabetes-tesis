"""Lectura y validación de filas artificiales; no son evidencia clínica."""

from __future__ import annotations

import csv
from pathlib import Path

import pytest

from src.data_loader import read_csv, validate_data
from src.dataset_config import V4


def base_row(**changes: str) -> dict[str, str]:
    row = {column: "1" for column in V4.source_columns}
    row.update(sexo="F", clasificacion="BR", ptog_2h_mg_dl="")
    row.update(changes)
    return row


def write_source(root: Path, columns: tuple[str, ...], rows: list[dict[str, str]]) -> Path:
    path = root / V4.source_path
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=columns, delimiter=";", extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    return path


def test_read_preserves_labels_values_and_missing_ptog(tmp_path: Path) -> None:
    rows = [base_row(), base_row(seqn="2", clasificacion="AR")]
    path = write_source(tmp_path, V4.source_columns, rows)
    before = path.read_bytes()
    loaded = read_csv(tmp_path, V4.source_path, V4.source_columns)
    validate_data(loaded)
    assert loaded == rows
    assert path.read_bytes() == before


def test_read_rejects_missing_file_or_columns(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        read_csv(tmp_path, V4.source_path, V4.source_columns)
    columns = tuple(column for column in V4.source_columns if column != "sexo")
    write_source(tmp_path, columns, [base_row()])
    with pytest.raises(ValueError, match="Columnas inesperadas"):
        read_csv(tmp_path, V4.source_path, V4.source_columns)


@pytest.mark.parametrize("content, message", [
    ("a;a\n1;2\n", "Columnas inesperadas"),
    ("a;b\n", "no contiene registros"),
    ("a;b\n1\n", "cantidad incorrecta"),
    ("a;b\n1;2;3\n", "cantidad incorrecta"),
])
def test_read_rejects_duplicate_headers_empty_or_malformed_rows(
    tmp_path: Path, content: str, message: str
) -> None:
    path = tmp_path / "test.csv"
    path.write_text(content, encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        read_csv(tmp_path, Path("test.csv"), ("a", "b"))


@pytest.mark.parametrize("changes, message", [
    ({"clasificacion": "OTRA"}, "Categoría"),
    ({"edad_anios": "cuarenta"}, "no numérico"),
    ({"edad_anios": "40.5"}, "entero"),
    ({"seqn": ""}, "Identificador vacío"),
    ({"seqn": "1.5"}, "entero"),
    ({"sexo": "X"}, "sexo inesperado"),
    ({"ptog_2h_mg_dl": "inf"}, "no finito"),
    ({"hdl_mg_dl": "NaN"}, "no finito"),
])
def test_rejects_invalid_values(changes: dict[str, str], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        validate_data([base_row(**changes)])
