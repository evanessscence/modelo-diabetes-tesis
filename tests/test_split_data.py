"""Pruebas técnicas de partición con datos artificiales, sin datos clínicos."""

from __future__ import annotations

import csv
import hashlib
from pathlib import Path

import pytest

from src.data_loader import CLASSIFIED_COLUMNS, ELIGIBLE_PATH, read_csv
from src.split_data import (
    MANIFEST_PATH,
    METADATA_PATH,
    TEST_PATH,
    TRAIN_PATH,
    create_data_split,
)


def _row(identifier: int, category: str) -> dict[str, str]:
    row = {
        "seqn": str(identifier),
        "edad_anios": "40",
        "sexo": "F",
        "glucemia_ayuno_mg_dl": "99",
        "hba1c_porcentaje": "5.5",
        "ptog_2h_mg_dl": "139",
        "insulina_ayuno_uU_ml": "10",
        "colesterol_total_mg_dl": "200",
        "hdl_mg_dl": "50",
        "ldl_mg_dl": "70",
        "trigliceridos_mg_dl": "150",
        "categoria_riesgo": category,
    }
    if category == "AR":
        row["glucemia_ayuno_mg_dl"] = "100"
    elif category == "MR":
        row["insulina_ayuno_uU_ml"] = "11"
    return row


def _write_source(root: Path, rows: list[dict[str, str]]) -> None:
    path = root / ELIGIBLE_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=CLASSIFIED_COLUMNS, delimiter=";")
        writer.writeheader()
        writer.writerows(rows)


def _sample_rows() -> list[dict[str, str]]:
    return [_row(index + 1, ("AR", "MR", "BR")[index % 3]) for index in range(30)]


def test_split_is_stratified_disjoint_and_reusable(tmp_path: Path) -> None:
    source_rows = _sample_rows()
    _write_source(tmp_path, source_rows)
    result = create_data_split(tmp_path)

    train = read_csv(tmp_path, TRAIN_PATH, CLASSIFIED_COLUMNS)
    test = read_csv(tmp_path, TEST_PATH, CLASSIFIED_COLUMNS)
    manifest = read_csv(tmp_path, MANIFEST_PATH, ("seqn", "conjunto"))
    train_ids = {row["seqn"] for row in train}
    test_ids = {row["seqn"] for row in test}
    assert len(train) == result["entrenamiento"] == 24
    assert len(test) == result["prueba"] == 6
    assert train_ids.isdisjoint(test_ids)
    assert train_ids | test_ids == {row["seqn"] for row in source_rows}
    assert [row for row in source_rows if row["seqn"] in train_ids] == train
    assert [row for row in source_rows if row["seqn"] in test_ids] == test
    assert result["conteos_clase"]["entrenamiento"] == {"AR": 8, "MR": 8, "BR": 8}
    assert result["conteos_clase"]["prueba"] == {"AR": 2, "MR": 2, "BR": 2}
    assert [row["seqn"] for row in manifest] == [row["seqn"] for row in source_rows]
    assert {row["seqn"] for row in manifest if row["conjunto"] == "entrenamiento"} == train_ids
    assert {row["seqn"] for row in manifest if row["conjunto"] == "prueba"} == test_ids
    assert (tmp_path / METADATA_PATH).exists()

    before = {path: (tmp_path / path).read_bytes() for path in (TRAIN_PATH, TEST_PATH, MANIFEST_PATH, METADATA_PATH)}
    assert create_data_split(tmp_path) == result
    assert before == {path: (tmp_path / path).read_bytes() for path in before}


def test_changed_source_needs_explicit_regeneration(tmp_path: Path) -> None:
    rows = _sample_rows()
    _write_source(tmp_path, rows)
    old = create_data_split(tmp_path)
    rows.append(_row(31, "AR"))
    _write_source(tmp_path, rows)

    with pytest.raises(ValueError, match="--regenerate"):
        create_data_split(tmp_path)
    new = create_data_split(tmp_path, regenerate=True)
    assert new["total"] == 31
    assert new["sha256_origen"] != old["sha256_origen"]
    assert new["sha256_origen"] == hashlib.sha256((tmp_path / ELIGIBLE_PATH).read_bytes()).hexdigest()


def test_rejects_duplicate_ids_and_provisional_labels(tmp_path: Path) -> None:
    rows = _sample_rows()
    rows[1]["seqn"] = "01"
    _write_source(tmp_path, rows)
    with pytest.raises(ValueError, match="seqn duplicados"):
        create_data_split(tmp_path)

    rows = _sample_rows()
    rows[0]["glucemia_ayuno_mg_dl"] = ""
    rows[0]["hba1c_porcentaje"] = ""
    rows[0]["ptog_2h_mg_dl"] = ""
    _write_source(tmp_path, rows)
    with pytest.raises(ValueError, match="inconsistentes o provisionales"):
        create_data_split(tmp_path)


def test_rejects_tampered_partition(tmp_path: Path) -> None:
    _write_source(tmp_path, _sample_rows())
    create_data_split(tmp_path)
    with (tmp_path / TRAIN_PATH).open("a", encoding="utf-8") as target:
        target.write("alterado\n")
    with pytest.raises(ValueError, match="--regenerate"):
        create_data_split(tmp_path)
