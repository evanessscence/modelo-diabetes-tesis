"""Pruebas técnicas de partición con datos artificiales, sin datos clínicos."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import pytest

from src.data_loader import read_csv
from src.dataset_config import V3, V4, DatasetSpec
from src.split_data import create_data_split, load_training_partition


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


def _v4_row(identifier: int, category: str) -> dict[str, str]:
    """Fila artificial v4; la etiqueta se toma tal como viene en el archivo."""

    row = _row(identifier, "BR")
    del row["categoria_riesgo"]
    row["clasificacion"] = category
    row["ptog_2h_mg_dl"] = "" if identifier % 2 else "120"
    return row


def _write_source(root: Path, rows: list[dict[str, str]], spec: DatasetSpec = V3) -> None:
    path = root / spec.source_path
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=spec.source_columns, delimiter=";")
        writer.writeheader()
        writer.writerows(rows)


def _sample_rows() -> list[dict[str, str]]:
    return [_row(index + 1, ("AR", "MR", "BR")[index % 3]) for index in range(30)]


def _v4_rows() -> list[dict[str, str]]:
    return [_v4_row(index + 1, ("AR", "MR", "BR")[index % 3]) for index in range(30)]


def test_split_is_stratified_disjoint_and_reusable(tmp_path: Path) -> None:
    source_rows = _sample_rows()
    _write_source(tmp_path, source_rows)
    result = create_data_split(tmp_path, dataset="v3")

    train = read_csv(tmp_path, V3.train_path, V3.source_columns)
    test = read_csv(tmp_path, V3.test_path, V3.source_columns)
    manifest = read_csv(tmp_path, V3.manifest_path, ("seqn", "conjunto"))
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
    assert (tmp_path / V3.metadata_path).exists()
    # El formato v1 de metadatos se conserva para verificar la partición existente.
    assert result["version"] == 1 and "conjunto_datos" not in result

    paths = (V3.train_path, V3.test_path, V3.manifest_path, V3.metadata_path)
    before = {path: (tmp_path / path).read_bytes() for path in paths}
    assert create_data_split(tmp_path, dataset="v3") == result
    assert before == {path: (tmp_path / path).read_bytes() for path in before}


def test_changed_source_needs_explicit_regeneration(tmp_path: Path) -> None:
    rows = _sample_rows()
    _write_source(tmp_path, rows)
    old = create_data_split(tmp_path, dataset="v3")
    rows.append(_row(31, "AR"))
    _write_source(tmp_path, rows)

    with pytest.raises(ValueError, match="--regenerate"):
        create_data_split(tmp_path, dataset="v3")
    new = create_data_split(tmp_path, regenerate=True, dataset="v3")
    assert new["total"] == 31
    assert new["sha256_origen"] != old["sha256_origen"]
    assert new["sha256_origen"] == hashlib.sha256((tmp_path / V3.source_path).read_bytes()).hexdigest()


def test_rejects_duplicate_ids_and_provisional_labels(tmp_path: Path) -> None:
    rows = _sample_rows()
    rows[1]["seqn"] = "01"
    _write_source(tmp_path, rows)
    with pytest.raises(ValueError, match="seqn duplicados"):
        create_data_split(tmp_path, dataset="v3")

    rows = _sample_rows()
    rows[0]["glucemia_ayuno_mg_dl"] = ""
    rows[0]["hba1c_porcentaje"] = ""
    rows[0]["ptog_2h_mg_dl"] = ""
    _write_source(tmp_path, rows)
    with pytest.raises(ValueError, match="inconsistentes o provisionales"):
        create_data_split(tmp_path, dataset="v3")


def test_rejects_tampered_partition(tmp_path: Path) -> None:
    _write_source(tmp_path, _sample_rows())
    create_data_split(tmp_path, dataset="v3")
    with (tmp_path / V3.train_path).open("a", encoding="utf-8") as target:
        target.write("alterado\n")
    with pytest.raises(ValueError, match="--regenerate"):
        create_data_split(tmp_path, dataset="v3")


def test_v4_split_is_default_stratified_and_documents_exclusions(tmp_path: Path) -> None:
    rows = _v4_rows()
    _write_source(tmp_path, rows, V4)
    result = create_data_split(tmp_path)

    train = read_csv(tmp_path, V4.train_path, V4.source_columns)
    test = read_csv(tmp_path, V4.test_path, V4.source_columns)
    assert (len(train), len(test)) == (24, 6)
    assert {row["seqn"] for row in train}.isdisjoint({row["seqn"] for row in test})
    assert result["conteos_clase"]["prueba"] == {"AR": 2, "MR": 2, "BR": 2}
    assert result["version"] == 2
    assert result["conjunto_datos"] == "v4"
    assert result["variable_objetivo"] == "clasificacion"
    assert result["variables_excluidas"] == ["glucemia_ayuno_mg_dl", "hba1c_porcentaje"]
    assert json.loads((tmp_path / V4.metadata_path).read_text(encoding="utf-8")) == result
    # La partición v3 no se crea ni se modifica al trabajar con v4.
    assert not (tmp_path / V3.train_path).exists()


def test_v4_rejects_missing_labeling_variable_or_unknown_class(tmp_path: Path) -> None:
    rows = _v4_rows()
    rows[3]["hba1c_porcentaje"] = ""
    _write_source(tmp_path, rows, V4)
    with pytest.raises(ValueError, match="variable de etiquetado hba1c_porcentaje"):
        create_data_split(tmp_path, dataset="v4")

    rows = _v4_rows()
    rows[0]["clasificacion"] = "XX"
    _write_source(tmp_path, rows, V4)
    with pytest.raises(ValueError, match="Categoría de riesgo inesperada"):
        create_data_split(tmp_path, dataset="v4")


def test_training_partition_loads_only_training_rows_without_label_variables(tmp_path: Path) -> None:
    _write_source(tmp_path, _v4_rows(), V4)
    partition = load_training_partition(tmp_path, "v4")

    assert len(partition.frame) == 24
    assert list(partition.predictors.columns) == list(V4.predictor_columns)
    assert partition.class_counts == {"AR": 8, "MR": 8, "BR": 8}
    assert partition.predictors["ptog_2h_mg_dl"].isna().any()

    with (tmp_path / V4.train_path).open("a", encoding="utf-8") as target:
        target.write("\n")
    with pytest.raises(ValueError, match="--regenerate"):
        load_training_partition(tmp_path, "v4")
