"""Etiquetado v2: reglas con valores artificiales y coherencia del conjunto exportado."""

from decimal import Decimal

import pandas as pd
import pytest

from src.data_loader import (
    PROJECT_ROOT, V2_DATASET_PATH, V2_REQUIRED_COLUMNS,
    apply_ptog_rule, classify_v2_without_ptog, label_dataset_v2,
)

NORMAL = {"glucemia_ayuno_mg_dl": "90", "hba1c_porcentaje": "5.0", "insulina_ayuno_uU_ml": "8",
          "colesterol_total_mg_dl": "180", "hdl_mg_dl": "55", "ldl_mg_dl": "65", "trigliceridos_mg_dl": "100"}


def _row(**changes):
    return {"seqn": "1", "edad_anios": "40", "sexo": "F", "ptog_2h_mg_dl": ""} | NORMAL | changes


def _values(row):
    return {k: Decimal(v) for k, v in row.items() if k in NORMAL}


@pytest.mark.parametrize("changes, expected", [
    ({}, "BR"),
    ({"glucemia_ayuno_mg_dl": "100"}, "AR"), ({"glucemia_ayuno_mg_dl": "99.9"}, "BR"),
    ({"hba1c_porcentaje": "5.6"}, "AR"), ({"hba1c_porcentaje": "5.5"}, "BR"),
    ({"insulina_ayuno_uU_ml": "10"}, "BR"), ({"insulina_ayuno_uU_ml": "10.01"}, "MR"),
    ({"colesterol_total_mg_dl": "201"}, "MR"), ({"hdl_mg_dl": "49.9"}, "MR"),
    ({"ldl_mg_dl": "70"}, "BR"), ({"ldl_mg_dl": "71"}, "MR"), ({"trigliceridos_mg_dl": "151"}, "MR"),
])
def test_thresholds_unchanged(changes, expected):
    assert classify_v2_without_ptog(_values(_row(**changes))) == expected


@pytest.mark.parametrize("category", ["AR", "MR", "BR"])
@pytest.mark.parametrize("ptog, final, rule", [
    (None, None, None), (139.9, None, None), (140, "AR", "ptog_mayor_140"), (200, "AR", "ptog_mayor_140")])
def test_ptog_rule_only_raises(category, ptog, final, rule):
    assert apply_ptog_rule(category, ptog) == (final or category, rule)


def test_missing_required_excluded_and_ptog_optional():
    rows = [_row(seqn="1"), _row(seqn="2", ldl_mg_dl=""), _row(seqn="3", ptog_2h_mg_dl="150", ldl_mg_dl="90")]
    labeled, summary = label_dataset_v2(rows)
    assert [r["seqn"] for r in labeled] == ["1", "3"]
    assert summary["excluidos_por_obligatoria_faltante"] == 1
    assert (labeled[1]["etiqueta_modelo"], labeled[1]["etiqueta_con_ptog"]) == ("MR", "AR")
    assert summary["registros_que_difieren"] == 1


def test_exported_dataset_is_consistent():
    data = pd.read_csv(PROJECT_ROOT / V2_DATASET_PATH, sep=";")
    assert not data[list(V2_REQUIRED_COLUMNS)].isna().any().any()
    rebuilt = [apply_ptog_rule(m, None if pd.isna(p) else p)[0]
               for m, p in zip(data["etiqueta_modelo"], data["ptog_2h_mg_dl"])]
    assert rebuilt == data["etiqueta_con_ptog"].tolist()
    assert len(data) == 9876 and (data["etiqueta_modelo"] != data["etiqueta_con_ptog"]).sum() == 120
