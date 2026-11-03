"""Casos mínimos artificiales para verificar carga y reglas, sin entrenar modelos."""

from __future__ import annotations

import csv
import tempfile
import unittest
from pathlib import Path

from src.data_loader import (
    AUDIT_PATH,
    CLASSIFIED_COLUMNS,
    CLASSIFIED_PATH,
    ELIGIBLE_PATH,
    QUALITY_PATH,
    RAW_COLUMNS,
    RAW_PATH,
    SUMMARY_PATH,
    assess_reference,
    audit_dataset,
    count_duplicates,
    read_csv,
    validate_data,
)


def base_row(**changes: str) -> dict[str, str]:
    """Crea un caso técnico con valores exactamente favorables en los límites."""

    row = {
        "seqn": "1",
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
        "categoria_riesgo": "BR",
    }
    row.update(changes)
    return row


def write_csv(path: Path, columns: tuple[str, ...], rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=columns, delimiter=";", extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


class DataLoaderTests(unittest.TestCase):
    def test_read_csv_and_missing_columns(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write_csv(root / CLASSIFIED_PATH, CLASSIFIED_COLUMNS, [base_row()])
            self.assertEqual(len(read_csv(root, CLASSIFIED_PATH, CLASSIFIED_COLUMNS)), 1)
            missing = tuple(column for column in CLASSIFIED_COLUMNS if column != "sexo")
            write_csv(root / CLASSIFIED_PATH, missing, [base_row()])
            with self.assertRaisesRegex(ValueError, "Columnas inesperadas"):
                read_csv(root, CLASSIFIED_PATH, CLASSIFIED_COLUMNS)
            with self.assertRaises(FileNotFoundError):
                read_csv(root, RAW_PATH, RAW_COLUMNS)

    def test_invalid_category_and_numeric_type(self) -> None:
        with self.assertRaisesRegex(ValueError, "Categoría"):
            validate_data([base_row(categoria_riesgo="OTRA")], classified=True)
        with self.assertRaisesRegex(ValueError, "no numérico"):
            validate_data([base_row(edad_anios="cuarenta")], classified=True)

    def test_priority_and_high_thresholds(self) -> None:
        self.assertEqual(assess_reference(base_row()).category, "BR")
        for column, threshold in (
            ("glucemia_ayuno_mg_dl", "100"),
            ("hba1c_porcentaje", "5.6"),
            ("ptog_2h_mg_dl", "140"),
        ):
            row = base_row(**{column: threshold, "insulina_ayuno_uU_ml": "11"})
            self.assertEqual(assess_reference(row).category, "AR")
            self.assertEqual(assess_reference(row).confidence, "DEFINITIVA")

    def test_medium_thresholds_are_strict(self) -> None:
        for column, altered in (
            ("insulina_ayuno_uU_ml", "10.1"),
            ("colesterol_total_mg_dl", "200.1"),
            ("hdl_mg_dl", "49.9"),
            ("ldl_mg_dl", "70.1"),
            ("trigliceridos_mg_dl", "150.1"),
        ):
            self.assertEqual(assess_reference(base_row(**{column: altered})).category, "MR")
        self.assertEqual(assess_reference(base_row()).category, "BR")

    def test_provisional_and_definitive_labels(self) -> None:
        mr = assess_reference(base_row(glucemia_ayuno_mg_dl="", insulina_ayuno_uU_ml="11"))
        self.assertEqual((mr.category, mr.confidence), ("MR", "PROVISIONAL"))
        br = assess_reference(base_row(insulina_ayuno_uU_ml=""))
        self.assertEqual((br.category, br.confidence), ("BR", "PROVISIONAL"))
        ar = assess_reference(base_row(glucemia_ayuno_mg_dl="100", insulina_ayuno_uU_ml=""))
        self.assertEqual((ar.category, ar.confidence), ("AR", "DEFINITIVA"))

    def test_duplicate_detection_does_not_remove_rows(self) -> None:
        rows = [base_row(), base_row(), base_row(seqn="2")]
        self.assertEqual(count_duplicates(rows, CLASSIFIED_COLUMNS), 1)
        self.assertEqual(count_duplicates(rows, ("seqn",)), 1)
        self.assertEqual(len(rows), 3)

    def test_audit_exports_only_definitive_and_preserves_inputs(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            definitive = base_row(seqn="1", glucemia_ayuno_mg_dl="100", categoria_riesgo="AR")
            provisional = base_row(seqn="2", insulina_ayuno_uU_ml="")
            classified = [definitive, provisional]
            write_csv(root / CLASSIFIED_PATH, CLASSIFIED_COLUMNS, classified)
            write_csv(root / RAW_PATH, RAW_COLUMNS, classified)
            write_csv(
                root / AUDIT_PATH,
                ("seqn", "categoria_riesgo", "confiabilidad_etiqueta", "justificacion"),
                [
                    {"seqn": "1", "categoria_riesgo": "AR", "confiabilidad_etiqueta": "DEFINITIVA"},
                    {"seqn": "2", "categoria_riesgo": "BR", "confiabilidad_etiqueta": "PROVISIONAL"},
                ],
            )
            original_bytes = (root / CLASSIFIED_PATH).read_bytes()
            raw_bytes = (root / RAW_PATH).read_bytes()
            audit_bytes = (root / AUDIT_PATH).read_bytes()

            result = audit_dataset(root)

            self.assertEqual(result["total"], 2)
            self.assertEqual(result["definitivas"], 1)
            self.assertEqual(result["provisionales"], 1)
            eligible = read_csv(root, ELIGIBLE_PATH, CLASSIFIED_COLUMNS)
            self.assertEqual([row["seqn"] for row in eligible], ["1"])
            self.assertTrue((root / QUALITY_PATH).is_file())
            self.assertTrue((root / SUMMARY_PATH).is_file())
            self.assertEqual((root / CLASSIFIED_PATH).read_bytes(), original_bytes)
            self.assertEqual((root / RAW_PATH).read_bytes(), raw_bytes)
            self.assertEqual((root / AUDIT_PATH).read_bytes(), audit_bytes)

    def test_missing_audit_uses_independent_rules(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            row = base_row()
            write_csv(root / CLASSIFIED_PATH, CLASSIFIED_COLUMNS, [row])
            write_csv(root / RAW_PATH, RAW_COLUMNS, [row])
            result = audit_dataset(root)
            self.assertEqual(result["definitivas"], 1)
            self.assertEqual(result["inconsistencias_auditoria"], 0)

    def test_inconsistent_label_blocks_eligible_export(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            row = base_row(categoria_riesgo="MR")
            write_csv(root / CLASSIFIED_PATH, CLASSIFIED_COLUMNS, [row])
            write_csv(root / RAW_PATH, RAW_COLUMNS, [row])
            with self.assertRaisesRegex(ValueError, "inconsistencias de clasificación"):
                audit_dataset(root)
            self.assertTrue((root / SUMMARY_PATH).is_file())
            self.assertFalse((root / ELIGIBLE_PATH).exists())


if __name__ == "__main__":
    unittest.main()
