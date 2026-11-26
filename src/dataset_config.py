"""Especificaciones de los conjuntos etiquetados usados en los experimentos.

Cada especificación fija el archivo de origen, la variable objetivo, los
predictores y las rutas de su partición 80/20. Centralizarlas evita que los
tres algoritmos lean columnas o particiones distintas.

- ``v3``: conjunto elegible original. Sus etiquetas se construyeron con las
  ocho pruebas bioquímicas, que también se usaron como predictores. Se conserva
  para reproducir los experimentos ya documentados.
- ``v4``: ``data/raw/v4dataset_NHANES_entrenamiento.csv``. Su etiqueta
  ``clasificacion`` se define con glucemia en ayunas y HbA1c; por ello ambas
  variables se excluyen de los predictores para evitar fuga de información.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from src.data_loader import (
    CLASSIFIED_COLUMNS,
    ELIGIBLE_PATH,
    PREDICTOR_COLUMNS,
    RAW_COLUMNS,
)


@dataclass(frozen=True)
class DatasetSpec:
    """Describe un conjunto etiquetado y los artefactos de su partición.

    ``excluded_predictors`` enumera columnas presentes en el origen que nunca
    deben ingresar al modelo, porque definen la etiqueta.
    ``optional_predictors`` enumera predictores que pueden faltar; el pipeline
    los imputa con estadísticas aprendidas solo en entrenamiento.
    ``metadata_version`` conserva el formato de metadatos de particiones ya
    generadas, para que puedan verificarse byte por byte.
    """

    name: str
    description: str
    source_path: Path
    source_columns: tuple[str, ...]
    target_column: str
    predictor_columns: tuple[str, ...]
    categorical_predictors: tuple[str, ...]
    excluded_predictors: tuple[str, ...]
    optional_predictors: tuple[str, ...]
    train_path: Path
    test_path: Path
    manifest_path: Path
    metadata_path: Path
    validate_reference_rules: bool
    metadata_version: int

    def __post_init__(self) -> None:
        predictors = set(self.predictor_columns)
        if len(predictors) != len(self.predictor_columns):
            raise ValueError(f"{self.name}: hay predictores repetidos")
        if not predictors <= set(self.source_columns):
            raise ValueError(f"{self.name}: hay predictores ausentes del origen")
        if {"seqn", self.target_column} & predictors:
            raise ValueError(f"{self.name}: el identificador o la etiqueta no pueden ser predictores")
        if predictors & set(self.excluded_predictors):
            raise ValueError(f"{self.name}: una variable de etiquetado figura como predictora")
        if not set(self.categorical_predictors) <= predictors:
            raise ValueError(f"{self.name}: hay predictores categóricos no declarados")
        if not set(self.optional_predictors) <= predictors:
            raise ValueError(f"{self.name}: hay predictores opcionales no declarados")

    @property
    def numeric_predictors(self) -> tuple[str, ...]:
        """Predictores numéricos, en el mismo orden del esquema de entrada."""

        return tuple(
            column for column in self.predictor_columns if column not in self.categorical_predictors
        )


V3 = DatasetSpec(
    name="v3",
    description="Conjunto elegible original con diez predictores",
    source_path=ELIGIBLE_PATH,
    source_columns=CLASSIFIED_COLUMNS,
    target_column="categoria_riesgo",
    predictor_columns=PREDICTOR_COLUMNS,
    categorical_predictors=("sexo",),
    excluded_predictors=(),
    optional_predictors=(),
    train_path=Path("data/processed/dataset_NHANES_entrenamiento.csv"),
    test_path=Path("data/processed/dataset_NHANES_prueba.csv"),
    manifest_path=Path("data/processed/dataset_NHANES_particiones.csv"),
    metadata_path=Path("data/processed/dataset_NHANES_particiones_metadata.json"),
    validate_reference_rules=True,
    metadata_version=1,
)

V4_LABELING_COLUMNS = ("glucemia_ayuno_mg_dl", "hba1c_porcentaje")

V4 = DatasetSpec(
    name="v4",
    description="Etiqueta por glucemia en ayunas y HbA1c; ambas excluidas como predictoras",
    source_path=Path("data/raw/v4dataset_NHANES_entrenamiento.csv"),
    source_columns=RAW_COLUMNS + ("clasificacion",),
    target_column="clasificacion",
    predictor_columns=tuple(
        column for column in PREDICTOR_COLUMNS if column not in V4_LABELING_COLUMNS
    ),
    categorical_predictors=("sexo",),
    excluded_predictors=V4_LABELING_COLUMNS,
    optional_predictors=("ptog_2h_mg_dl",),
    train_path=Path("data/processed/v4_NHANES_entrenamiento.csv"),
    test_path=Path("data/processed/v4_NHANES_prueba.csv"),
    manifest_path=Path("data/processed/v4_NHANES_particiones.csv"),
    metadata_path=Path("data/processed/v4_NHANES_particiones_metadata.json"),
    validate_reference_rules=False,
    metadata_version=2,
)

DATASETS: dict[str, DatasetSpec] = {spec.name: spec for spec in (V3, V4)}
DEFAULT_DATASET = "v4"


def get_dataset(name: str | DatasetSpec = DEFAULT_DATASET) -> DatasetSpec:
    """Devuelve la especificación solicitada o informa las opciones válidas."""

    if isinstance(name, DatasetSpec):
        return name
    try:
        return DATASETS[name]
    except KeyError as error:
        raise ValueError(
            f"Conjunto desconocido: {name}. Opciones: {', '.join(sorted(DATASETS))}"
        ) from error
