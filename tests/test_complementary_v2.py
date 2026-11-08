"""El análisis complementario excluye glucemia y HbA1c y nunca llega a la API."""

import json

import pytest

from api.v2.predictor import ModelLoadErrorV2, PredictorV2
from src.complementary_v2 import FEATURES_7, MODEL_DIR, MODULES
from src.training_v2 import PROJECT_ROOT


def test_seven_features_without_glycemic_variables():
    assert len(FEATURES_7) == 7
    assert not {"glucemia_ayuno_mg_dl", "hba1c_porcentaje", "ptog_2h_mg_dl"} & set(FEATURES_7)


def test_api_config_does_not_point_to_complementary():
    config = json.loads((PROJECT_ROOT / "configs/v2/api_model.json").read_text())
    assert "complementario" not in config["metadatos"]


@pytest.mark.parametrize("name", list(MODULES))
def test_complementary_models_flagged_and_rejected_by_api(name):
    path = PROJECT_ROOT / MODEL_DIR / f"{name}_v2_metadata.json"
    if not path.is_file():
        pytest.skip("Análisis complementario no entrenado")
    metadata = json.loads(path.read_text())
    assert metadata["analisis_exploratorio"] is True and metadata["apto_para_api"] is False
    with pytest.raises(ModelLoadErrorV2):
        PredictorV2.load(PROJECT_ROOT, path.relative_to(PROJECT_ROOT))
