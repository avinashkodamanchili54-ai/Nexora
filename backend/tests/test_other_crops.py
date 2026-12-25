"""Leaf photos of crops other than paddy: Krishi Sakhi v4, and the two older models when its file is missing."""
import io

import numpy as np
import pytest
from PIL import Image

from app.services.ml_service import OTHER_CROPS_SURE, CropNotCoveredError, MLService


class Always:
    """Stands in for a trained model that always gives the same scores."""

    def __init__(self, classes, scores):
        self.scores = np.array([[scores.get(c, 0.001) for c in classes]], dtype="float32")

    def predict(self, photo, verbose=0):
        return self.scores


def photo():
    out = io.BytesIO()
    Image.new("RGB", (64, 64), (60, 140, 50)).save(out, "JPEG")
    return out.getvalue()


@pytest.fixture
def ask(monkeypatch):
    monkeypatch.setattr(MLService, "_load_paddy_v3", lambda self: None)
    service = MLService.__new__(MLService)
    import json
    from app.config import MODELS_DIR
    service.class_mapping = json.loads((MODELS_DIR / "class_mapping.json").read_text())
    service.eval_summary = {}

    def run(crop, lab=None, field=None):
        service.models = {}
        if lab is not None:
            service.models["plantvillage"] = Always(service.class_mapping["plantvillage"], lab)
        if field is not None:
            service.models["plantdoc"] = Always(service.class_mapping["plantdoc"], field)
        label, confidence, _ = service.predict_disease(photo(), "general", crop)
        assert service.predict_disease_top_k(photo(), "general", crop)[0] == (label, confidence)
        return label, confidence
    return run


def test_sure_only_when_both_models_agree(ask):
    label, confidence = ask("Tomato", {"Tomato___Late_blight": 1}, {"Tomato leaf late blight": 1})
    assert label == "Tomato___Late_blight" and confidence > 0.9
    label, confidence = ask("Tomato", {"Tomato___Early_blight": 1}, {"Tomato leaf late blight": 1})
    assert label == "Tomato___Late_blight" and confidence < OTHER_CROPS_SURE  # the field model leads, but not alone


def test_a_crop_only_one_model_knows_is_never_called_sure(ask):
    label, confidence = ask("Peach", {"Peach___Bacterial_spot": 1}, {"Peach leaf": 1})
    assert label == "Peach___Bacterial_spot" and confidence < OTHER_CROPS_SURE


@pytest.mark.parametrize("crop", ["Soybean", "Orange", "Squash", "Blueberry", "Raspberry", "Cotton", ""])
def test_crops_the_models_cannot_judge_are_refused(ask, crop):
    with pytest.raises(CropNotCoveredError):
        ask(crop, {"Soybean___healthy": 1}, {"Soyabean leaf": 1})


def test_every_class_name_matches_the_stored_guidance():
    import json
    from app.config import MODELS_DIR
    from app.services.ml_service import PLANTDOC_AS_PLANTVILLAGE
    names = json.loads((MODELS_DIR / "class_mapping.json").read_text())
    assert set(PLANTDOC_AS_PLANTVILLAGE) <= set(names["plantdoc"])
    assert set(PLANTDOC_AS_PLANTVILLAGE.values()) <= set(names["plantvillage"])


# --- Krishi Sakhi v4 -----------------------------------------------------------------------

class Scores:
    """Stands in for v4: the same scores for each of the four views."""
    input_shape = (None, 32, 32, 3)

    def __init__(self, classes, high):
        self.row = np.array([high.get(c, -200.0) for c in classes], dtype="float32")

    def __call__(self, views, training=False):
        assert views.shape == (4, 32, 32, 3)
        return np.tile(self.row, (4, 1))


@pytest.fixture
def v4(ask):
    import json
    from app.config import MODELS_DIR
    classes = json.loads((MODELS_DIR / "class_mapping.json").read_text())["plantvillage"]

    def run(crop, high):
        service = MLService.__new__(MLService)
        service.class_mapping, service.eval_summary = {"plantvillage": classes}, {}
        service.models = {"plant_v4": (Scores(classes, high), classes, 0.65)}
        return service.predict_disease(photo(), "general", crop)
    return run


def test_v4_answers_only_for_the_chosen_crop(v4):
    label, confidence, mode = v4("Tomato", {"Apple___Apple_scab": 50, "Tomato___Late_blight": 9, "Tomato___healthy": 1})
    assert label == "Tomato___Late_blight" and confidence > 0.95 and "krishi-sakhi-v4" in mode


def test_v4_still_answers_when_it_saw_another_crop(v4):
    """The older code told the farmer that no model was loaded."""
    label, confidence, _ = v4("Cherry", {"Peach___healthy": 300, "Cherry_(including_sour)___healthy": -150})
    assert label == "Cherry_(including_sour)___healthy" and 0 < confidence <= 1


@pytest.mark.parametrize("crop", ["Soybean", "Orange", "Squash", "Cotton", ""])
def test_v4_refuses_crops_it_cannot_judge(v4, crop):
    with pytest.raises(CropNotCoveredError):
        v4(crop, {"Soybean___healthy": 9})


def test_each_model_keeps_its_own_limit(v4):
    from app.services.photo_result import confident, is_sure
    v4_mode = lambda crop: v4(crop, {f"{crop}___Early_blight": 9})[2]  # noqa: E731
    assert confident(0.96, v4_mode("Tomato")) and not confident(0.90, v4_mode("Tomato"))
    assert not confident(1.0, v4_mode("Potato")), "potato is right too rarely on new photos"
    old = "tensorflow-mobilenetv2 (plantvillage+plantdoc) [P(Disease | Potato)]"
    assert confident(0.72, old) and not confident(0.65, old), "a stored scan keeps the limit of its own model"
    assert confident(0.61, "convnext-tiny (paddy-doctor-v3) [P(Disease | Paddy)]")
    assert not is_sure({"confidence": 0.9, "model_mode": v4_mode("Tomato"), "quality_score": 90})


def test_every_v4_disease_has_guidance():
    import json
    from app.config import MODELS_DIR
    from app.services.recommendation_service import recommendation_service
    path = MODELS_DIR / "krishi_sakhi_v4" / "class_mapping_v4.json"
    classes = json.loads(path.read_text())["plant"]
    assert [c for c in classes if recommendation_service.get_guidance(c) is None] == []
