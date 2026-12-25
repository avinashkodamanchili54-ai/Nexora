import io
import json
import re
from typing import Dict, List, Tuple
from PIL import Image

from app.config import MODELS_DIR, OTHER_CROPS_SURE, RESULTS_DIR
from app.data.disease_db import DISEASE_DB


class ModelUnavailableError(RuntimeError):
    """No trained model could be loaded, so no diagnosis exists for this photo.

    This used to be a "fallback" that picked a disease from the image's hash and reported
    85-98% confidence for it. That is worse than no answer: a farmer cannot tell an invented
    diagnosis from a real one, and may spray on the strength of it. When the weights are
    missing the honest output is a refusal, which is what this carries.
    """

    def __init__(self, model_key: str = "") -> None:
        self.model_key = model_key
        super().__init__(
            f"The {model_key or 'disease'} model is not loaded on this server, so this leaf "
            f"cannot be diagnosed. No diagnosis is being guessed."
        )


class CropNotCoveredError(ModelUnavailableError):
    """The models cannot tell a sick plant of this crop from a healthy one.

    Soybean, orange, squash, blueberry and raspberry each have a single class, so any photo of them
    used to come back as that class with 100% confidence.
    """

    def __init__(self, crop_name: str = "") -> None:
        RuntimeError.__init__(
            self,
            f"Leaf photos of {crop_name.strip() or 'this crop'} cannot be checked yet, so no diagnosis is given. "
            f"Please ask the assistant or your local agriculture office (KVK).",
        )
        self.model_key = "other_crops"


# PlantDoc class -> the PlantVillage name for the same thing, which the guidance is stored under.
PLANTDOC_AS_PLANTVILLAGE = {
    "Apple Scab Leaf": "Apple___Apple_scab",
    "Apple leaf": "Apple___healthy",
    "Apple rust leaf": "Apple___Cedar_apple_rust",
    "Bell_pepper leaf": "Pepper,_bell___healthy",
    "Bell_pepper leaf spot": "Pepper,_bell___Bacterial_spot",
    "Corn Gray leaf spot": "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot",
    "Corn leaf blight": "Corn_(maize)___Northern_Leaf_Blight",
    "Corn rust leaf": "Corn_(maize)___Common_rust_",
    "Potato leaf early blight": "Potato___Early_blight",
    "Potato leaf late blight": "Potato___Late_blight",
    "Tomato Early blight leaf": "Tomato___Early_blight",
    "Tomato Septoria leaf spot": "Tomato___Septoria_leaf_spot",
    "Tomato leaf": "Tomato___healthy",
    "Tomato leaf bacterial spot": "Tomato___Bacterial_spot",
    "Tomato leaf late blight": "Tomato___Late_blight",
    "Tomato leaf mosaic virus": "Tomato___Tomato_mosaic_virus",
    "Tomato leaf yellow virus": "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
    "Tomato mold leaf": "Tomato___Leaf_Mold",
    "Tomato two spotted spider mites leaf": "Tomato___Spider_mites Two-spotted_spider_mite",
    "grape leaf": "Grape___healthy",
    "grape leaf black rot": "Grape___Black_rot",
}
# PlantVillage was trained on single leaves on a plain table, PlantDoc on photos taken in the field. Chosen on
# validation photos; on 177 field test photos this got 59% right against 42% for PlantVillage alone. Both must
# agree for a high confidence, and a crop only one of them knows can never reach it.
PLANTVILLAGE_SHARE = 0.4


class MLService:
    """Leaf disease models: Paddy Doctor for rice, Krishi Sakhi v4 for other crops."""

    DEFAULT_PADDY_CLASSES = [
        "bacterial_leaf_blight",
        "bacterial_leaf_streak",
        "bacterial_panicle_blight",
        "blast",
        "brown_spot",
        "dead_heart",
        "downy_mildew",
        "hispa",
        "normal",
        "tungro",
    ]
    DEFAULT_GENERAL_CLASSES = list(DISEASE_DB.keys())

    def __init__(self) -> None:
        self.models: Dict[str, object] = {}
        self.class_mapping: Dict[str, List[str]] = {}
        self.eval_summary: Dict[str, dict] = {}
        self._load_artifacts()

    def _load_artifacts(self) -> None:
        mapping_path = MODELS_DIR / "class_mapping.json"
        if mapping_path.exists():
            try:
                self.class_mapping = json.loads(mapping_path.read_text(encoding="utf-8"))
            except Exception:
                self.class_mapping = {}

        eval_path = RESULTS_DIR / "evaluation_summary.json"
        if eval_path.exists():
            try:
                self.eval_summary = json.loads(eval_path.read_text(encoding="utf-8"))
            except Exception:
                self.eval_summary = {}

        model_files = {
            "paddy_doctor": MODELS_DIR / "paddy_doctor_model.keras",
            "plantvillage": MODELS_DIR / "plantvillage_model.keras",
            "plantdoc": MODELS_DIR / "plantdoc_model.keras",
        }
        self._load_paddy_v3()
        self._load_plant_v4()
        for key, path in model_files.items():
            newer = "paddy_v3" if key == "paddy_doctor" else "plant_v4"
            if not path.exists() or newer in self.models:
                continue
            try:
                import tensorflow as tf  # type: ignore

                self.models[key] = tf.keras.models.load_model(path)
                print(f"[MLService] Successfully loaded {key} model from {path.name}")
            except Exception as e:
                print(f"[MLService] WARNING: Could not load {key} ({e})")

        # Load New PyTorch Paddy Doctor CV Model for Dual-Ensemble
        pt_path = MODELS_DIR / "trained_paddy_doctor" / "paddy_doctor_best_cv_model.pt"
        if not pt_path.exists():
            pt_path = MODELS_DIR / "trained_models_cv" / "paddy_doctor_(10-class)_best_cv.pt"
        if pt_path.exists() and "paddy_v3" not in self.models:
            try:
                import torch  # type: ignore
                from torchvision import models as tv_models  # type: ignore

                ckpt = torch.load(pt_path, map_location="cpu")
                paddy_classes = self.class_mapping.get("paddy_doctor", self.DEFAULT_PADDY_CLASSES)
                m_pt = tv_models.mobilenet_v2(weights=None)
                m_pt.classifier[1] = torch.nn.Sequential(
                    torch.nn.Dropout(0.2),
                    torch.nn.Linear(m_pt.last_channel, len(paddy_classes)),
                )
                state = ckpt.get("model_state_dict") or ckpt.get("state_dict")
                m_pt.load_state_dict(state)
                m_pt.eval()
                self.models["paddy_doctor_pt"] = m_pt
                print(f"[MLService] Successfully loaded PyTorch Paddy Doctor CV model from {pt_path.name}")
            except Exception as e:
                print(f"[MLService] WARNING: Could not load PyTorch Paddy Doctor CV model ({e})")

    def _load_plant_v4(self) -> None:
        """The best model for other crops. Without its file (it is too big for GitHub), the two older ones are used."""
        folder = MODELS_DIR / "krishi_sakhi_v4"
        path = folder / "plant_ConvNeXtTiny.keras"
        if not path.exists():
            return
        try:
            import keras  # type: ignore

            classes = json.loads((folder / "class_mapping_v4.json").read_text(encoding="utf-8"))["plant"]
            report = json.loads((folder / "plant_report.json").read_text(encoding="utf-8"))
            model = keras.models.load_model(path, compile=False)
            if model.output_shape[-1] != len(classes):
                raise ValueError("the class list does not fit the model")
            scores = keras.Model(model.input, model.layers[-1].input)   # before the last softmax
            self.models["plant_v4"] = (scores, classes, report["runs"]["ConvNeXtTiny"]["eval"]["temperature"])
            print(f"[MLService] Successfully loaded {path.name}")
        except Exception as e:
            print(f"[MLService] WARNING: Could not load the newest model for other crops ({e})")

    def _plant_v4_probabilities(self, img: Image.Image, wanted: List[str]) -> Dict[str, float]:
        """How likely each wanted class is, scored as in training/krishi_sakhi_v4.py: the photo, its mirror
        image, and a slightly closer view of both, averaged."""
        import numpy as np  # type: ignore

        model, classes, temperature = self.models["plant_v4"]
        size = model.input_shape[1]
        edge = int(size * 0.08)
        whole = np.asarray(img.resize((size, size), Image.BICUBIC), dtype="float32")
        inner = whole[edge:size - edge, edge:size - edge]
        closer = np.stack([np.asarray(Image.fromarray(inner[..., c]).resize((size, size), Image.BILINEAR)) for c in range(3)], -1)
        views = np.stack([whole, whole[:, ::-1], closer, closer[:, ::-1]])
        scores = np.asarray(model(views, training=False)).mean(0) / temperature
        mine = scores[[classes.index(name) for name in wanted]]
        mine = np.exp(mine - mine.max())
        return dict(zip(wanted, (mine / mine.sum()).tolist()))

    def _load_paddy_v3(self) -> None:
        """The best paddy model. Without its file (it is too big for GitHub), the two older ones are used."""
        path = MODELS_DIR / "paddy_doctor_v3" / "outputs" / "paddy_doctor_v3" / "paddy_doctor_v3_best.pt"
        if not path.exists():
            return
        try:
            import torch  # type: ignore
            from torch import nn
            from torchvision import models as tv_models  # type: ignore

            saved = torch.load(path, map_location="cpu", weights_only=True)
            base = tv_models.convnext_tiny(weights=None)
            state = saved["model_state_dict"]
            # The same layers as in training/train_paddy_doctor_v3.py, under the names it saved them with.
            model = nn.Module()
            model.extractor = nn.Module()
            model.extractor.features = base.features
            model.extractor.norm_flatten = nn.Sequential(base.classifier[0], base.classifier[1])
            model.head = nn.Sequential(
                nn.Linear(768, 512), nn.BatchNorm1d(512), nn.GELU(), nn.Dropout(0.3),
                nn.Linear(512, 256), nn.BatchNorm1d(256), nn.GELU(), nn.Dropout(0.2),
                nn.Linear(256, len(saved["classes"])),
            )
            model.load_state_dict(state)
            model.eval()
            self.models["paddy_v3"] = (model, saved["classes"], saved["img_size"])
            print(f"[MLService] Successfully loaded {path.name}")
        except Exception as e:
            print(f"[MLService] WARNING: Could not load the newest paddy model ({e})")

    def _paddy_v3_probabilities(self, img: Image.Image, wanted: List[str]) -> List[float]:
        import torch  # type: ignore
        from torchvision import transforms as tv_transforms  # type: ignore

        model, classes, size = self.models["paddy_v3"]
        prepare = tv_transforms.Compose([
            tv_transforms.Resize((size, size)),
            tv_transforms.ToTensor(),
            tv_transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])
        with torch.no_grad():
            seen = model.extractor.features(prepare(img).unsqueeze(0)).mean((2, 3), keepdim=True)
            found = torch.softmax(model.head(model.extractor.norm_flatten(seen)), 1)[0].tolist()
        return [found[classes.index(name)] for name in wanted]

    def _has(self, model_key: str) -> bool:
        return model_key in self.models or (
            model_key == "paddy_doctor" and bool({"paddy_v3", "paddy_doctor_pt"} & set(self.models))) or (
            model_key == "plantvillage" and bool({"plant_v4", "plantdoc"} & set(self.models)))

    def _resolve_model_key(self, crop_mode: str = "", crop_name: str = "") -> str:
        norm_name = (crop_name or "").strip().lower()
        if "paddy" in norm_name or "rice" in norm_name:
            return "paddy_doctor"
        if norm_name and norm_name not in {"paddy", "rice", "all", "general", ""}:
            return "plantvillage"
        if crop_mode == "paddy":
            return "paddy_doctor"
        return "plantvillage"

    def uses_paddy_model(self, crop_mode: str = "", crop_name: str = "") -> bool:
        return self._resolve_model_key(crop_mode, crop_name) == "paddy_doctor"

    @staticmethod
    def _get_crop_candidate_indices(classes: List[str], crop_name: str) -> List[int]:
        norm = (crop_name or "").lower()
        tokens = [
            t
            for t in re.split(r"[^a-z0-9]+", norm)
            if t and t not in {"crop", "crops", "leaf", "plant", "and", "or", "incl", "sour"}
        ]
        matching = []
        for idx, c in enumerate(classes):
            prefix = c.split("___")[0].lower()
            if any(t in prefix for t in tokens):
                matching.append(idx)
        return matching

    def _predict_paddy_ensemble(self, img: Image.Image) -> Tuple[int, float, List[float]]:
        """The newest paddy model, or the two older ones together when its file is missing."""
        import numpy as np  # type: ignore

        keras_model = self.models.get("paddy_doctor")
        pt_model = self.models.get("paddy_doctor_pt")
        paddy_classes = self.class_mapping.get("paddy_doctor", self.DEFAULT_PADDY_CLASSES)

        if "paddy_v3" in self.models:
            found = self._paddy_v3_probabilities(img, paddy_classes)
            best = int(np.argmax(found))
            return best, float(found[best]), found
        img = img.resize((224, 224))

        probs_k = None
        if keras_model is not None:
            w, h = img.size
            crop_margin_w, crop_margin_h = int(w * 0.075), int(h * 0.075)
            center_crop = img.crop((crop_margin_w, crop_margin_h, w - crop_margin_w, h - crop_margin_h)).resize((224, 224))
            views = [
                img.resize((224, 224)),
                img.transpose(Image.FLIP_LEFT_RIGHT).resize((224, 224)),
                center_crop,
                img.rotate(10, resample=Image.BILINEAR).resize((224, 224)),
                img.rotate(-10, resample=Image.BILINEAR).resize((224, 224)),
            ]
            batch = np.stack([np.asarray(v, dtype="float32") for v in views], axis=0)
            preds_k = keras_model.predict(batch, verbose=0)
            probs_k = np.mean(preds_k, axis=0)

        probs_pt = None
        if pt_model is not None:
            try:
                import torch  # type: ignore
                from torchvision import transforms as tv_transforms  # type: ignore

                tfms = tv_transforms.Compose([
                    tv_transforms.Resize((224, 224)),
                    tv_transforms.ToTensor(),
                    tv_transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                ])
                t_img = tfms(img).unsqueeze(0)
                with torch.no_grad():
                    logits = pt_model(t_img)
                    probs_pt = torch.softmax(logits, dim=1)[0].cpu().numpy()
            except Exception as e:
                print(f"[MLService] WARNING: the PyTorch paddy model failed at predict time ({e})")
                probs_pt = None

        if probs_k is not None and probs_pt is not None:
            # A plain average. There used to be an "anti-false-healthy guard" here that multiplied
            # the healthy class by 0.3 whenever either model already leaned away from it. It could
            # only ever move a healthy field toward a disease verdict, never the reverse, and a
            # wrong disease verdict costs a farmer money on spray they did not need.
            probs_ens = 0.5 * probs_k + 0.5 * probs_pt
        elif probs_pt is not None:
            probs_ens = probs_pt
        elif probs_k is not None:
            probs_ens = probs_k
        else:
            # Both sub-models failed at prediction time, even though one loaded. A flat
            # distribution here used to be returned as a result: argmax of it is index 0, so the
            # farmer got bacterial_leaf_blight at 10% confidence. Refuse instead.
            raise ModelUnavailableError("paddy_doctor")

        winning_idx = int(np.argmax(probs_ens))
        confidence = float(np.clip(probs_ens[winning_idx], 0.0, 1.0))
        return winning_idx, confidence, probs_ens.tolist()

    def _predict_other_crop(self, img: Image.Image, crop_name: str) -> List[Tuple[str, float]]:
        """(PlantVillage class name, probability) for the chosen crop, most likely first."""
        import numpy as np  # type: ignore

        known = self.class_mapping.get("plantvillage") or self.DEFAULT_GENERAL_CLASSES
        wanted = [known[i] for i in self._get_crop_candidate_indices(known, crop_name)]
        if len(wanted) < 2:
            raise CropNotCoveredError(crop_name)
        if "plant_v4" in self.models:
            found = self._plant_v4_probabilities(img, wanted)
            return sorted(found.items(), key=lambda pair: pair[1], reverse=True)
        photo = np.expand_dims(np.asarray(img.resize((224, 224)), dtype="float32"), axis=0)

        def ask(key: str, names: List[str]) -> Dict[str, float]:
            if key not in self.models:
                return {}
            found = self.models[key].predict(photo, verbose=0)[0]
            mine = {n: float(found[i]) for i, n in enumerate(names) if n in wanted}
            total = sum(mine.values())
            return {n: p / total for n, p in mine.items()} if len(mine) > 1 and total > 0 else {}

        lab = ask("plantvillage", known)
        field = ask("plantdoc", [PLANTDOC_AS_PLANTVILLAGE.get(n, n) for n in self.class_mapping.get("plantdoc", [])])
        if not lab and not field:
            raise ModelUnavailableError("plantvillage")
        mixed = {n: PLANTVILLAGE_SHARE * lab.get(n, 0.0) + (1 - PLANTVILLAGE_SHARE) * field.get(n, 0.0) for n in wanted}
        return sorted(mixed.items(), key=lambda pair: pair[1], reverse=True)

    def predict_disease(
        self, image_bytes: bytes, crop_mode: str = "paddy", crop_name: str = ""
    ) -> Tuple[str, float, str]:
        """Return (raw_class_name, confidence, model_mode) using Bayesian conditional probability P(Disease | Crop)."""
        img = Image.open(io.BytesIO(image_bytes)).convert("RGB")

        model_key = self._resolve_model_key(crop_mode, crop_name)
        if not self._has(model_key):
            # No model is loaded. There is nothing to say about this leaf, so say nothing.
            raise ModelUnavailableError(model_key)

        if model_key == "paddy_doctor":
            classes = self.class_mapping.get(model_key) or self.DEFAULT_PADDY_CLASSES
            crop_label = crop_name or "Paddy"
            idx, confidence, _ = self._predict_paddy_ensemble(img)
            if "paddy_v3" in self.models:
                mode_tag = "convnext-tiny (paddy-doctor-v3)"
            elif "paddy_doctor_pt" in self.models:
                mode_tag = "dual-ensemble (keras+pytorch-cv-5x-tta)"
            else:
                mode_tag = f"tensorflow-mobilenetv2 ({model_key}-5x-tta)"
            return classes[idx], confidence, f"{mode_tag} [P(Disease | {crop_label})]"

        label, confidence = self._predict_other_crop(img, crop_name)[0]
        if "plant_v4" in self.models:
            return label, confidence, f"convnext-tiny (krishi-sakhi-v4) [P(Disease | {crop_name})]"
        used = "+".join(k for k in ("plantvillage", "plantdoc") if k in self.models)
        return label, confidence, f"tensorflow-mobilenetv2 ({used}) [P(Disease | {crop_name})]"

    def predict_disease_top_k(
        self, image_bytes: bytes, crop_mode: str = "paddy", crop_name: str = "", top_k: int = 3
    ) -> List[Tuple[str, float]]:
        """Return top-k (raw_class_name, conditional_confidence) pairs for the selected crop."""
        img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        model_key = self._resolve_model_key(crop_mode, crop_name)
        if not self._has(model_key):
            # Same rule as predict_disease: no model, no candidates. Never a made-up 0.85.
            raise ModelUnavailableError(model_key)
        if model_key == "paddy_doctor":
            classes = self.class_mapping.get(model_key) or self.DEFAULT_PADDY_CLASSES
            _, _, found = self._predict_paddy_ensemble(img)
            return sorted(((n, float(p)) for n, p in zip(classes, found)), key=lambda x: x[1], reverse=True)[:top_k]
        return self._predict_other_crop(img, crop_name)[:top_k]

    def get_status(self) -> List[dict]:
        """Return availability and evaluation metrics for the active models."""
        eval_path = RESULTS_DIR / "evaluation_summary.json"
        if eval_path.exists():
            try:
                self.eval_summary = json.loads(eval_path.read_text(encoding="utf-8"))
            except Exception:
                pass
        items = []
        for key, default_count in [("plantvillage", 38), ("paddy_doctor", 10)]:
            classes = self.class_mapping.get(key, [])
            metrics = self.eval_summary.get(key, {})
            if key == "paddy_doctor" and "paddy_v3" in self.models:
                metrics = self.eval_summary.get("paddy_doctor_v3", {})
            if key == "plantvillage" and "plant_v4" in self.models:
                metrics = self.eval_summary.get("other_crops_v4", {})  # new field photos, not the 99.7% on lab photos
            elif key == "plantvillage" and "plantdoc" in self.models:
                metrics = self.eval_summary.get("other_crops_field", {})  # field photos, not the 97% on plain backgrounds
            items.append(
                {
                    "key": key,
                    "loaded": self._has(key),
                    "classes_count": len(classes) if classes else default_count,
                    "accuracy": metrics.get("accuracy"),
                    "macro_f1": metrics.get("macro_f1"),
                }
            )
        return items


ml_service = MLService()
