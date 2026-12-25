import os
import sys
import json
import numpy as np
from PIL import Image

IMAGE_PATH = "/Users/bokkadhanaraju/.gemini/antigravity/brain/1ce3ff28-d08b-40b0-a72b-fbe346d137e2/.user_uploaded/media_1795841388312_b416be40.jpg"
MODELS_WEB_DIR = "/Users/bokkadhanaraju/Documents/Nexora/Nexora/modelsweb"

PADDY_CLASSES = [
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

UCI_RICE_CLASSES = [
    "Bacterial leaf blight",
    "Brown spot",
    "Leaf smut"
]

raw_img = Image.open(IMAGE_PATH).convert("RGB")
results = {}

# 1. rice_v3_efficientnet_best_full_finetune.keras
keras_model_path = os.path.join(MODELS_WEB_DIR, "rice_v3_efficientnet_best_full_finetune.keras")
if os.path.exists(keras_model_path):
    try:
        import tensorflow as tf
        model = tf.keras.models.load_model(keras_model_path, compile=False)
        img_resized = raw_img.resize((224, 224))
        arr = np.expand_dims(np.asarray(img_resized, dtype="float32"), axis=0)
        preds = model.predict(arr, verbose=0)[0]
        if preds.sum() > 1.5 or preds.min() < 0:
            exp_p = np.exp(preds - np.max(preds))
            preds = exp_p / exp_p.sum()
        classes = PADDY_CLASSES if len(preds) == len(PADDY_CLASSES) else UCI_RICE_CLASSES if len(preds) == len(UCI_RICE_CLASSES) else [f"Class_{i}" for i in range(len(preds))]
        top_idx = np.argsort(preds)[::-1]
        results["rice_v3_efficientnet.keras"] = [{"disease": classes[i], "confidence": round(float(preds[i]), 4)} for i in top_idx[:5]]
    except Exception as e:
        results["rice_v3_efficientnet.keras"] = str(e)

# 2. rice_v3.tflite
tflite_path = os.path.join(MODELS_WEB_DIR, "rice_v3.tflite")
if os.path.exists(tflite_path):
    try:
        import tensorflow as tf
        interpreter = tf.lite.Interpreter(model_path=tflite_path)
        interpreter.allocate_tensors()
        input_details = interpreter.get_input_details()
        output_details = interpreter.get_output_details()
        in_shape = input_details[0]['shape']
        target_size = (in_shape[1], in_shape[2])
        img_resized = raw_img.resize(target_size)
        arr = np.expand_dims(np.asarray(img_resized, dtype=input_details[0]['dtype']), axis=0)
        interpreter.set_tensor(input_details[0]['index'], arr)
        interpreter.invoke()
        preds = interpreter.get_tensor(output_details[0]['index'])[0].astype("float32")
        if preds.sum() > 1.5 or preds.min() < 0:
            exp_p = np.exp(preds - np.max(preds))
            preds = exp_p / exp_p.sum()
        classes = PADDY_CLASSES if len(preds) == len(PADDY_CLASSES) else UCI_RICE_CLASSES if len(preds) == len(UCI_RICE_CLASSES) else [f"Class_{i}" for i in range(len(preds))]
        top_idx = np.argsort(preds)[::-1]
        results["rice_v3.tflite"] = [{"disease": classes[i], "confidence": round(float(preds[i]), 4)} for i in top_idx[:5]]
    except Exception as e:
        results["rice_v3.tflite"] = str(e)

# 3. rice_disease_resnet50.onnx (Expected shape: [batch, 224, 224, 3])
onnx_path = os.path.join(MODELS_WEB_DIR, "rice_disease_resnet50.onnx")
if os.path.exists(onnx_path):
    try:
        import onnxruntime as ort
        session = ort.InferenceSession(onnx_path, providers=['CPUExecutionProvider'])
        in_name = session.get_inputs()[0].name
        img_resized = raw_img.resize((224, 224))
        # Shape is (1, 224, 224, 3) - NHWC
        arr = np.expand_dims(np.asarray(img_resized, dtype="float32") / 255.0, axis=0)
        outputs = session.run(None, {in_name: arr})
        preds = outputs[0][0]
        exp_p = np.exp(preds - np.max(preds))
        preds = exp_p / exp_p.sum()
        classes = PADDY_CLASSES if len(preds) == len(PADDY_CLASSES) else UCI_RICE_CLASSES if len(preds) == len(UCI_RICE_CLASSES) else [f"Class_{i}" for i in range(len(preds))]
        top_idx = np.argsort(preds)[::-1]
        results["rice_disease_resnet50.onnx"] = [{"disease": classes[i], "confidence": round(float(preds[i]), 4)} for i in top_idx[:5]]
    except Exception as e:
        results["rice_disease_resnet50.onnx"] = str(e)

# 4. Also run existing production models: Paddy Doctor MobileNetV2 and Rice UCI
models_dir = "/Users/bokkadhanaraju/Documents/Nexora/Nexora/models"
for m_name, c_list in [("paddy_doctor_best.keras", PADDY_CLASSES), ("rice_best.keras", UCI_RICE_CLASSES)]:
    m_path = os.path.join(models_dir, m_name)
    if os.path.exists(m_path):
        try:
            import tensorflow as tf
            model = tf.keras.models.load_model(m_path, compile=False)
            img_resized = raw_img.resize((224, 224))
            arr = np.expand_dims(np.asarray(img_resized, dtype="float32"), axis=0)
            preds = model.predict(arr, verbose=0)[0]
            if preds.sum() > 1.5 or preds.min() < 0:
                exp_p = np.exp(preds - np.max(preds))
                preds = exp_p / exp_p.sum()
            top_idx = np.argsort(preds)[::-1]
            results[m_name] = [{"disease": c_list[i], "confidence": round(float(preds[i]), 4)} for i in top_idx[:len(c_list)]]
        except Exception as e:
            results[m_name] = str(e)

print(json.dumps(results, indent=2))
