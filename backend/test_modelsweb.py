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

print(f"Testing image: {IMAGE_PATH}")
raw_img = Image.open(IMAGE_PATH).convert("RGB")
print(f"Image loaded. Size: {raw_img.size}")

results = {}

# 1. Test rice_v3_efficientnet_best_full_finetune.keras
keras_model_path = os.path.join(MODELS_WEB_DIR, "rice_v3_efficientnet_best_full_finetune.keras")
if os.path.exists(keras_model_path):
    print("\n--- 1. Testing rice_v3_efficientnet_best_full_finetune.keras ---")
    try:
        import tensorflow as tf
        model = tf.keras.models.load_model(keras_model_path, compile=False)
        input_shape = model.input_shape
        print(f"Model input shape: {input_shape}")
        target_size = (input_shape[1] or 224, input_shape[2] or 224)
        img_resized = raw_img.resize(target_size)
        arr = np.expand_dims(np.asarray(img_resized, dtype="float32"), axis=0)
        # Preprocessing if needed (0-255 or -1 to 1)
        preds = model.predict(arr, verbose=0)[0]
        # Softmax if not already
        if preds.sum() > 1.5 or preds.min() < 0:
            exp_p = np.exp(preds - np.max(preds))
            preds = exp_p / exp_p.sum()
        
        classes = PADDY_CLASSES if len(preds) == len(PADDY_CLASSES) else UCI_RICE_CLASSES if len(preds) == len(UCI_RICE_CLASSES) else [f"Class_{i}" for i in range(len(preds))]
        top3_idx = np.argsort(preds)[::-1][:3]
        top3 = [(classes[i], float(preds[i])) for i in top3_idx]
        results["rice_v3_efficientnet.keras"] = top3
        print("Predictions:")
        for name, conf in top3:
            print(f"  {name}: {conf*100:.2f}%")
    except Exception as e:
        print(f"Error evaluating keras model: {e}")
        results["rice_v3_efficientnet.keras"] = str(e)

# 2. Test rice_v3.tflite
tflite_path = os.path.join(MODELS_WEB_DIR, "rice_v3.tflite")
if os.path.exists(tflite_path):
    print("\n--- 2. Testing rice_v3.tflite ---")
    try:
        import tensorflow as tf
        interpreter = tf.lite.Interpreter(model_path=tflite_path)
        interpreter.allocate_tensors()
        input_details = interpreter.get_input_details()
        output_details = interpreter.get_output_details()
        in_shape = input_details[0]['shape']
        print(f"TFLite input shape: {in_shape}")
        target_size = (in_shape[1], in_shape[2])
        img_resized = raw_img.resize(target_size)
        arr = np.expand_dims(np.asarray(img_resized, dtype=input_details[0]['dtype']), axis=0)
        interpreter.set_tensor(input_details[0]['index'], arr)
        interpreter.invoke()
        preds = interpreter.get_tensor(output_details[0]['index'])[0]
        preds = preds.astype("float32")
        if preds.sum() > 1.5 or preds.min() < 0:
            exp_p = np.exp(preds - np.max(preds))
            preds = exp_p / exp_p.sum()
        classes = PADDY_CLASSES if len(preds) == len(PADDY_CLASSES) else UCI_RICE_CLASSES if len(preds) == len(UCI_RICE_CLASSES) else [f"Class_{i}" for i in range(len(preds))]
        top3_idx = np.argsort(preds)[::-1][:3]
        top3 = [(classes[i], float(preds[i])) for i in top3_idx]
        results["rice_v3.tflite"] = top3
        print("Predictions:")
        for name, conf in top3:
            print(f"  {name}: {conf*100:.2f}%")
    except Exception as e:
        print(f"Error evaluating tflite model: {e}")
        results["rice_v3.tflite"] = str(e)

# 3. Test rice_disease_resnet50.onnx
onnx_path = os.path.join(MODELS_WEB_DIR, "rice_disease_resnet50.onnx")
if os.path.exists(onnx_path):
    print("\n--- 3. Testing rice_disease_resnet50.onnx ---")
    try:
        import onnxruntime as ort
        session = ort.InferenceSession(onnx_path, providers=['CPUExecutionProvider'])
        in_name = session.get_inputs()[0].name
        in_shape = session.get_inputs()[0].shape
        print(f"ONNX input: {in_name}, shape: {in_shape}")
        h = in_shape[2] if isinstance(in_shape[2], int) else 224
        w = in_shape[3] if isinstance(in_shape[3], int) else 224
        img_resized = raw_img.resize((w, h))
        arr = np.asarray(img_resized, dtype="float32") / 255.0
        # Normalize with ImageNet mean/std
        mean = np.array([0.485, 0.456, 0.406], dtype="float32")
        std = np.array([0.229, 0.224, 0.225], dtype="float32")
        arr = (arr - mean) / std
        # NCHW format
        arr = np.transpose(arr, (2, 0, 1))
        arr = np.expand_dims(arr, axis=0)
        outputs = session.run(None, {in_name: arr})
        preds = outputs[0][0]
        exp_p = np.exp(preds - np.max(preds))
        preds = exp_p / exp_p.sum()
        classes = PADDY_CLASSES if len(preds) == len(PADDY_CLASSES) else UCI_RICE_CLASSES if len(preds) == len(UCI_RICE_CLASSES) else [f"Class_{i}" for i in range(len(preds))]
        top3_idx = np.argsort(preds)[::-1][:3]
        top3 = [(classes[i], float(preds[i])) for i in top3_idx]
        results["rice_disease_resnet50.onnx"] = top3
        print("Predictions:")
        for name, conf in top3:
            print(f"  {name}: {conf*100:.2f}%")
    except Exception as e:
        print(f"Error evaluating onnx model: {e}")
        results["rice_disease_resnet50.onnx"] = str(e)

# 4. Test crop disease detection.hdf5
hdf5_path = os.path.join(MODELS_WEB_DIR, "crop disease detection.hdf5")
if os.path.exists(hdf5_path):
    print("\n--- 4. Testing crop disease detection.hdf5 ---")
    try:
        import tensorflow as tf
        model = tf.keras.models.load_model(hdf5_path, compile=False)
        input_shape = model.input_shape
        print(f"HDF5 input shape: {input_shape}")
        target_size = (input_shape[1] or 224, input_shape[2] or 224)
        img_resized = raw_img.resize(target_size)
        arr = np.expand_dims(np.asarray(img_resized, dtype="float32") / 255.0, axis=0)
        preds = model.predict(arr, verbose=0)[0]
        if preds.sum() > 1.5 or preds.min() < 0:
            exp_p = np.exp(preds - np.max(preds))
            preds = exp_p / exp_p.sum()
        top3_idx = np.argsort(preds)[::-1][:3]
        top3 = [(f"Class_{i}", float(preds[i])) for i in top3_idx]
        results["crop_disease_detection.hdf5"] = top3
        print("Predictions:")
        for name, conf in top3:
            print(f"  {name}: {conf*100:.2f}%")
    except Exception as e:
        print(f"Error evaluating hdf5 model: {e}")
        results["crop_disease_detection.hdf5"] = str(e)

# 5. Test model.safetensors
safetensors_path = os.path.join(MODELS_WEB_DIR, "model.safetensors")
if os.path.exists(safetensors_path):
    print("\n--- 5. Testing model.safetensors ---")
    try:
        from safetensors import safe_open
        with safe_open(safetensors_path, framework="pt", device="cpu") as f:
            keys = list(f.keys())
            print(f"Safetensors weight keys count: {len(keys)}, first 5: {keys[:5]}")
            # Check classifier weight shape
            cls_keys = [k for k in keys if "classifier" in k or "head" in k or "fc" in k]
            print(f"Classifier keys: {cls_keys}")
            for k in cls_keys:
                print(f"  {k}: {f.get_tensor(k).shape}")
        results["model.safetensors"] = f"{len(keys)} tensors, classifier: {cls_keys}"
    except Exception as e:
        print(f"Error inspecting safetensors: {e}")
        results["model.safetensors"] = str(e)

print("\n=== FINAL ALL-MODEL EVALUATION SUMMARY ===")
print(json.dumps(results, indent=2))
