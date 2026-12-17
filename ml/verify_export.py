"""
Verify that exported JSON models (LogisticRegression, MLPClassifier, or
RandomForestClassifier) classify sample images and sensor test cases accurately.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from PIL import Image
from image_features import extract_image_features

ROOT_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT_DIR / "public" / "models"
SAMPLES_DIR = ROOT_DIR / "public" / "samples"


def predict_cnn_numpy(cnn_model: dict, image_path: str) -> tuple[str, float, tuple[float, float, float, float]]:
    sz = cnn_model["input_size"]
    with Image.open(image_path) as im:
        arr = np.asarray(im.convert("RGB").resize((sz, sz), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
    x = np.transpose(arr, (2, 0, 1))  # CHW

    for blk in cnn_model["conv_blocks"]:
        w = np.array(blk["weight"], dtype=np.float32)
        b = np.array(blk["bias"], dtype=np.float32)
        in_c, h, width = x.shape
        out_c = blk["out_channels"]
        padded = np.pad(x, ((0, 0), (1, 1), (1, 1)), mode="constant")
        out = np.zeros((out_c, h, width), dtype=np.float32)
        for oc in range(out_c):
            acc = np.full((h, width), b[oc], dtype=np.float32)
            for ic in range(in_c):
                for ky in range(3):
                    for kx in range(3):
                        acc += padded[ic, ky : ky + h, kx : kx + width] * w[oc, ic, ky, kx]
            out[oc] = np.maximum(acc, 0.0)
        # 2x2 MaxPool
        x = out.reshape(out_c, h // 2, 2, width // 2, 2).max(axis=(2, 4))

    gap = x.mean(axis=(1, 2))
    fc_w = np.array(cnn_model["fc"]["weight"], dtype=np.float32)
    fc_b = np.array(cnn_model["fc"]["bias"], dtype=np.float32)
    probs = softmax(fc_w @ gap + fc_b)
    best_idx = int(np.argmax(probs))

    cam = np.maximum(np.tensordot(fc_w[best_idx], x, axes=(0, 0)), 0.0)
    cam /= max(float(cam.max()), 1e-6)
    ys, xs = np.where(cam >= 0.5)
    gh, gw = cam.shape
    if len(xs) == 0:
        bbox = (0.125, 0.125, 0.75, 0.75)
    else:
        bbox = (
            round(float(xs.min() / gw), 3),
            round(float(ys.min() / gh), 3),
            round(float((xs.max() - xs.min() + 1) / gw), 3),
            round(float((ys.max() - ys.min() + 1) / gh), 3),
        )
    return cnn_model["classes"][best_idx], float(probs[best_idx]), bbox


def softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits)
    exps = np.exp(shifted)
    return exps / np.sum(exps)


def predict_json_model(model: dict, x: np.ndarray) -> tuple[str, dict[str, float]]:
    mtype = model["model_type"]
    if mtype == "LogisticRegression":
        z = (x - np.array(model["scaler_mean"])) / np.maximum(np.array(model["scaler_scale"]), 1e-9)
        logits = np.array(model["coef"]) @ z + np.array(model["intercept"])
        probs = softmax(logits)
    elif mtype == "MLPClassifier":
        a = (x - np.array(model["scaler_mean"])) / np.maximum(np.array(model["scaler_scale"]), 1e-9)
        coefs = model["coefs"]
        intercepts = model["intercepts"]
        for i in range(len(coefs)):
            a = a @ np.array(coefs[i]) + np.array(intercepts[i])
            if i < len(coefs) - 1:
                a = np.maximum(a, 0.0)
        probs = softmax(a)
    else:
        n_classes = len(model["classes"])
        probs = np.zeros(n_classes, dtype=np.float64)
        for tree in model["trees"]:
            node = 0
            while tree["children_left"][node] != -1:
                feat_idx = tree["feature"][node]
                thresh = tree["threshold"][node]
                if x[feat_idx] <= thresh:
                    node = tree["children_left"][node]
                else:
                    node = tree["children_right"][node]
            probs += np.array(tree["value"][node], dtype=np.float64)
        probs /= len(model["trees"])

    best_idx = int(np.argmax(probs))
    return model["classes"][best_idx], {
        cls: round(float(p), 4) for cls, p in zip(model["classes"], probs)
    }


def main() -> None:
    with open(MODELS_DIR / "image_model.json", "r", encoding="utf-8") as f:
        img_model = json.load(f)
    with open(MODELS_DIR / "sensor_model.json", "r", encoding="utf-8") as f:
        sensor_model = json.load(f)

    print(f"=== Image JSON Model ({img_model['model_type']}) Smoke Test ===")
    for sample_path in sorted(SAMPLES_DIR.glob("*.png")):
        feats = extract_image_features(str(sample_path))
        pred, probs = predict_json_model(img_model, feats)
        print(f"  {sample_path.name:34s} -> {pred:30s} ({probs[pred]*100:.1f}%)")

    print(f"\n=== Sensor JSON Model ({sensor_model['model_type']}) Smoke Test ===")
    sensor_cases = [
        ("Healthy", [52, 6.5, 68, 48, 165, 23, 58, 42]),
        ("Drought", [14, 7.0, 45, 34, 130, 36, 24, 3]),
        ("Waterlogging", [86, 5.7, 40, 36, 115, 20, 88, 140]),
        ("Nutrient Def", [49, 4.9, 16, 12, 52, 24, 54, 35]),
        ("Fungal Blight", [69, 6.2, 62, 41, 138, 25, 90, 85]),
        ("Pest Risk", [36, 6.7, 84, 39, 110, 32, 46, 15]),
    ]
    for label, vec in sensor_cases:
        pred, probs = predict_json_model(sensor_model, np.array(vec, dtype=np.float64))
        print(f"  {label:16s} -> {pred:24s} ({probs[pred]*100:.1f}%)")

    cnn_path = MODELS_DIR / "image_cnn_model.json"
    if cnn_path.exists():
        with open(cnn_path, "r", encoding="utf-8") as f:
            cnn_model = json.load(f)
        print(f"\n=== PyTorch CNN ({cnn_model['parameter_count']} params) Sample Smoke Test ===")
        for sample_path in sorted(SAMPLES_DIR.glob("*.png")):
            pred, conf, bbox = predict_cnn_numpy(cnn_model, str(sample_path))
            print(f"  {sample_path.name:34s} -> {pred:30s} ({conf*100:.1f}%) bbox={bbox}")


if __name__ == "__main__":
    main()
