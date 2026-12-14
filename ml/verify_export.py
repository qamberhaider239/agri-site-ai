"""
Verify that exported JSON models (LogisticRegression, MLPClassifier, or
RandomForestClassifier) classify sample images and sensor test cases accurately.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from image_features import extract_image_features

ROOT_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT_DIR / "public" / "models"
SAMPLES_DIR = ROOT_DIR / "public" / "samples"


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


if __name__ == "__main__":
    main()
