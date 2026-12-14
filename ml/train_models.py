"""
Train, compare, evaluate, and export Intro-to-AI models for:
1. Agricultural Site Sensor Problem Detection (Tabular ML)
2. Crop / Leaf Visual Problem Detection (Computer Vision ML)

Outputs:
- public/models/sensor_model.json
- public/models/image_model.json
- public/metrics/training_summary.json
- ml/artifacts/*.png (evaluation plots)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from generate_datasets import IMAGE_CLASSES, SENSOR_CLASSES
from image_features import IMAGE_FEATURE_NAMES, extract_image_features

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
MODELS_OUT_DIR = ROOT_DIR / "public" / "models"
METRICS_OUT_DIR = ROOT_DIR / "public" / "metrics"
PLOTS_OUT_DIR = ROOT_DIR / "ml" / "artifacts"

SENSOR_FEATURES = [
    "soil_moisture",
    "soil_ph",
    "nitrogen_ppm",
    "phosphorus_ppm",
    "potassium_ppm",
    "temperature_c",
    "humidity_pct",
    "rainfall_mm",
]


def export_logistic_regression_to_json(
    pipeline: Pipeline,
    feature_names: list[str],
    class_names: list[str],
    feature_importances: dict[str, float],
) -> dict[str, Any]:
    scaler: StandardScaler = pipeline.named_steps["scaler"]
    clf: LogisticRegression = pipeline.named_steps["clf"]
    return {
        "model_type": "LogisticRegression",
        "features": feature_names,
        "classes": class_names,
        "feature_importances": feature_importances,
        "scaler_mean": [round(float(x), 6) for x in scaler.mean_],
        "scaler_scale": [round(float(x), 6) for x in scaler.scale_],
        "coef": [[round(float(v), 6) for v in row] for row in clf.coef_],
        "intercept": [round(float(v), 6) for v in clf.intercept_],
    }


def export_mlp_to_json(
    pipeline: Pipeline,
    feature_names: list[str],
    class_names: list[str],
    feature_importances: dict[str, float],
) -> dict[str, Any]:
    scaler: StandardScaler = pipeline.named_steps["scaler"]
    clf: MLPClassifier = pipeline.named_steps["clf"]
    return {
        "model_type": "MLPClassifier",
        "activation": clf.activation,
        "features": feature_names,
        "classes": class_names,
        "feature_importances": feature_importances,
        "scaler_mean": [round(float(x), 6) for x in scaler.mean_],
        "scaler_scale": [round(float(x), 6) for x in scaler.scale_],
        "coefs": [
            [[round(float(v), 6) for v in row] for row in layer]
            for layer in clf.coefs_
        ],
        "intercepts": [
            [round(float(v), 6) for v in vec] for vec in clf.intercepts_
        ],
    }


def export_random_forest_to_json(
    rf: RandomForestClassifier,
    feature_names: list[str],
    class_names: list[str],
) -> dict[str, Any]:
    """Serialize a scikit-learn RandomForestClassifier into compact JSON trees."""
    trees = []
    for estimator in rf.estimators_:
        t = estimator.tree_
        raw_vals = t.value.squeeze(axis=1)
        row_sums = np.maximum(raw_vals.sum(axis=1, keepdims=True), 1e-9)
        probs = np.round(raw_vals / row_sums, 4).tolist()
        trees.append(
            {
                "children_left": t.children_left.tolist(),
                "children_right": t.children_right.tolist(),
                "feature": t.feature.tolist(),
                "threshold": [round(float(x), 5) for x in t.threshold.tolist()],
                "value": probs,
            }
        )

    importances = {
        feat: round(float(imp), 4)
        for feat, imp in zip(feature_names, rf.feature_importances_)
    }
    return {
        "model_type": "RandomForestClassifier",
        "n_estimators": len(trees),
        "features": feature_names,
        "classes": class_names,
        "feature_importances": importances,
        "trees": trees,
    }


def evaluate_models(
    X_train: np.ndarray,
    X_test: np.ndarray,
    y_train: np.ndarray,
    y_test: np.ndarray,
    class_names: list[str],
    candidates: dict[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, Any], Any, np.ndarray]:
    """Fit each candidate model, record metrics, and return the best model."""
    results = []
    best_name = ""
    best_acc = -1.0
    best_model = None
    best_cm = None

    for name, clf in candidates.items():
        clf.fit(X_train, y_train)
        preds = clf.predict(X_test)
        acc = float(accuracy_score(y_test, preds))
        prec = float(precision_score(y_test, preds, average="macro", zero_division=0))
        rec = float(recall_score(y_test, preds, average="macro", zero_division=0))
        f1 = float(f1_score(y_test, preds, average="macro", zero_division=0))
        results.append(
            {
                "name": name,
                "accuracy": round(acc, 4),
                "precision_macro": round(prec, 4),
                "recall_macro": round(rec, 4),
                "f1_macro": round(f1, 4),
            }
        )
        if acc > best_acc:
            best_acc = acc
            best_name = name
            best_model = clf
            best_cm = confusion_matrix(y_test, preds, labels=list(range(len(class_names))))

    best_preds = best_model.predict(X_test)
    report = classification_report(
        y_test, best_preds, target_names=class_names, output_dict=True, zero_division=0
    )
    return results, {"best_model": best_name, "classification_report": report}, best_model, best_cm


def save_confusion_matrix_plot(
    cm: np.ndarray,
    class_names: list[str],
    title: str,
    out_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 6))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Greens)
    ax.figure.colorbar(im, ax=ax)
    short_names = [c.replace("_", " ").title() for c in class_names]
    ax.set(
        xticks=np.arange(len(class_names)),
        yticks=np.arange(len(class_names)),
        xticklabels=short_names,
        yticklabels=short_names,
        ylabel="True Label",
        xlabel="Predicted Label",
        title=title,
    )
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right", rotation_mode="anchor")

    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                format(cm[i, j], "d"),
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
            )
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def save_comparison_plot(
    sensor_results: list[dict[str, Any]],
    image_results: list[dict[str, Any]],
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax, res, title in [
        (axes[0], sensor_results, "Site Sensor Models (Accuracy)"),
        (axes[1], image_results, "Crop Image Models (Accuracy)"),
    ]:
        names = [r["name"] for r in res]
        accs = [r["accuracy"] * 100 for r in res]
        bars = ax.bar(names, accs, color=["#64748b", "#0ea5e9", "#8b5cf6", "#16a34a"][: len(names)])
        ax.set_ylim(0, 108)
        ax.set_ylabel("Test Accuracy (%)")
        ax.set_title(title)
        ax.tick_params(axis="x", rotation=18)
        for bar, val in zip(bars, accs):
            ax.text(bar.get_x() + bar.get_width() / 2, val + 1.5, f"{val:.1f}%", ha="center", fontsize=9)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def export_best_model(
    best_name: str,
    best_model: Any,
    rf_model: RandomForestClassifier,
    features: list[str],
    classes: list[str],
) -> tuple[dict[str, Any], dict[str, float]]:
    importances = {
        feat: round(float(imp), 4)
        for feat, imp in zip(features, rf_model.feature_importances_)
    }
    if best_name == "Logistic Regression":
        return export_logistic_regression_to_json(best_model, features, classes, importances), importances
    if best_name == "Neural Net (MLP)":
        return export_mlp_to_json(best_model, features, classes, importances), importances
    return export_random_forest_to_json(rf_model, features, classes), importances


def main() -> None:
    MODELS_OUT_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_OUT_DIR.mkdir(parents=True, exist_ok=True)
    PLOTS_OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Sensor Model Pipeline
    sensor_df = pd.read_csv(DATA_DIR / "agri_site_sensors.csv")
    sensor_label_to_idx = {c: i for i, c in enumerate(SENSOR_CLASSES)}
    X_s = sensor_df[SENSOR_FEATURES].to_numpy(dtype=np.float32)
    y_s = sensor_df["label"].map(sensor_label_to_idx).to_numpy(dtype=np.int64)

    Xs_train, Xs_test, ys_train, ys_test = train_test_split(
        X_s, y_s, test_size=0.2, stratify=y_s, random_state=42
    )

    sensor_candidates = {
        "Decision Tree": DecisionTreeClassifier(max_depth=6, random_state=42),
        "Logistic Regression": Pipeline(
            [("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=1000, random_state=42))]
        ),
        "Neural Net (MLP)": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", MLPClassifier(hidden_layer_sizes=(32, 16), max_iter=500, random_state=42)),
            ]
        ),
        "Random Forest": RandomForestClassifier(n_estimators=40, max_depth=8, random_state=42),
    }

    sensor_results, sensor_best_info, sensor_best_model, sensor_cm = evaluate_models(
        Xs_train, Xs_test, ys_train, ys_test, SENSOR_CLASSES, sensor_candidates
    )

    sensor_export, sensor_importances = export_best_model(
        sensor_best_info["best_model"],
        sensor_best_model,
        sensor_candidates["Random Forest"],
        SENSOR_FEATURES,
        SENSOR_CLASSES,
    )
    with open(MODELS_OUT_DIR / "sensor_model.json", "w", encoding="utf-8") as f:
        json.dump(sensor_export, f, separators=(",", ":"))

    # 2. Image Model Pipeline
    img_rows = []
    img_labels = []
    for idx, cls in enumerate(IMAGE_CLASSES):
        cls_dir = DATA_DIR / "images" / cls
        for img_path in sorted(cls_dir.glob("*.png")):
            img_rows.append(extract_image_features(str(img_path)))
            img_labels.append(idx)

    X_i = np.vstack(img_rows)
    y_i = np.array(img_labels, dtype=np.int64)

    Xi_train, Xi_test, yi_train, yi_test = train_test_split(
        X_i, y_i, test_size=0.2, stratify=y_i, random_state=42
    )

    image_candidates = {
        "Decision Tree": DecisionTreeClassifier(max_depth=7, random_state=42),
        "Neural Net (MLP)": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", MLPClassifier(hidden_layer_sizes=(32, 16), max_iter=600, random_state=42)),
            ]
        ),
        "Random Forest": RandomForestClassifier(n_estimators=40, max_depth=9, random_state=42),
    }

    image_results, image_best_info, image_best_model, image_cm = evaluate_models(
        Xi_train, Xi_test, yi_train, yi_test, IMAGE_CLASSES, image_candidates
    )

    image_export, image_importances = export_best_model(
        image_best_info["best_model"],
        image_best_model,
        image_candidates["Random Forest"],
        IMAGE_FEATURE_NAMES,
        IMAGE_CLASSES,
    )
    with open(MODELS_OUT_DIR / "image_model.json", "w", encoding="utf-8") as f:
        json.dump(image_export, f, separators=(",", ":"))

    # 3. Save evaluation plots & summary JSON
    save_confusion_matrix_plot(
        sensor_cm, SENSOR_CLASSES, "Site Sensor Model Confusion Matrix", PLOTS_OUT_DIR / "sensor_confusion_matrix.png"
    )
    save_confusion_matrix_plot(
        image_cm, IMAGE_CLASSES, "Crop Image Model Confusion Matrix", PLOTS_OUT_DIR / "image_confusion_matrix.png"
    )
    save_comparison_plot(sensor_results, image_results, PLOTS_OUT_DIR / "model_comparison.png")

    summary = {
        "sensor_pipeline": {
            "dataset_rows": int(len(sensor_df)),
            "train_rows": int(len(Xs_train)),
            "test_rows": int(len(Xs_test)),
            "features": SENSOR_FEATURES,
            "classes": SENSOR_CLASSES,
            "models": sensor_results,
            "best_model": sensor_best_info["best_model"],
            "feature_importances": sensor_importances,
            "confusion_matrix": sensor_cm.tolist(),
        },
        "image_pipeline": {
            "dataset_images": int(len(X_i)),
            "train_images": int(len(Xi_train)),
            "test_images": int(len(Xi_test)),
            "features": IMAGE_FEATURE_NAMES,
            "classes": IMAGE_CLASSES,
            "models": image_results,
            "best_model": image_best_info["best_model"],
            "feature_importances": image_importances,
            "confusion_matrix": image_cm.tolist(),
        },
    }

    with open(METRICS_OUT_DIR / "training_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("=== Sensor Model Comparison ===")
    for r in sensor_results:
        print(f"  {r['name']:22s} acc={r['accuracy']:.4f} f1={r['f1_macro']:.4f}")
    print(f"Exported sensor model: {sensor_export['model_type']}")
    print("\n=== Image Model Comparison ===")
    for r in image_results:
        print(f"  {r['name']:22s} acc={r['accuracy']:.4f} f1={r['f1_macro']:.4f}")
    print(f"Exported image model: {image_export['model_type']}")


if __name__ == "__main__":
    main()
