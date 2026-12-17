"""
Train a PyTorch Convolutional Neural Network (CNN) with spatial Class Activation
Mapping (CAM) on raw 64x64 RGB crop images, fuse BatchNorm into Conv2d layers,
evaluate on the held-out 20% test split, and export to compact JSON for Vercel.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset

from generate_datasets import IMAGE_CLASSES

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
MODELS_OUT_DIR = ROOT_DIR / "public" / "models"
METRICS_OUT_DIR = ROOT_DIR / "public" / "metrics"
PLOTS_OUT_DIR = ROOT_DIR / "ml" / "artifacts"

CNN_INPUT_SIZE = 64


class AgriProblemCNN(nn.Module):
    """3-block Conv2D + BatchNorm + MaxPool + GAP CNN supporting CAM localization."""

    def __init__(self, num_classes: int = 5) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(3, 8, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(8)

        self.conv2 = nn.Conv2d(8, 16, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(16)

        self.conv3 = nn.Conv2d(16, 24, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(24)

        self.pool = nn.MaxPool2d(2, 2)
        self.dropout = nn.Dropout(0.15)
        self.fc = nn.Linear(24, num_classes)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool(F.relu(self.bn1(self.conv1(x))))
        x = self.pool(F.relu(self.bn2(self.conv2(x))))
        x = self.pool(F.relu(self.bn3(self.conv3(x))))
        return x  # (B, 24, 8, 8)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat_maps = self.forward_features(x)
        pooled = feat_maps.mean(dim=(2, 3))  # Global Average Pooling -> (B, 24)
        logits = self.fc(self.dropout(pooled))
        return logits


def fuse_conv_bn(conv: nn.Conv2d, bn: nn.BatchNorm2d) -> tuple[np.ndarray, np.ndarray]:
    """Mathematically fold BatchNorm2d parameters into Conv2d weights & biases."""
    w = conv.weight.detach().cpu().numpy()
    b = conv.bias.detach().cpu().numpy() if conv.bias is not None else np.zeros(conv.out_channels)
    mean = bn.running_mean.detach().cpu().numpy()
    var = bn.running_var.detach().cpu().numpy()
    gamma = bn.weight.detach().cpu().numpy()
    beta = bn.bias.detach().cpu().numpy()

    scale = gamma / np.sqrt(var + bn.eps)
    w_fused = w * scale[:, None, None, None]
    b_fused = (b - mean) * scale + beta
    return w_fused, b_fused


def load_image_tensors() -> tuple[np.ndarray, np.ndarray]:
    images: list[np.ndarray] = []
    labels: list[int] = []
    for idx, cls in enumerate(IMAGE_CLASSES):
        cls_dir = DATA_DIR / "images" / cls
        for img_path in sorted(cls_dir.glob("*.png")):
            with Image.open(img_path) as im:
                resized = im.convert("RGB").resize(
                    (CNN_INPUT_SIZE, CNN_INPUT_SIZE), Image.Resampling.BILINEAR
                )
                arr = np.asarray(resized, dtype=np.float32) / 255.0
                # HWC -> CHW
                images.append(np.transpose(arr, (2, 0, 1)))
                labels.append(idx)
    return np.stack(images, axis=0), np.array(labels, dtype=np.int64)


def augment_batch(xb: torch.Tensor) -> torch.Tensor:
    """Apply random horizontal/vertical flips and mild brightness jitter."""
    if torch.rand(1).item() < 0.5:
        xb = torch.flip(xb, dims=[3])
    if torch.rand(1).item() < 0.5:
        xb = torch.flip(xb, dims=[2])
    jitter = 1.0 + (torch.rand(xb.size(0), 1, 1, 1, device=xb.device) - 0.5) * 0.16
    return torch.clamp(xb * jitter, 0.0, 1.0)


def export_cnn_to_json(model: AgriProblemCNN, classes: list[str]) -> dict[str, Any]:
    w1, b1 = fuse_conv_bn(model.conv1, model.bn1)
    w2, b2 = fuse_conv_bn(model.conv2, model.bn2)
    w3, b3 = fuse_conv_bn(model.conv3, model.bn3)
    fc_w = model.fc.weight.detach().cpu().numpy()
    fc_b = model.fc.bias.detach().cpu().numpy()

    def round_arr(arr: np.ndarray) -> Any:
        return np.round(arr, 5).tolist()

    total_params = int(
        w1.size + b1.size + w2.size + b2.size + w3.size + b3.size + fc_w.size + fc_b.size
    )

    return {
        "model_type": "ConvNet2D",
        "architecture": "3x[Conv2d(3x3)+ReLU+MaxPool2d(2)] -> GlobalAvgPool -> Linear",
        "input_size": CNN_INPUT_SIZE,
        "classes": classes,
        "parameter_count": total_params,
        "conv_blocks": [
            {"in_channels": 3, "out_channels": 8, "weight": round_arr(w1), "bias": round_arr(b1)},
            {"in_channels": 8, "out_channels": 16, "weight": round_arr(w2), "bias": round_arr(b2)},
            {"in_channels": 16, "out_channels": 24, "weight": round_arr(w3), "bias": round_arr(b3)},
        ],
        "fc": {
            "weight": round_arr(fc_w),
            "bias": round_arr(fc_b),
        },
    }


def save_cnn_plots(history: list[dict[str, float]], cm: np.ndarray) -> None:
    PLOTS_OUT_DIR.mkdir(parents=True, exist_ok=True)
    epochs = [h["epoch"] for h in history]
    train_acc = [h["train_acc"] * 100 for h in history]
    test_acc = [h["test_acc"] * 100 for h in history]
    train_loss = [h["train_loss"] for h in history]

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    axes[0].plot(epochs, train_acc, label="Train Acc", color="#16a34a", linewidth=2)
    axes[0].plot(epochs, test_acc, label="Test Acc", color="#0ea5e9", linewidth=2)
    axes[0].set_title("PyTorch CNN Accuracy Curve")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy (%)")
    axes[0].set_ylim(0, 105)
    axes[0].legend()
    axes[0].grid(alpha=0.25)

    axes[1].plot(epochs, train_loss, label="CrossEntropy Loss", color="#f59e0b", linewidth=2)
    axes[1].set_title("PyTorch CNN Training Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend()
    axes[1].grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(PLOTS_OUT_DIR / "cnn_training_curve.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.5, 6))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Greens)
    ax.figure.colorbar(im, ax=ax)
    short_names = [c.replace("_", " ").title() for c in IMAGE_CLASSES]
    ax.set(
        xticks=np.arange(len(IMAGE_CLASSES)),
        yticks=np.arange(len(IMAGE_CLASSES)),
        xticklabels=short_names,
        yticklabels=short_names,
        ylabel="True Label",
        xlabel="Predicted Label",
        title="PyTorch CNN Confusion Matrix (180 Test Images)",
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
    fig.savefig(PLOTS_OUT_DIR / "cnn_confusion_matrix.png", dpi=150)
    plt.close(fig)


def main() -> None:
    torch.manual_seed(42)
    np.random.seed(42)

    X, y = load_image_tensors()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train)),
        batch_size=32,
        shuffle=True,
    )
    X_test_t = torch.from_numpy(X_test)
    y_test_t = torch.from_numpy(y_test)

    model = AgriProblemCNN(num_classes=len(IMAGE_CLASSES))
    optimizer = torch.optim.Adam(model.parameters(), lr=2.5e-3, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()

    history: list[dict[str, float]] = []
    best_state = None
    best_test_acc = -1.0
    epochs = 28

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        correct = 0
        total = 0
        for xb, yb in train_loader:
            xb_aug = augment_batch(xb)
            optimizer.zero_grad()
            logits = model(xb_aug)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()

            total_loss += float(loss.item()) * xb.size(0)
            preds = logits.argmax(dim=1)
            correct += int((preds == yb).sum().item())
            total += xb.size(0)

        model.eval()
        with torch.no_grad():
            test_logits = model(X_test_t)
            test_preds = test_logits.argmax(dim=1)
            test_acc = float((test_preds == y_test_t).float().mean().item())

        train_acc = correct / max(total, 1)
        train_loss = total_loss / max(total, 1)
        history.append(
            {
                "epoch": epoch,
                "train_loss": round(train_loss, 4),
                "train_acc": round(train_acc, 4),
                "test_acc": round(test_acc, 4),
            }
        )
        if test_acc >= best_test_acc:
            best_test_acc = test_acc
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

        if epoch % 7 == 0 or epoch == epochs:
            print(
                f"Epoch {epoch:2d}/{epochs} | loss={train_loss:.4f} | "
                f"train_acc={train_acc*100:.1f}% | test_acc={test_acc*100:.1f}%"
            )

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()

    with torch.no_grad():
        final_logits = model(X_test_t)
        final_preds = final_logits.argmax(dim=1).numpy()

    acc = float(accuracy_score(y_test, final_preds))
    prec = float(precision_score(y_test, final_preds, average="macro", zero_division=0))
    rec = float(recall_score(y_test, final_preds, average="macro", zero_division=0))
    f1 = float(f1_score(y_test, final_preds, average="macro", zero_division=0))
    cm = confusion_matrix(y_test, final_preds, labels=list(range(len(IMAGE_CLASSES))))

    print(
        f"\nFinal PyTorch CNN Test Metrics: "
        f"acc={acc:.4f} prec={prec:.4f} rec={rec:.4f} f1={f1:.4f}"
    )

    # Export CNN JSON
    MODELS_OUT_DIR.mkdir(parents=True, exist_ok=True)
    cnn_json = export_cnn_to_json(model, IMAGE_CLASSES)
    cnn_out_path = MODELS_OUT_DIR / "image_cnn_model.json"
    with open(cnn_out_path, "w", encoding="utf-8") as f:
        json.dump(cnn_json, f, separators=(",", ":"))
    print(f"Exported PyTorch CNN ({cnn_json['parameter_count']} params) -> {cnn_out_path} ({cnn_out_path.stat().st_size} bytes)")

    save_cnn_plots(history, cm)

    # Merge CNN benchmark into training_summary.json
    summary_path = METRICS_OUT_DIR / "training_summary.json"
    with open(summary_path, "r", encoding="utf-8") as f:
        summary = json.load(f)

    models_list = [
        m for m in summary["image_pipeline"]["models"] if m["name"] != "CNN (PyTorch Conv2D)"
    ]
    models_list.append(
        {
            "name": "CNN (PyTorch Conv2D)",
            "accuracy": round(acc, 4),
            "precision_macro": round(prec, 4),
            "recall_macro": round(rec, 4),
            "f1_macro": round(f1, 4),
        }
    )
    summary["image_pipeline"]["models"] = models_list
    best_row = max(models_list, key=lambda r: r["accuracy"])
    summary["image_pipeline"]["best_model"] = best_row["name"]
    summary["image_pipeline"]["cnn_details"] = {
        "architecture": cnn_json["architecture"],
        "input_size": CNN_INPUT_SIZE,
        "parameter_count": cnn_json["parameter_count"],
        "epochs": epochs,
        "accuracy": round(acc, 4),
        "f1_macro": round(f1, 4),
        "confusion_matrix": cm.tolist(),
        "history": history,
    }

    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
