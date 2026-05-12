import json
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.config import EVAL_METRICS_PATH, REPORTS_DIR, TRAINING_HISTORY_PATH
from src.data.labels import EMOTION_NAMES


def plot_training_curves(
    history: Dict[str, Any],
    output_path: Path = REPORTS_DIR / "training_curves.png",
) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    epochs = list(range(1, len(history["train_loss"]) + 1))

    fig, (ax_acc, ax_loss) = plt.subplots(1, 2, figsize=(12, 4.5))

    ax_acc.plot(epochs, history["train_acc"], marker="o", label="Train Accuracy", color="#2d6cdf")
    ax_acc.plot(epochs, history["val_acc"], marker="s", label="Val Accuracy", color="#e06d3b")
    ax_acc.set_title("Model Accuracy Across Epochs")
    ax_acc.set_xlabel("Epoch")
    ax_acc.set_ylabel("Accuracy")
    ax_acc.grid(linestyle="--", alpha=0.35)
    ax_acc.legend()

    ax_loss.plot(epochs, history["train_loss"], marker="o", label="Train Loss", color="#2d6cdf")
    ax_loss.plot(epochs, history["val_loss"], marker="s", label="Val Loss", color="#e06d3b")
    ax_loss.set_title("Model Loss Across Epochs")
    ax_loss.set_xlabel("Epoch")
    ax_loss.set_ylabel("Cross-Entropy Loss")
    ax_loss.grid(linestyle="--", alpha=0.35)
    ax_loss.legend()

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def plot_confusion_matrix(
    matrix: List[List[int]],
    labels: List[str] = EMOTION_NAMES,
    output_path: Path = REPORTS_DIR / "confusion_matrix.png",
) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cm = np.asarray(matrix, dtype=np.int64)
    row_sums = np.maximum(cm.sum(axis=1, keepdims=True), 1)
    cm_norm = cm / row_sums

    fig, ax = plt.subplots(figsize=(8.2, 6.8))
    im = ax.imshow(cm_norm, interpolation="nearest", cmap="Blues", vmin=0.0, vmax=1.0)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Recall Share")

    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=30, ha="right")
    ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted Emotion")
    ax.set_ylabel("True Emotion")
    ax.set_title("FER-2013 Test Confusion Matrix")

    for row_idx in range(cm.shape[0]):
        for col_idx in range(cm.shape[1]):
            value = cm_norm[row_idx, col_idx]
            count = cm[row_idx, col_idx]
            text_color = "white" if value > 0.5 else "#1a1a1a"
            ax.text(
                col_idx,
                row_idx,
                f"{count}\n({value * 100:.0f}%)",
                ha="center",
                va="center",
                color=text_color,
                fontsize=8,
            )

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def generate_all_report_plots(
    history_path: Path = TRAINING_HISTORY_PATH,
    metrics_path: Path = EVAL_METRICS_PATH,
) -> Dict[str, Path]:
    outputs: Dict[str, Path] = {}
    if history_path.exists():
        history = json.loads(history_path.read_text(encoding="utf-8"))
        outputs["training_curves"] = plot_training_curves(history)
    if metrics_path.exists():
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        outputs["confusion_matrix"] = plot_confusion_matrix(metrics["confusion_matrix"])
    return outputs


if __name__ == "__main__":
    generated = generate_all_report_plots()
    for name, path in generated.items():
        print(f"Generated {name}: {path}")
