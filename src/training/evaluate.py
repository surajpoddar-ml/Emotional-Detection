import json
from pathlib import Path
from typing import Any, Dict, List, Tuple
import numpy as np
import torch
from torch.utils.data import DataLoader

from src.config import BATCH_SIZE, DEFAULT_MODEL_PATH, EVAL_METRICS_PATH, NUM_CLASSES
from src.data.dataset import FER2013Dataset
from src.data.download import load_fer2013_splits
from src.data.labels import EMOTION_NAMES
from src.model.checkpoint import load_checkpoint
from src.utils.visualization import generate_all_report_plots


def collect_predictions(
    model: torch.nn.Module, loader: DataLoader, device: torch.device
) -> Tuple[np.ndarray, np.ndarray]:
    model.eval()
    all_targets: List[np.ndarray] = []
    all_preds: List[np.ndarray] = []

    with torch.no_grad():
        for images, labels in loader:
            logits = model(images.to(device))
            preds = logits.argmax(dim=1).cpu().numpy()
            all_targets.append(labels.numpy())
            all_preds.append(preds)

    return np.concatenate(all_targets), np.concatenate(all_preds)


def compute_confusion_matrix(
    y_true: np.ndarray, y_pred: np.ndarray, num_classes: int = NUM_CLASSES
) -> np.ndarray:
    matrix = np.zeros((num_classes, num_classes), dtype=np.int64)
    for true_label, pred_label in zip(y_true, y_pred):
        matrix[int(true_label), int(pred_label)] += 1
    return matrix


def compute_classification_metrics(matrix: np.ndarray) -> Dict[str, Any]:
    total = int(matrix.sum())
    correct = int(np.trace(matrix))
    overall_acc = correct / max(total, 1)

    per_class = {}
    f1_scores = []
    for idx, emotion in enumerate(EMOTION_NAMES):
        tp = int(matrix[idx, idx])
        fp = int(matrix[:, idx].sum() - tp)
        fn = int(matrix[idx, :].sum() - tp)
        support = int(matrix[idx, :].sum())
        precision = tp / max(tp + fp, 1)
        recall = tp / max(tp + fn, 1)
        f1 = (2 * precision * recall) / max(precision + recall, 1e-8)
        f1_scores.append(f1)
        per_class[emotion] = {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "support": support,
        }

    return {
        "test_samples": total,
        "test_accuracy": round(overall_acc, 4),
        "macro_f1": round(float(np.mean(f1_scores)), 4),
        "per_class": per_class,
        "confusion_matrix": matrix.tolist(),
    }


def evaluate_model(
    checkpoint_path: Path = DEFAULT_MODEL_PATH,
    metrics_path: Path = EVAL_METRICS_PATH,
    batch_size: int = BATCH_SIZE,
) -> Dict[str, Any]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, payload = load_checkpoint(checkpoint_path, device=device)

    splits = load_fer2013_splits()
    test_ds = FER2013Dataset.from_dataframe(splits["test"], augment=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    y_true, y_pred = collect_predictions(model, test_loader, device)
    matrix = compute_confusion_matrix(y_true, y_pred)
    metrics = compute_classification_metrics(matrix)
    metrics["best_val_epoch"] = int(payload.get("epoch", 0))
    metrics["best_val_accuracy"] = round(float(payload.get("val_accuracy", 0.0)), 4)

    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print(f"Test samples: {metrics['test_samples']}")
    print(f"Test accuracy: {metrics['test_accuracy']:.4f} | Macro F1: {metrics['macro_f1']:.4f}")
    for emotion, stats in metrics["per_class"].items():
        print(
            f"  {emotion:<9s} P={stats['precision']:.3f} R={stats['recall']:.3f} "
            f"F1={stats['f1']:.3f} (n={stats['support']})"
        )
    generate_all_report_plots(metrics_path=metrics_path)
    return metrics


if __name__ == "__main__":
    evaluate_model()
