import json
from pathlib import Path
from typing import Any, Dict, Optional, Tuple
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.config import (
    DEFAULT_MODEL_PATH,
    EARLY_STOPPING_PATIENCE,
    TRAINING_HISTORY_PATH,
    WEIGHT_DECAY,
)
from src.model.checkpoint import save_checkpoint
from src.model.cnn import EmotionCNN


def run_epoch(
    model: EmotionCNN,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: Optional[torch.optim.Optimizer] = None,
) -> Tuple[float, float]:
    is_training = optimizer is not None
    model.train(is_training)

    total_loss = 0.0
    correct = 0
    total = 0

    context = torch.enable_grad() if is_training else torch.no_grad()
    with context:
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)

            if is_training:
                optimizer.zero_grad()

            logits = model(images)
            loss = criterion(logits, labels)

            if is_training:
                loss.backward()
                optimizer.step()

            batch_size = labels.size(0)
            total_loss += float(loss.item()) * batch_size
            preds = logits.argmax(dim=1)
            correct += int((preds == labels).sum().item())
            total += batch_size

    avg_loss = total_loss / max(total, 1)
    accuracy = correct / max(total, 1)
    return avg_loss, accuracy


def fit_model(
    model: EmotionCNN,
    train_loader: DataLoader,
    val_loader: DataLoader,
    epochs: int,
    learning_rate: float,
    device: torch.device,
    checkpoint_path: Path = DEFAULT_MODEL_PATH,
    history_path: Path = TRAINING_HISTORY_PATH,
    patience: int = EARLY_STOPPING_PATIENCE,
    weight_decay: float = WEIGHT_DECAY,
) -> Dict[str, Any]:
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=learning_rate, weight_decay=weight_decay
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=2
    )

    history: Dict[str, Any] = {
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
        "lr": [],
        "best_epoch": 0,
        "best_val_acc": 0.0,
    }

    best_val_acc = 0.0
    epochs_without_improve = 0

    for epoch in range(1, epochs + 1):
        tr_loss, tr_acc = run_epoch(model, train_loader, criterion, device, optimizer)
        va_loss, va_acc = run_epoch(model, val_loader, criterion, device, optimizer=None)
        scheduler.step(va_loss)

        current_lr = float(optimizer.param_groups[0]["lr"])
        history["train_loss"].append(round(tr_loss, 5))
        history["train_acc"].append(round(tr_acc, 5))
        history["val_loss"].append(round(va_loss, 5))
        history["val_acc"].append(round(va_acc, 5))
        history["lr"].append(current_lr)

        print(
            f"Epoch {epoch:02d}/{epochs:02d} | "
            f"lr={current_lr:.6f} | "
            f"train_loss={tr_loss:.4f} train_acc={tr_acc:.4f} | "
            f"val_loss={va_loss:.4f} val_acc={va_acc:.4f}"
        )

        if va_acc > best_val_acc:
            best_val_acc = va_acc
            epochs_without_improve = 0
            history["best_epoch"] = epoch
            history["best_val_acc"] = round(best_val_acc, 5)
            save_checkpoint(
                model, output_path=checkpoint_path, epoch=epoch, val_accuracy=best_val_acc
            )
        else:
            epochs_without_improve += 1
            if epochs_without_improve >= patience:
                print(f"Early stopping triggered at epoch {epoch}.")
                break

    history_path.parent.mkdir(parents=True, exist_ok=True)
    history_path.write_text(json.dumps(history, indent=2), encoding="utf-8")
    return history
