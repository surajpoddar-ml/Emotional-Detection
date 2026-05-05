from pathlib import Path
from typing import Any, Dict, Optional, Tuple
import torch

from src.config import DEFAULT_MODEL_PATH, NUM_CLASSES
from src.data.labels import EMOTION_NAMES
from src.model.cnn import EmotionCNN


def save_checkpoint(
    model: EmotionCNN,
    output_path: Path = DEFAULT_MODEL_PATH,
    epoch: int = 0,
    val_accuracy: float = 0.0,
    extra: Optional[Dict[str, Any]] = None,
) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload: Dict[str, Any] = {
        "state_dict": model.state_dict(),
        "num_classes": NUM_CLASSES,
        "emotion_names": EMOTION_NAMES,
        "epoch": int(epoch),
        "val_accuracy": float(val_accuracy),
    }
    if extra:
        payload.update(extra)
    torch.save(payload, output_path)
    return output_path


def load_checkpoint(
    checkpoint_path: Path = DEFAULT_MODEL_PATH,
    device: Optional[torch.device] = None,
) -> Tuple[EmotionCNN, Dict[str, Any]]:
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Model checkpoint not found: {checkpoint_path}")

    target_device = device if device is not None else torch.device("cpu")
    payload = torch.load(checkpoint_path, map_location=target_device, weights_only=True)
    num_classes = int(payload.get("num_classes", NUM_CLASSES))
    model = EmotionCNN(num_classes=num_classes)
    model.load_state_dict(payload["state_dict"])
    model.to(target_device)
    model.eval()
    return model, payload
