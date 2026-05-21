from pathlib import Path
from typing import Optional, Tuple
import numpy as np
import torch

from src.config import DEFAULT_MODEL_PATH
from src.data.labels import EMOTION_NAMES
from src.data.preprocess import prepare_face_array
from src.model.checkpoint import load_checkpoint


class EmotionPredictor:

    def __init__(
        self,
        checkpoint_path: Path = DEFAULT_MODEL_PATH,
        device: Optional[torch.device] = None,
    ) -> None:
        self.device = device if device is not None else torch.device("cpu")
        self.model, payload = load_checkpoint(checkpoint_path, device=self.device)
        self.emotion_names = list(payload.get("emotion_names", EMOTION_NAMES))

    def predict_face(self, face_image: np.ndarray) -> Tuple[str, float]:
        probs = self.predict_probabilities(face_image)
        best_idx = int(np.argmax(probs))
        return self.emotion_names[best_idx], float(probs[best_idx])

    def predict_probabilities(self, face_image: np.ndarray) -> np.ndarray:
        tensor_input = torch.from_numpy(prepare_face_array(face_image)).unsqueeze(0).to(
            self.device
        )
        with torch.no_grad():
            logits = self.model(tensor_input)
            probs = torch.softmax(logits, dim=1).squeeze(0).cpu().numpy()
        return probs
