from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
import torch

from src.config import DEFAULT_MODEL_PATH
from src.data.labels import EMOTION_NAMES
from src.data.preprocess import prepare_face_array
from src.model.checkpoint import load_checkpoint
from src.vision.face_detector import FaceBox, FaceDetector, draw_face_box


@dataclass
class FacePrediction:

    box: FaceBox
    emotion: str
    confidence: float
    probabilities: Dict[str, float]


class EmotionPredictor:

    def __init__(
        self,
        checkpoint_path: Path = DEFAULT_MODEL_PATH,
        device: Optional[torch.device] = None,
    ) -> None:
        self.device = device if device is not None else torch.device("cpu")
        self.model, payload = load_checkpoint(checkpoint_path, device=self.device)
        self.emotion_names = list(payload.get("emotion_names", EMOTION_NAMES))

    def predict_probabilities(self, face_image: np.ndarray) -> np.ndarray:
        tensor_input = torch.from_numpy(prepare_face_array(face_image)).unsqueeze(0).to(
            self.device
        )
        with torch.no_grad():
            logits = self.model(tensor_input)
            probs = torch.softmax(logits, dim=1).squeeze(0).cpu().numpy()
        return probs

    def predict_face(self, face_image: np.ndarray) -> Tuple[str, float]:
        probs = self.predict_probabilities(face_image)
        best_idx = int(np.argmax(probs))
        return self.emotion_names[best_idx], float(probs[best_idx])

    def predict_face_details(
        self, face_image: np.ndarray, box: FaceBox = (0, 0, 48, 48)
    ) -> FacePrediction:
        probs = self.predict_probabilities(face_image)
        best_idx = int(np.argmax(probs))
        prob_map = {
            name: round(float(score), 4)
            for name, score in zip(self.emotion_names, probs)
        }
        return FacePrediction(
            box=box,
            emotion=self.emotion_names[best_idx],
            confidence=round(float(probs[best_idx]), 4),
            probabilities=prob_map,
        )

    def predict_image(
        self,
        image: np.ndarray,
        detector: Optional[FaceDetector] = None,
        draw_boxes: bool = True,
    ) -> Tuple[np.ndarray, List[FacePrediction]]:
        face_detector = detector if detector is not None else FaceDetector()
        annotated = image.copy()
        detections = face_detector.detect_and_crop(annotated)
        predictions: List[FacePrediction] = []

        for box, crop in detections:
            result = self.predict_face_details(crop, box=box)
            predictions.append(result)
            if draw_boxes:
                draw_face_box(annotated, box, result.emotion, result.confidence)

        return annotated, predictions
