from pathlib import Path
from typing import List, Optional, Tuple
import cv2
import numpy as np

from src.config import IMAGE_SIZE
from src.data.labels import EMOTION_BGR_COLORS

FaceBox = Tuple[int, int, int, int]


class FaceDetector:

    def __init__(
        self,
        cascade_path: Optional[Path] = None,
        scale_factor: float = 1.15,
        min_neighbors: int = 5,
        min_size: Tuple[int, int] = (40, 40),
    ) -> None:
        resolved = (
            str(cascade_path)
            if cascade_path is not None
            else str(Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml")
        )
        self.cascade = cv2.CascadeClassifier(resolved)
        if self.cascade.empty():
            raise RuntimeError(f"Failed to load Haar cascade XML from {resolved}")
        self.scale_factor = scale_factor
        self.min_neighbors = min_neighbors
        self.min_size = min_size

    def detect_faces(self, image: np.ndarray) -> List[FaceBox]:
        if image is None or image.size == 0:
            return []
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
        equalized = cv2.equalizeHist(gray)
        detections = self.cascade.detectMultiScale(
            equalized,
            scaleFactor=self.scale_factor,
            minNeighbors=self.min_neighbors,
            minSize=self.min_size,
        )
        if len(detections) == 0:
            return []
        boxes = [(int(x), int(y), int(w), int(h)) for (x, y, w, h) in detections]
        boxes.sort(key=lambda b: b[2] * b[3], reverse=True)
        return boxes

    @staticmethod
    def crop_face(
        image: np.ndarray,
        box: FaceBox,
        margin: float = 0.08,
        target_size: int = IMAGE_SIZE,
    ) -> np.ndarray:
        img_h, img_w = image.shape[:2]
        x, y, w, h = box
        pad_x = int(w * margin)
        pad_y = int(h * margin)

        x1 = max(0, x - pad_x)
        y1 = max(0, y - pad_y)
        x2 = min(img_w, x + w + pad_x)
        y2 = min(img_h, y + h + pad_y)

        crop = image[y1:y2, x1:x2]
        if crop.ndim == 3:
            crop = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        return cv2.resize(crop, (target_size, target_size), interpolation=cv2.INTER_AREA)

    def detect_and_crop(
        self, image: np.ndarray, margin: float = 0.08, target_size: int = IMAGE_SIZE
    ) -> List[Tuple[FaceBox, np.ndarray]]:
        boxes = self.detect_faces(image)
        return [
            (box, self.crop_face(image, box, margin=margin, target_size=target_size))
            for box in boxes
        ]


def draw_face_box(
    frame: np.ndarray,
    box: FaceBox,
    emotion: str,
    confidence: float,
    color: Optional[Tuple[int, int, int]] = None,
) -> np.ndarray:
    x, y, w, h = box
    box_color = color if color is not None else EMOTION_BGR_COLORS.get(emotion, (0, 200, 120))
    cv2.rectangle(frame, (x, y), (x + w, y + h), box_color, 2)

    caption = f"{emotion} {confidence * 100:.1f}%"
    (text_w, text_h), baseline = cv2.getTextSize(
        caption, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2
    )
    label_y = max(y - 8, text_h + 10)
    cv2.rectangle(
        frame,
        (x, label_y - text_h - baseline - 4),
        (x + text_w + 10, label_y + 2),
        box_color,
        cv2.FILLED,
    )
    cv2.putText(
        frame,
        caption,
        (x + 5, label_y - 4),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    return frame
