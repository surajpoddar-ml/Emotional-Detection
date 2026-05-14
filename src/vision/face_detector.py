from pathlib import Path
from typing import List, Optional, Tuple
import cv2
import numpy as np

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
