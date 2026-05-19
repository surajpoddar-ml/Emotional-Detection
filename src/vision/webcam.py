from collections import deque
from typing import Deque, Optional
import cv2
import numpy as np

from src.vision.face_detector import FaceDetector


class ProbabilitySmoother:

    def __init__(self, window_size: int = 5) -> None:
        if window_size < 1:
            raise ValueError("window_size must be at least 1")
        self.window: Deque[np.ndarray] = deque(maxlen=window_size)

    def push(self, probabilities: np.ndarray) -> np.ndarray:
        self.window.append(np.asarray(probabilities, dtype=np.float32))
        stacked = np.stack(list(self.window), axis=0)
        return stacked.mean(axis=0)

    def reset(self) -> None:
        self.window.clear()


def open_camera(camera_index: int = 0) -> cv2.VideoCapture:
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open webcam at index {camera_index}")
    return cap


def process_camera_frame(
    frame: np.ndarray,
    detector: FaceDetector,
    mirror: bool = True,
) -> np.ndarray:
    output = cv2.flip(frame, 1) if mirror else frame.copy()
    for x, y, w, h in detector.detect_faces(output):
        cv2.rectangle(output, (x, y), (x + w, y + h), (64, 196, 98), 2)
    return output


def run_webcam_preview(
    camera_index: int = 0,
    window_name: str = "Facial Emotion Detection",
    mirror: bool = True,
) -> None:
    detector = FaceDetector()
    cap = open_camera(camera_index)
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            annotated = process_camera_frame(frame, detector, mirror=mirror)
            cv2.imshow(window_name, annotated)
            if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    run_webcam_preview()
