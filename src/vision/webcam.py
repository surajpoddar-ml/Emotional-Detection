import argparse
from collections import deque
from pathlib import Path
import time
from typing import Deque, Optional
import cv2
import numpy as np

from src.config import DEFAULT_MODEL_PATH
from src.vision.face_detector import FaceDetector, draw_face_box
from src.vision.predictor import EmotionPredictor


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


def compute_fps(prev_time: float, now_time: float) -> float:
    delta = max(now_time - prev_time, 1e-6)
    return 1.0 / delta


def draw_fps_badge(frame: np.ndarray, fps: float) -> np.ndarray:
    cv2.putText(
        frame,
        f"FPS: {fps:.1f}  (Press Q or ESC to quit)",
        (12, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (245, 245, 245),
        2,
        cv2.LINE_AA,
    )
    return frame


def process_camera_frame(
    frame: np.ndarray,
    detector: FaceDetector,
    predictor: Optional[EmotionPredictor] = None,
    smoother: Optional[ProbabilitySmoother] = None,
    mirror: bool = True,
) -> np.ndarray:
    output = cv2.flip(frame, 1) if mirror else frame.copy()
    detections = detector.detect_and_crop(output)

    if not detections:
        if smoother is not None:
            smoother.reset()
        return output

    for idx, (box, crop) in enumerate(detections):
        if predictor is None:
            x, y, w, h = box
            cv2.rectangle(output, (x, y), (x + w, y + h), (64, 196, 98), 2)
            continue

        probs = predictor.predict_probabilities(crop)
        if smoother is not None and idx == 0:
            probs = smoother.push(probs)
        best_idx = int(np.argmax(probs))
        emotion = predictor.emotion_names[best_idx]
        confidence = float(probs[best_idx])
        draw_face_box(output, box, emotion, confidence)

    return output


def run_webcam_preview(
    camera_index: int = 0,
    checkpoint_path: Path = DEFAULT_MODEL_PATH,
    window_name: str = "Facial Emotion Detection",
    mirror: bool = True,
    smooth_frames: int = 5,
) -> None:
    detector = FaceDetector()
    predictor = EmotionPredictor(checkpoint_path=checkpoint_path)
    smoother = ProbabilitySmoother(window_size=smooth_frames)
    cap = open_camera(camera_index)
    prev_time = time.perf_counter()

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            now_time = time.perf_counter()
            fps = compute_fps(prev_time, now_time)
            prev_time = now_time

            annotated = process_camera_frame(
                frame, detector, predictor=predictor, smoother=smoother, mirror=mirror
            )
            draw_fps_badge(annotated, fps)
            cv2.imshow(window_name, annotated)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break
            if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Live webcam facial emotion detection.")
    parser.add_argument("--camera", type=int, default=0, help="Webcam device index")
    parser.add_argument("--no-mirror", action="store_true", help="Disable horizontal flip")
    parser.add_argument(
        "--smooth-frames", type=int, default=5, help="Frames to smooth predictions"
    )
    args = parser.parse_args()
    run_webcam_preview(
        camera_index=args.camera,
        mirror=not args.no_mirror,
        smooth_frames=args.smooth_frames,
    )
