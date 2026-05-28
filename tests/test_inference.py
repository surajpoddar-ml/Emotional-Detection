import unittest
import numpy as np

from src.config import DEFAULT_MODEL_PATH, IMAGE_SIZE
from src.data.labels import EMOTION_NAMES
from src.vision.face_detector import FaceDetector, draw_face_box
from src.vision.predictor import EmotionPredictor
from src.vision.webcam import ProbabilitySmoother, process_camera_frame


class TestInference(unittest.TestCase):
    def test_face_detector_crop_and_draw(self) -> None:
        detector = FaceDetector()
        self.assertFalse(detector.cascade.empty())
        self.assertEqual(detector.detect_faces(np.zeros((0, 0), dtype=np.uint8)), [])

        frame = np.full((120, 160, 3), 180, dtype=np.uint8)
        crop = detector.crop_face(frame, (30, 20, 60, 60))
        self.assertEqual(crop.shape, (IMAGE_SIZE, IMAGE_SIZE))

        annotated = draw_face_box(frame.copy(), (30, 20, 60, 60), "Happy", 0.85)
        self.assertEqual(annotated.shape, frame.shape)
        self.assertFalse(np.array_equal(annotated, frame))

    def test_predictor_probabilities_and_details(self) -> None:
        predictor = EmotionPredictor(checkpoint_path=DEFAULT_MODEL_PATH)
        sample_face = np.full((64, 64, 3), 120, dtype=np.uint8)

        probs = predictor.predict_probabilities(sample_face)
        self.assertEqual(probs.shape, (len(EMOTION_NAMES),))
        self.assertAlmostEqual(float(probs.sum()), 1.0, places=4)

        details = predictor.predict_face_details(sample_face, box=(0, 0, 64, 64))
        self.assertIn(details.emotion, EMOTION_NAMES)
        self.assertGreaterEqual(details.confidence, 0.0)
        self.assertLessEqual(details.confidence, 1.0)
        self.assertEqual(set(details.probabilities.keys()), set(EMOTION_NAMES))

    def test_probability_smoother_and_camera_frame(self) -> None:
        smoother = ProbabilitySmoother(window_size=2)
        p1 = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
        p2 = np.array([0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
        smoother.push(p1)
        avg = smoother.push(p2)
        self.assertAlmostEqual(float(avg[0]), 0.5, places=5)
        self.assertAlmostEqual(float(avg[1]), 0.5, places=5)
        smoother.reset()
        self.assertEqual(len(smoother.window), 0)

        detector = FaceDetector()
        blank = np.zeros((100, 120, 3), dtype=np.uint8)
        out = process_camera_frame(blank, detector, predictor=None, mirror=True)
        self.assertEqual(out.shape, blank.shape)


if __name__ == "__main__":
    unittest.main()
