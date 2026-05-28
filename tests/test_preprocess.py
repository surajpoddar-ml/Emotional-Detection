import unittest
import numpy as np
import pandas as pd

from src.config import IMAGE_SIZE
from src.data.dataset import FER2013Dataset
from src.data.labels import EMOTION_NAMES, get_emotion_name
from src.data.preprocess import (
    augment_face_image,
    dataframe_to_arrays,
    normalize_images,
    parse_pixel_string,
    prepare_face_array,
)


class TestPreprocess(unittest.TestCase):
    def test_parse_pixel_string_shape_and_values(self) -> None:
        raw = " ".join(str(i % 256) for i in range(IMAGE_SIZE * IMAGE_SIZE))
        arr = parse_pixel_string(raw)
        self.assertEqual(arr.shape, (IMAGE_SIZE, IMAGE_SIZE))
        self.assertEqual(arr.dtype, np.uint8)
        self.assertEqual(int(arr[0, 0]), 0)
        self.assertEqual(int(arr[0, 1]), 1)

    def test_parse_pixel_string_rejects_bad_length(self) -> None:
        with self.assertRaises(ValueError):
            parse_pixel_string("1 2 3 4")

    def test_normalize_and_prepare_face_array(self) -> None:
        bgr = np.full((80, 80, 3), 255, dtype=np.uint8)
        prepared = prepare_face_array(bgr)
        self.assertEqual(prepared.shape, (1, IMAGE_SIZE, IMAGE_SIZE))
        self.assertEqual(prepared.dtype, np.float32)
        self.assertAlmostEqual(float(prepared.max()), 1.0, places=5)

    def test_augment_preserves_shape_and_bounds(self) -> None:
        img = np.linspace(0.0, 1.0, IMAGE_SIZE * IMAGE_SIZE, dtype=np.float32).reshape(
            IMAGE_SIZE, IMAGE_SIZE
        )
        aug = augment_face_image(img, rng=np.random.default_rng(7))
        self.assertEqual(aug.shape, (IMAGE_SIZE, IMAGE_SIZE))
        self.assertGreaterEqual(float(aug.min()), 0.0)
        self.assertLessEqual(float(aug.max()), 1.0)

    def test_dataset_and_label_mapping(self) -> None:
        raw = " ".join(["128"] * (IMAGE_SIZE * IMAGE_SIZE))
        df = pd.DataFrame({"emotion": [3, 6], "pixels": [raw, raw]})
        images, labels = dataframe_to_arrays(df)
        self.assertEqual(images.shape, (2, IMAGE_SIZE, IMAGE_SIZE))
        self.assertEqual(labels.tolist(), [3, 6])

        ds = FER2013Dataset.from_dataframe(df, augment=False)
        tensor_x, tensor_y = ds[0]
        self.assertEqual(tuple(tensor_x.shape), (1, IMAGE_SIZE, IMAGE_SIZE))
        self.assertEqual(int(tensor_y.item()), 3)
        self.assertEqual(len(EMOTION_NAMES), 7)
        self.assertEqual(get_emotion_name(3), "Happy")


if __name__ == "__main__":
    unittest.main()
