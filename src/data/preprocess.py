from typing import Optional, Tuple
import cv2
import numpy as np
import pandas as pd

from src.config import IMAGE_SIZE


def parse_pixel_string(pixel_str: str, image_size: int = IMAGE_SIZE) -> np.ndarray:
    pixels = np.fromstring(pixel_str, dtype=np.uint8, sep=" ")
    expected = image_size * image_size
    if pixels.size != expected:
        raise ValueError(f"Expected {expected} pixels, got {pixels.size}")
    return pixels.reshape(image_size, image_size)


def dataframe_to_arrays(
    df: pd.DataFrame, image_size: int = IMAGE_SIZE
) -> Tuple[np.ndarray, np.ndarray]:
    images = np.stack(
        [parse_pixel_string(p, image_size=image_size) for p in df["pixels"]], axis=0
    )
    labels = df["emotion"].to_numpy(dtype=np.int64).copy()
    return images, labels


def normalize_images(images: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(images, dtype=np.float32) / 255.0


def prepare_face_array(face_image: np.ndarray, image_size: int = IMAGE_SIZE) -> np.ndarray:
    if face_image.ndim == 3:
        gray = cv2.cvtColor(face_image, cv2.COLOR_BGR2GRAY)
    else:
        gray = face_image
    resized = cv2.resize(gray, (image_size, image_size), interpolation=cv2.INTER_AREA)
    normalized = normalize_images(resized)
    return normalized[np.newaxis, :, :]


def augment_face_image(
    image: np.ndarray, rng: Optional[np.random.Generator] = None
) -> np.ndarray:
    generator = rng if rng is not None else np.random.default_rng()
    aug = image.copy()

    if generator.random() < 0.5:
        aug = np.fliplr(aug).copy()

    h, w = aug.shape
    pad = int(generator.integers(0, 5))
    if pad > 0:
        top = int(generator.integers(0, pad + 1))
        left = int(generator.integers(0, pad + 1))
        crop = aug[top : h - (pad - top), left : w - (pad - left)]
        aug = cv2.resize(crop, (w, h), interpolation=cv2.INTER_LINEAR)

    alpha = float(generator.uniform(0.9, 1.1))
    beta = float(generator.uniform(-0.08, 0.08))
    aug = np.clip(aug * alpha + beta, 0.0, 1.0).astype(np.float32)
    return aug
