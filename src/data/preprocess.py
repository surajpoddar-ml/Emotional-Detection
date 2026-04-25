from typing import Tuple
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
