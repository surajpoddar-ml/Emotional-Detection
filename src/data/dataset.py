from typing import Dict, Optional, Tuple
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from src.config import BATCH_SIZE, RANDOM_SEED
from src.data.download import load_fer2013_splits
from src.data.preprocess import augment_face_image, dataframe_to_arrays, normalize_images


class FER2013Dataset(Dataset):

    def __init__(
        self,
        images: np.ndarray,
        labels: np.ndarray,
        augment: bool = False,
        seed: int = RANDOM_SEED,
    ) -> None:
        self.images = normalize_images(images)
        self.labels = np.ascontiguousarray(labels, dtype=np.int64)
        self.augment = augment
        self.rng = np.random.default_rng(seed)

    @classmethod
    def from_dataframe(
        cls, df: pd.DataFrame, augment: bool = False, seed: int = RANDOM_SEED
    ) -> "FER2013Dataset":
        images, labels = dataframe_to_arrays(df)
        return cls(images=images, labels=labels, augment=augment, seed=seed)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        img = self.images[idx]
        if self.augment:
            img = augment_face_image(img, rng=self.rng)
        tensor_img = torch.from_numpy(img[np.newaxis, :, :].copy())
        tensor_label = torch.tensor(int(self.labels[idx]), dtype=torch.long)
        return tensor_img, tensor_label


def create_dataloaders(
    batch_size: int = BATCH_SIZE,
    num_workers: int = 0,
    splits: Optional[Dict[str, pd.DataFrame]] = None,
) -> Dict[str, DataLoader]:
    data_splits = splits if splits is not None else load_fer2013_splits()
    datasets = {
        "train": FER2013Dataset.from_dataframe(data_splits["train"], augment=True),
        "validation": FER2013Dataset.from_dataframe(data_splits["validation"], augment=False),
        "test": FER2013Dataset.from_dataframe(data_splits["test"], augment=False),
    }
    return {
        name: DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=(name == "train"),
            num_workers=num_workers,
        )
        for name, ds in datasets.items()
    }
