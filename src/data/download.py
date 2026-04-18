from pathlib import Path
from typing import Dict
import pandas as pd

from src.config import RAW_DATA_DIR

HF_BASE_URL = (
    "https://huggingface.co/api/datasets/abhilash88/fer2013-enhanced/parquet/default"
)
SPLITS = ("train", "validation", "test")

CSV_USAGE_MAP = {
    "Training": "train",
    "PublicTest": "validation",
    "PrivateTest": "test",
}


def download_fer2013(output_dir: Path = RAW_DATA_DIR, force: bool = False) -> Dict[str, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    saved_paths: Dict[str, Path] = {}

    for split in SPLITS:
        target_path = output_dir / f"{split}.parquet"
        if target_path.exists() and not force:
            saved_paths[split] = target_path
            continue

        url = f"{HF_BASE_URL}/{split}/0.parquet"
        print(f"Downloading FER-2013 {split} split from {url}...")
        df = pd.read_parquet(url)
        df.to_parquet(target_path, index=False)
        saved_paths[split] = target_path
        print(f"Saved {len(df)} rows to {target_path}")

    return saved_paths


def load_fer2013_splits(raw_dir: Path = RAW_DATA_DIR) -> Dict[str, pd.DataFrame]:
    csv_path = raw_dir / "fer2013.csv"
    if csv_path.exists():
        full_df = pd.read_csv(csv_path)
        splits: Dict[str, pd.DataFrame] = {}
        for usage_name, split_name in CSV_USAGE_MAP.items():
            subset = full_df[full_df["Usage"] == usage_name].copy()
            splits[split_name] = subset[["emotion", "pixels"]].reset_index(drop=True)
        return splits

    parquet_paths = download_fer2013(raw_dir)
    return {
        split: pd.read_parquet(path)[["emotion", "pixels"]].reset_index(drop=True)
        for split, path in parquet_paths.items()
    }


if __name__ == "__main__":
    paths = download_fer2013()
    for split_name, file_path in paths.items():
        print(f"{split_name}: {file_path}")
