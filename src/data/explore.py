from pathlib import Path
from typing import Dict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import IMAGE_SIZE, REPORTS_DIR
from src.data.download import load_fer2013_splits
from src.data.labels import EMOTION_LABELS, EMOTION_NAMES


def compute_class_distribution(splits: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for split_name, df in splits.items():
        counts = df["emotion"].value_counts().sort_index()
        for label_id, count in counts.items():
            rows.append(
                {
                    "split": split_name,
                    "emotion_id": int(label_id),
                    "emotion": EMOTION_LABELS[int(label_id)],
                    "count": int(count),
                }
            )
    return pd.DataFrame(rows)


def plot_class_distribution(
    summary_df: pd.DataFrame, output_path: Path = REPORTS_DIR / "class_distribution.png"
) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pivot = (
        summary_df.pivot(index="emotion", columns="split", values="count")
        .reindex(EMOTION_NAMES)
        .fillna(0)
    )

    ax = pivot[["train", "validation", "test"]].plot(
        kind="bar", figsize=(10, 5), width=0.75, color=["#2d6cdf", "#f29d35", "#3fa37c"]
    )
    ax.set_title("FER-2013 Emotion Class Distribution by Split", fontsize=13, pad=12)
    ax.set_xlabel("Emotion")
    ax.set_ylabel("Number of Images")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    plt.xticks(rotation=25, ha="right")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
    return output_path


def plot_sample_faces(
    train_df: pd.DataFrame,
    samples_per_class: int = 3,
    output_path: Path = REPORTS_DIR / "sample_faces.png",
) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    num_classes = len(EMOTION_LABELS)
    fig, axes = plt.subplots(
        num_classes, samples_per_class, figsize=(samples_per_class * 2.1, num_classes * 1.9)
    )

    for label_id in range(num_classes):
        subset = train_df[train_df["emotion"] == label_id].head(samples_per_class)
        for col_idx, (_, row) in enumerate(subset.iterrows()):
            ax = axes[label_id, col_idx]
            img = np.fromstring(row["pixels"], dtype=np.uint8, sep=" ").reshape(
                IMAGE_SIZE, IMAGE_SIZE
            )
            ax.imshow(img, cmap="gray")
            ax.axis("off")
            if col_idx == 0:
                ax.set_title(EMOTION_LABELS[label_id], fontsize=10, loc="left", pad=4)

    fig.suptitle("Sample FER-2013 Images Across Seven Emotions", fontsize=13, y=0.995)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def run_exploration() -> pd.DataFrame:
    splits = load_fer2013_splits()
    summary_df = compute_class_distribution(splits)
    pivot = summary_df.pivot(index="emotion", columns="split", values="count").reindex(
        EMOTION_NAMES
    )
    print("FER-2013 Split Counts:")
    print(pivot)
    print("\nTotal samples:", int(summary_df["count"].sum()))
    chart_path = plot_class_distribution(summary_df)
    print(f"Saved class distribution chart to {chart_path}")
    sample_path = plot_sample_faces(splits["train"])
    print(f"Saved sample faces grid to {sample_path}")
    return summary_df


if __name__ == "__main__":
    run_exploration()
