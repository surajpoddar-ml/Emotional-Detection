from pathlib import Path
from typing import Dict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src.config import REPORTS_DIR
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
    return summary_df


if __name__ == "__main__":
    run_exploration()
