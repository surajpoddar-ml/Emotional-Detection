import argparse
import random
import numpy as np
import torch

from src.config import (
    BATCH_SIZE,
    DEFAULT_MODEL_PATH,
    EPOCHS,
    LEARNING_RATE,
    RANDOM_SEED,
    TRAINING_HISTORY_PATH,
)
from src.data.dataset import create_dataloaders
from src.model.cnn import EmotionCNN, count_parameters
from src.training.trainer import fit_model


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train EmotionCNN on FER-2013.")
    parser.add_argument("--epochs", type=int, default=EPOCHS, help="Max training epochs")
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE, help="Batch size")
    parser.add_argument("--lr", type=float, default=LEARNING_RATE, help="Initial learning rate")
    parser.add_argument("--seed", type=int, default=RANDOM_SEED, help="Random seed")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    loaders = create_dataloaders(batch_size=args.batch_size)
    model = EmotionCNN().to(device)
    print(f"Model parameters: {count_parameters(model):,}")

    history = fit_model(
        model=model,
        train_loader=loaders["train"],
        val_loader=loaders["validation"],
        epochs=args.epochs,
        learning_rate=args.lr,
        device=device,
        checkpoint_path=DEFAULT_MODEL_PATH,
        history_path=TRAINING_HISTORY_PATH,
    )
    print(
        f"Training finished. Best val_acc={history['best_val_acc']:.4f} "
        f"at epoch {history['best_epoch']}."
    )


if __name__ == "__main__":
    main()
