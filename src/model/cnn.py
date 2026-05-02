from typing import Dict, Tuple
import torch
import torch.nn as nn

from src.config import IMAGE_SIZE, NUM_CLASSES


def _conv_block(in_channels: int, out_channels: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
    )


class EmotionCNN(nn.Module):

    def __init__(self, num_classes: int = NUM_CLASSES, dropout: float = 0.4) -> None:
        super().__init__()
        self.features = nn.Sequential(
            _conv_block(1, 32),
            _conv_block(32, 32),
            nn.MaxPool2d(kernel_size=2),
            nn.Dropout2d(p=0.1),
            _conv_block(32, 64),
            _conv_block(64, 64),
            nn.MaxPool2d(kernel_size=2),
            nn.Dropout2d(p=0.15),
            _conv_block(64, 128),
            _conv_block(128, 128),
            nn.MaxPool2d(kernel_size=2),
            nn.Dropout2d(p=0.2),
            _conv_block(128, 256),
            nn.AdaptiveAvgPool2d((3, 3)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=dropout),
            nn.Linear(256 * 3 * 3, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout * 0.5),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        return self.classifier(x)


def count_parameters(model: nn.Module) -> int:
    return sum(param.numel() for param in model.parameters() if param.requires_grad)


def summarize_model(
    model: nn.Module, input_shape: Tuple[int, int, int, int] = (1, 1, IMAGE_SIZE, IMAGE_SIZE)
) -> Dict[str, object]:
    model.eval()
    with torch.no_grad():
        sample = torch.zeros(input_shape)
        output = model(sample)
    return {
        "model_name": model.__class__.__name__,
        "trainable_params": count_parameters(model),
        "input_shape": input_shape,
        "output_shape": tuple(output.shape),
    }


if __name__ == "__main__":
    net = EmotionCNN()
    info = summarize_model(net)
    print(f"Model: {info['model_name']}")
    print(f"Trainable parameters: {info['trainable_params']:,}")
    print(f"Input shape: {info['input_shape']} -> Output shape: {info['output_shape']}")
