from typing import Dict, List, Tuple

EMOTION_LABELS: Dict[int, str] = {
    0: "Angry",
    1: "Disgust",
    2: "Fear",
    3: "Happy",
    4: "Sad",
    5: "Surprise",
    6: "Neutral",
}

EMOTION_NAMES: List[str] = [EMOTION_LABELS[i] for i in range(len(EMOTION_LABELS))]
LABEL_TO_INDEX: Dict[str, int] = {name.lower(): idx for idx, name in EMOTION_LABELS.items()}

EMOTION_BGR_COLORS: Dict[str, Tuple[int, int, int]] = {
    "Angry": (59, 68, 224),
    "Disgust": (74, 163, 76),
    "Fear": (180, 92, 146),
    "Happy": (64, 196, 98),
    "Sad": (219, 134, 65),
    "Surprise": (46, 179, 245),
    "Neutral": (160, 160, 160),
}

EMOTION_HEX_COLORS: Dict[str, str] = {
    "Angry": "#e0443b",
    "Disgust": "#4ca34a",
    "Fear": "#925cb4",
    "Happy": "#62c440",
    "Sad": "#4186db",
    "Surprise": "#f5b32e",
    "Neutral": "#a0a0a0",
}


def get_emotion_name(label_id: int) -> str:
    if label_id not in EMOTION_LABELS:
        raise ValueError(f"Unknown emotion class ID: {label_id}")
    return EMOTION_LABELS[label_id]
