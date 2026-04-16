from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"

DEFAULT_MODEL_PATH = MODELS_DIR / "emotion_cnn.pt"
TRAINING_HISTORY_PATH = MODELS_DIR / "training_history.json"
EVAL_METRICS_PATH = REPORTS_DIR / "evaluation_metrics.json"

IMAGE_SIZE = 48
NUM_CLASSES = 7

BATCH_SIZE = 128
EPOCHS = 18
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
EARLY_STOPPING_PATIENCE = 5
RANDOM_SEED = 42
