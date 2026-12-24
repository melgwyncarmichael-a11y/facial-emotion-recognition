from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"

CLASSES = ["happy", "sad", "surprise", "neutral"]
SPLITS = ["train", "validation", "test"]
CUTOFF = 0.60
PORT = 8530
MAX_UPLOAD_BYTES = 10 * 1024 * 1024
PATIENCE = 6  # epochs without a better validation score before training stops
