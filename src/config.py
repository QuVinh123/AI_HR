"""
config.py
=========
Central configuration for the AI HR: Resume–JD Semantic Matching System.
All paths, hyperparameters, and defaults are defined here.
"""

import os
from pathlib import Path

# ==============================================================================
# BASE PATHS
# ==============================================================================
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"

CV_FILE_PATH  = DATA_DIR / "Dữ liệu CV" / "Resume" / "Resume.csv"
JD_FILE_PATH  = DATA_DIR / "Dữ liệu JD" / "postings.csv"

# Output & artifact paths
OUTPUT_DIR    = BASE_DIR / "outputs"
MODEL_SAVE_DIR = BASE_DIR / "saved_models"
RESULTS_DIR   = BASE_DIR / "results"
CAREER_DOMAIN_MODEL_PATH = MODEL_SAVE_DIR / "career_domain_ranker.joblib"

for _dir in (OUTPUT_DIR, MODEL_SAVE_DIR, RESULTS_DIR):
    os.makedirs(_dir, exist_ok=True)

# ==============================================================================
# MODEL CONFIGURATION
# ==============================================================================
DEFAULT_SBERT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
MAX_SEQ_LENGTH = 256
RANDOM_SEED = 42


def has_model_checkpoint(path: str | Path) -> bool:
    """Check that a local SentenceTransformer directory has model weights."""
    directory = Path(path)
    return (directory / "modules.json").is_file() and any(
        (directory / filename).is_file()
        for filename in ("model.safetensors", "pytorch_model.bin")
    )

# ==============================================================================
# FINE-TUNING HYPERPARAMETERS
# ==============================================================================
TRAIN_BATCH_SIZE = 16
LEARNING_RATE    = 2e-5

# Sub-sample sizes for CPU-efficient training & evaluation
SAMPLE_CV_COUNT = 1000
SAMPLE_JD_COUNT = 5000

# ==============================================================================
# SCORING WEIGHTS
# ==============================================================================
DEFAULT_FIELD_WEIGHTS: dict[str, float] = {
    "skills":     0.50,
    "experience": 0.35,
    "summary":    0.15,
}
SEMANTIC_SCORE_WEIGHT = 0.85
YOE_SCORE_WEIGHT = 0.15

# SBERT cosine similarity practical range for rescaling
SBERT_COSINE_LOW  = 0.10   # near-unrelated texts
SBERT_COSINE_HIGH = 0.92   # near-identical texts

# YoE score boundaries
YOE_SCORE_FLOOR   = 25.0   # minimum YoE score when experience is below requirement
YOE_SCORE_NEUTRAL = 80.0   # score when JD has no explicit YoE requirement
YOE_SCORE_CAP     = 100.0  # maximum achievable YoE score

# Calibrated match score thresholds for fit levels
THRESHOLD_HIGH_FIT   = 72.0
THRESHOLD_MEDIUM_FIT = 48.0

