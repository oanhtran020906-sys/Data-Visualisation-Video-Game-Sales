"""Shared configuration for the entire pipeline (paths + analysis parameters)."""

from pathlib import Path

# Project root directory (src/ sits directly under the root)
PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_RAW = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED = PROJECT_ROOT / "data" / "processed"
FIGURES_DIR = PROJECT_ROOT / "figures"

RAW_DATA_PATH = DATA_RAW / "vgsales.csv"

# Analysis parameters
SELECTED_K = 2             # number of K-means clusters
RANDOM_STATE = 42
MIN_TITLES_BASELINE = 10   # minimum title count threshold for baseline (RQ1-RQ3)