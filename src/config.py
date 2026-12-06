"""Cấu hình dùng chung cho toàn bộ pipeline (đường dẫn + tham số phân tích)."""

from pathlib import Path

# Thư mục gốc của dự án (src/ nằm ngay dưới gốc) -> chạy từ đâu cũng đúng đường dẫn
PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_RAW = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED = PROJECT_ROOT / "data" / "processed"
FIGURES_DIR = PROJECT_ROOT / "figures"

RAW_DATA_PATH = DATA_RAW / "vgsales.csv"

# Tham số phân tích
SELECTED_K = 2             # số cụm K-means
RANDOM_STATE = 42
MIN_TITLES_BASELINE = 10   # ngưỡng số game tối thiểu của baseline (RQ1-RQ3)
