# src/config.py
from pathlib import Path

# Tự động tìm thư mục gốc của dự án (chứa thư mục 'data' và 'src')
ROOT_DIR = Path(__file__).resolve().parents[1]

# Đường dẫn dữ liệu
RAW_DATA_PATH = ROOT_DIR / "data" / "raw" / "vgsales.csv"
PROCESSED_DIR = ROOT_DIR / "data" / "processed"

GAMES_CLEAN_PATH = PROCESSED_DIR / "games_clean.csv"
PUBLISHERS_ALL_PATH = PROCESSED_DIR / "publishers_all.csv"
PUBLISHERS_MIN10_PATH = PROCESSED_DIR / "publishers_min10.csv"

# Đường dẫn lưu biểu đồ (khớp với thư mục figures/ có sẵn trong repo)
FIGURES_RQ1_RQ2_DIR = ROOT_DIR / "figures" / "rq1_rq2"

# Tham số thực nghiệm toàn cục
SELECTED_K = 2
RANDOM_STATE = 42
MIN_TITLES_BASELINE = 10

# Thêm vào cuối src/config.py
FIGURES_RQ3_DIR = ROOT_DIR / "figures" / "rq3_clr_hierarchical"
FIGURES_RQ4_DIR = ROOT_DIR / "figures" / "rq4_temporal_evolution"