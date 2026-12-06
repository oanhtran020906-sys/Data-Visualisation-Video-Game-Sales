"""Chạy toàn bộ pipeline theo thứ tự: python -m src.run_all (từ thư mục gốc dự án)."""

import matplotlib

matplotlib.use("Agg")  # chạy không cần cửa sổ đồ họa; hình vẫn được lưu vào figures/

from src import data_preparation, genre_platform, pca_kmeans, robustness


def main():
    steps = [
        ("1. Chuẩn bị dữ liệu", data_preparation.main),
        ("2. RQ1-RQ2: K-means + PCA", pca_kmeans.main),
        ("3. RQ3: Genre / Platform", genre_platform.main),
        ("4. RQ4: Độ vững", robustness.main),
    ]
    for title, fn in steps:
        print("\n" + "=" * 78 + f"\n{title}\n" + "=" * 78)
        fn()


if __name__ == "__main__":
    main()
