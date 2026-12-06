"""Run the entire pipeline in order: python -m src.run_all (from the project root directory)."""

import matplotlib

matplotlib.use("Agg")  # Run without opening a graphical window; figures are still saved to figures/

from src import data_preparation, genre_platform, pca_kmeans, robustness


def main():
    steps = [
        ("1. Data Preparation", data_preparation.main),
        ("2. RQ1-RQ2: K-means + PCA", pca_kmeans.main),
        ("3. RQ3: Genre / Platform", genre_platform.main),
        ("4. RQ4: Robustness Analysis", robustness.main),
    ]
    for title, fn in steps:
        print("\n" + "=" * 78 + f"\n{title}\n" + "=" * 78)
        fn()


if __name__ == "__main__":
    main()