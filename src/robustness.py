"""
robustness.py
Mục tiêu (RQ4): Kiểm tra độ vững vàng của các nhóm nhà phát hành theo:
  1. Thuật toán phân cụm: K-means vs. Hierarchical Clustering (Ward) + ARI.
  2. Phép biến đổi dữ liệu: Raw Shares vs. StandardScaler vs. CLR.
  3. Ngưỡng số game tối thiểu: >= 5, >= 10, >= 20 game.
  4. Giai đoạn thời gian: Pre-2000 (<2000), 2000-2008, 2009 onwards (>=2009).
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import adjusted_rand_score
from scipy.cluster.hierarchy import dendrogram, linkage

from src.config import (
    DATA_PROCESSED,
    FIGURES_DIR,
    SELECTED_K,
)


def main():
    # ------------------------------------------------------------------------------
    # 1. Nạp dữ liệu & chuẩn hóa hàm tiện ích
    # ------------------------------------------------------------------------------
    CLEAN_GAMES_PATH = DATA_PROCESSED / "games_clean.csv"

    REGION_COLS = ["NA_Sales", "EU_Sales", "JP_Sales", "Other_Sales"]
    SHARE_COLS = ["NA_Share", "EU_Share", "JP_Share", "Other_Share"]
    print(f"SELECTED_K = {SELECTED_K}")

    if os.path.exists(CLEAN_GAMES_PATH):
        games_df = pd.read_csv(CLEAN_GAMES_PATH)
        print(f"Đã nạp dữ liệu game sạch từ: {CLEAN_GAMES_PATH} ({len(games_df):,} dòng)")
    else:
        raise FileNotFoundError("Chưa có data/processed/games_clean.csv. Hãy chạy bước 1 (data_preparation) trước.")

    pub_col = "Publisher_clean" if "Publisher_clean" in games_df.columns else "Publisher"
    if "Total_Region_Sales" not in games_df.columns:
        games_df["Total_Region_Sales"] = games_df[REGION_COLS].sum(axis=1)

    OUTPUT_DIR = DATA_PROCESSED / "rq4"          # bảng kết quả (.csv)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(FIGURES_DIR, exist_ok=True)       # hình (.png)


    def build_publisher_table(df_in, min_games=10):
        agg = (
            df_in.groupby(pub_col, as_index=False)
            .agg(
                num_games=("Name", "count"),
                unique_titles=("Name", "nunique"),
                NA_Sales=("NA_Sales", "sum"),
                EU_Sales=("EU_Sales", "sum"),
                JP_Sales=("JP_Sales", "sum"),
                Other_Sales=("Other_Sales", "sum"),
                Total_Region_Sales=("Total_Region_Sales", "sum"),
            )
            .rename(columns={pub_col: "Publisher"})
        )
        agg = agg[agg["Total_Region_Sales"] > 0].copy()
        for r_c, s_c in zip(REGION_COLS, SHARE_COLS):
            agg[s_c] = agg[r_c] / agg["Total_Region_Sales"]
        if min_games is not None and min_games > 0:
            agg = agg[agg["unique_titles"] >= min_games].copy()      # đếm theo TÊN GAME KHÁC NHAU
        return agg.sort_values("Total_Region_Sales", ascending=False).reset_index(drop=True)


    def clr_transform(share_matrix, eps=1e-4):
        """Centered Log-Ratio (CLR) cho dữ liệu tỷ trọng có giá trị 0."""
        clipped = np.clip(share_matrix, eps, 1.0)
        renorm = clipped / clipped.sum(axis=1, keepdims=True)
        log_x = np.log(renorm)
        return log_x - log_x.mean(axis=1, keepdims=True)


    def run_kmeans(X_mat, k=SELECTED_K):
        model = KMeans(n_clusters=k, random_state=42, n_init=20)
        return model.fit_predict(X_mat)


    def run_hierarchical(X_mat, k=SELECTED_K):
        model = AgglomerativeClustering(n_clusters=k, metric="euclidean", linkage="ward")
        return model.fit_predict(X_mat)

    def relabel_by_jp(labels, jp_share):
        """Đánh số lại cụm: 0 = cụm có JP_Share trung bình thấp nhất (để C0/C1 nhất quán giữa các lần chạy)."""
        order = pd.Series(jp_share).groupby(labels).mean().sort_values().index
        mapping = {old: new for new, old in enumerate(order)}
        return np.array([mapping[l] for l in labels])

    # ------------------------------------------------------------------------------
    # 2. RQ4A: K-means vs. Hierarchical Clustering (trên baseline >= 10 game)
    # ------------------------------------------------------------------------------
    pub_base = build_publisher_table(games_df, min_games=10)
    X_base = pub_base[SHARE_COLS].values

    km_base_labels = run_kmeans(X_base, k=SELECTED_K)
    hc_base_labels = run_hierarchical(X_base, k=SELECTED_K)
    ari_km_hc = adjusted_rand_score(km_base_labels, hc_base_labels)

    print("\n--- RQ4A: K-MEANS VS. HIERARCHICAL CLUSTERING (BASELINE >= 10 GAME) ---")
    print(f"Adjusted Rand Index (ARI) giữa K-means và Hierarchical (Ward): {ari_km_hc:.4f}")
    crosstab_km_hc = pd.crosstab(
        pd.Series(km_base_labels, name="KMeans_Cluster"),
        pd.Series(hc_base_labels, name="Hierarchical_Cluster"),
    )
    print("Bảng đối chiếu chéo cụm (K-means vs. Hierarchical):")
    print(crosstab_km_hc)

    # Vẽ Dendrogram cho Hierarchical Clustering
    linked_mat = linkage(X_base, method="ward")
    fig, ax = plt.subplots(figsize=(12, 4.8))
    dendrogram(linked_mat, truncate_mode="lastp", p=30, leaf_rotation=90., leaf_font_size=8., ax=ax)
    ax.set_title("Dendrogram phân cụm phân cấp (Ward Linkage, rút gọn 30 nhánh cuối)")
    ax.set_xlabel("Nhánh / Số lượng nhà phát hành")
    ax.set_ylabel("Khoảng cách Ward")
    plt.tight_layout()
    dendro_path = os.path.join(FIGURES_DIR, "rq4_hierarchical_dendrogram.png")
    plt.savefig(dendro_path, dpi=150)
    plt.show()


    # ------------------------------------------------------------------------------
    # 3. RQ4B: Kiểm tra độ nhạy theo Phép biến đổi dữ liệu
    # ------------------------------------------------------------------------------
    transforms = {
        "Raw_Share": X_base,
        "StandardScaler": StandardScaler().fit_transform(X_base),
        "CLR_Transform": clr_transform(X_base),
    }

    transform_labels = {name: run_kmeans(mat, k=SELECTED_K) for name, mat in transforms.items()}

    print("\n--- RQ4B: ĐỘ TƯƠNG ĐỒNG CỤM K-MEANS GIỮA CÁC PHÉP BIẾN ĐỔI (ARI) ---")
    t_names = list(transform_labels.keys())
    ari_matrix = pd.DataFrame(index=t_names, columns=t_names, dtype=float)
    for n1 in t_names:
        for n2 in t_names:
            ari_matrix.loc[n1, n2] = adjusted_rand_score(transform_labels[n1], transform_labels[n2])
    print(ari_matrix.round(4))

    # --- Bổ sung: CLR có nhạy với hằng số eps không? ---
    eps_rows = []
    for eps in [1e-5, 1e-4, 1e-3, 1e-2, 5e-2]:
        lab_eps = run_kmeans(clr_transform(X_base, eps=eps), k=SELECTED_K)
        eps_rows.append({"eps": eps, "ARI_vs_Raw": round(adjusted_rand_score(transform_labels["Raw_Share"], lab_eps), 3)})
    print("\nĐộ nhạy của CLR theo eps (ARI so với Raw_Share):")
    print(pd.DataFrame(eps_rows).to_string(index=False))

    # --- Bổ sung: hồ sơ cụm CLR để thấy CLR đang chia theo cái gì ---
    n_zero_pubs = int((pub_base[SHARE_COLS] == 0).any(axis=1).sum())
    n_jp_zero = int((pub_base["JP_Share"] == 0).sum())
    print(f"\nSố hãng có ít nhất một tỷ trọng bằng 0: {n_zero_pubs}/{len(pub_base)} (trong đó JP = 0: {n_jp_zero})")

    def cluster_profile(pub_tbl, labels):
        d = pub_tbl[SHARE_COLS].copy() * 100
        d["Cluster"] = labels
        d["JP_bang_0"] = (pub_tbl["JP_Sales"].values == 0)
        g = d.groupby("Cluster").agg(n=("NA_Share", "size"), NA=("NA_Share", "mean"), EU=("EU_Share", "mean"),
                                     JP=("JP_Share", "mean"), Other=("Other_Share", "mean"),
                                     so_hang_JP_bang_0=("JP_bang_0", "sum"))
        return g.sort_values("JP", ascending=False).round(1)

    print("\nHồ sơ cụm K-means trên tỷ trọng thô (%):")
    print(cluster_profile(pub_base, km_base_labels))
    for eps_show in [1e-4, 5e-2]:
        lab_clr = run_kmeans(clr_transform(X_base, eps=eps_show), k=SELECTED_K)
        print(f"\nHồ sơ cụm K-means trên CLR, eps = {eps_show:g} (%):")
        print(cluster_profile(pub_base, lab_clr))
        print(pd.crosstab(pd.Series(km_base_labels, name="Raw"), pd.Series(lab_clr, name=f"CLR eps={eps_show:g}")))
    print("=> Nếu một cụm CLR có JP ≈ 0% và gần như toàn hãng JP = 0, CLR đang chia theo 'có/không có doanh số JP',"
          " chứ không phải theo mức độ thiên về Nhật.")

    # ------------------------------------------------------------------------------
    # 4. RQ4C: Kiểm tra độ nhạy theo Ngưỡng số game tối thiểu (>= 5, >= 10, >= 20)
    # ------------------------------------------------------------------------------
    thresholds = [5, 10, 20]
    thresh_rows = []
    thresh_cluster_maps = {}

    for th in thresholds:
        sub_pub = build_publisher_table(games_df, min_games=th)
        lbls = relabel_by_jp(run_kmeans(sub_pub[SHARE_COLS].values, k=SELECTED_K), sub_pub["JP_Share"].values)
        sub_pub["Cluster"] = lbls
        thresh_cluster_maps[th] = dict(zip(sub_pub["Publisher"], lbls))

        means = sub_pub.groupby("Cluster")[SHARE_COLS].mean() * 100
        sizes = sub_pub["Cluster"].value_counts().sort_index().to_dict()
        thresh_rows.append({
            "Min_Games": th,
            "Num_Publishers": len(sub_pub),
            "Cluster_Sizes": str(sizes),
            "Cluster_Mean_JP_Share_%": ", ".join([f"C{c}:{means.loc[c, 'JP_Share']:.1f}%" for c in sorted(means.index)]),
            "Cluster_Mean_NA_Share_%": ", ".join([f"C{c}:{means.loc[c, 'NA_Share']:.1f}%" for c in sorted(means.index)]),
        })

    thresh_df = pd.DataFrame(thresh_rows)
    print("\n--- RQ4C: SO SÁNH THEO NGƯỠNG SỐ GAME TỐI THIỂU ---")
    print(thresh_df.to_string(index=False))

    # Tính ARI trên tập giao các nhà phát hành chung giữa ngưỡng >= 10 và >= 5 / >= 20
    def _ari_common(th_a, th_b):
        common = sorted(set(thresh_cluster_maps[th_a]) & set(thresh_cluster_maps[th_b]))
        lab_a = [thresh_cluster_maps[th_a][p] for p in common]
        lab_b = [thresh_cluster_maps[th_b][p] for p in common]
        return len(common), adjusted_rand_score(lab_a, lab_b)

    n_5, ari_10_5 = _ari_common(10, 5)
    n_20, ari_10_20 = _ari_common(10, 20)
    print(f"ARI (hãng chung giữa >=10 và >=5 game, n={n_5}): {ari_10_5:.4f}")
    print(f"ARI (hãng chung giữa >=10 và >=20 game, n={n_20}): {ari_10_20:.4f}")


    # ------------------------------------------------------------------------------
    # 5. RQ4D: Phân tích theo 3 Giai đoạn thời gian (Pre-2000, 2000-2008, >=2009)
    # ------------------------------------------------------------------------------
    if "Year_clean" in games_df.columns:
        year_col = "Year_clean"
    else:
        games_df["Year_clean"] = pd.to_numeric(games_df["Year"], errors="coerce")
        year_col = "Year_clean"

    eras = [
        ("Pre-2000 (<2000)", games_df[games_df[year_col] < 2000]),
        ("2000-2008", games_df[(games_df[year_col] >= 2000) & (games_df[year_col] <= 2008)]),
        ("2009 onwards (>=2009)", games_df[games_df[year_col] >= 2009]),
    ]

    era_summary_rows = []
    for era_name, era_slice in eras:
        # Dùng min_games=5 cho từng giai đoạn để giữ đủ số hãng đại diện trong mỗi thời kỳ
        pub_era = build_publisher_table(era_slice, min_games=5)
        era_total_sales = pub_era["Total_Region_Sales"].sum()
        era_weighted_shares = {
            s_c: (pub_era[s_c] * pub_era["Total_Region_Sales"]).sum() / era_total_sales * 100
            for s_c in SHARE_COLS
        }
        if len(pub_era) >= SELECTED_K:
            pub_era["Cluster"] = relabel_by_jp(run_kmeans(pub_era[SHARE_COLS].values, k=SELECTED_K), pub_era["JP_Share"].values)
            c_means = pub_era.groupby("Cluster")[SHARE_COLS].mean() * 100
            c_counts = pub_era["Cluster"].value_counts().sort_index().to_dict()
            jp_clusters_str = ", ".join([f"C{c}:{c_means.loc[c, 'JP_Share']:.1f}%(n={c_counts.get(c,0)})" for c in sorted(c_means.index)])
        else:
            jp_clusters_str = "Không đủ số hãng"

        era_summary_rows.append({
            "Era": era_name,
            "Publishers_ge5": len(pub_era),
            "Total_Sales_m": round(era_total_sales, 1),
            "Market_NA_%": round(era_weighted_shares["NA_Share"], 1),
            "Market_EU_%": round(era_weighted_shares["EU_Share"], 1),
            "Market_JP_%": round(era_weighted_shares["JP_Share"], 1),
            "Market_Other_%": round(era_weighted_shares["Other_Share"], 1),
            "Cluster_JP_Shares": jp_clusters_str,
        })

    era_df = pd.DataFrame(era_summary_rows)
    print("\n--- RQ4D: BIẾN ĐỘNG THỊ TRƯỜNG & PHÂN CỤM THEO 3 GIAI ĐOẠN THỜI GIAN ---")
    print(era_df.to_string(index=False))

    # Biểu đồ xu hướng thị phần 4 vùng qua 3 giai đoạn thời gian
    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    x_idx = np.arange(len(era_df))
    width = 0.18
    for i, (col_name, label_txt) in enumerate([
        ("Market_NA_%", "NA"),
        ("Market_EU_%", "EU"),
        ("Market_JP_%", "JP"),
        ("Market_Other_%", "Other"),
    ]):
        ax.bar(x_idx + (i - 1.5) * width, era_df[col_name], width=width, label=label_txt)

    ax.set_title("Thị phần doanh số theo khu vực qua 3 giai đoạn thời gian (hãng >= 5 game)")
    ax.set_xticks(x_idx)
    ax.set_xticklabels(era_df["Era"])
    ax.set_ylabel("Tỷ trọng doanh số (%)")
    ax.legend(title="Khu vực")
    ax.grid(True, axis="y", alpha=0.3)

    plt.tight_layout()
    era_plot_path = os.path.join(FIGURES_DIR, "rq4_era_regional_shares.png")
    plt.savefig(era_plot_path, dpi=150)
    plt.show()

    # ------------------------------------------------------------------------------
    # 5b. RQ4D (bổ sung): CÙNG MỘT HÃNG có giữ nhóm qua các giai đoạn không?
    #     Gán hồ sơ của hãng trong từng giai đoạn vào TÂM CỤM BASELINE (trục cố định)
    # ------------------------------------------------------------------------------
    base_labels = relabel_by_jp(km_base_labels, pub_base["JP_Share"].values)
    centroids = pd.DataFrame(X_base).groupby(base_labels).mean().values          # K x 4
    base_map = dict(zip(pub_base["Publisher"], base_labels))

    stay_rows = []
    for era_name, era_slice in eras:
        pe = build_publisher_table(era_slice, min_games=5)
        pe = pe[pe["Publisher"].isin(base_map)].copy()                           # chỉ hãng thuộc baseline
        d2 = ((pe[SHARE_COLS].values[:, None, :] - centroids[None, :, :]) ** 2).sum(axis=2)
        pe["Assigned"] = d2.argmin(axis=1)
        pe["Baseline"] = pe["Publisher"].map(base_map)
        stay_rows.append({
            "Era": era_name,
            "Publishers": len(pe),
            "Giu_dung_nhom_baseline_%": round((pe["Assigned"] == pe["Baseline"]).mean() * 100, 1),
            "ARI_vs_baseline": round(adjusted_rand_score(pe["Baseline"], pe["Assigned"]), 3),
        })
    stay_df = pd.DataFrame(stay_rows)
    print("\n--- RQ4D (bổ sung): ĐỘ ỔN ĐỊNH NHÓM CỦA TỪNG HÃNG QUA CÁC GIAI ĐOẠN ---")
    print(stay_df.to_string(index=False))
    stay_df.to_csv(os.path.join(OUTPUT_DIR, "rq4_era_stability.csv"), index=False)

    # ------------------------------------------------------------------------------
    # 6. Lưu kết quả Phần 4
    # ------------------------------------------------------------------------------
    ari_matrix.to_csv(os.path.join(OUTPUT_DIR, "rq4_transform_ari.csv"))
    thresh_df.to_csv(os.path.join(OUTPUT_DIR, "rq4_threshold_sensitivity.csv"), index=False)
    era_df.to_csv(os.path.join(OUTPUT_DIR, "rq4_era_comparison.csv"), index=False)

    print("\nĐã lưu kết quả bước 4 tại:", OUTPUT_DIR, "và", FIGURES_DIR)
    print(f"  - {dendro_path}")
    print(f"  - {era_plot_path}")
    print(f"  - {os.path.join(OUTPUT_DIR, 'rq4_transform_ari.csv')}")
    print(f"  - {os.path.join(OUTPUT_DIR, 'rq4_threshold_sensitivity.csv')}")
    print(f"  - {os.path.join(OUTPUT_DIR, 'rq4_era_comparison.csv')}")


if __name__ == "__main__":
    main()
