"""
pca_kmeans.py
Mục tiêu:
  - Trả lời RQ1: Đánh giá số cụm K (Elbow, Silhouette) & phân cụm K-means
    dựa trên cơ cấu doanh số 4 vùng (NA_Share, EU_Share, JP_Share, Other_Share).
  - Trả lời RQ2: Chạy PCA, phân tích phương sai & loadings để kiểm định trục
    đối lập "Phương Tây (NA/EU) vs. Nhật Bản (JP)" và trực quan hóa 2D.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

from src.config import (
    DATA_PROCESSED,
    FIGURES_DIR,
    SELECTED_K,
)


def main():
    # ------------------------------------------------------------------------------
    # 1. Nạp dữ liệu baseline cấp Nhà phát hành (>= 10 game)
    # ------------------------------------------------------------------------------
    PUB_MIN10_PATH = DATA_PROCESSED / "publishers_min10.csv"
    SHARE_COLS = ["NA_Share", "EU_Share", "JP_Share", "Other_Share"]
    REGION_COLS = ["NA_Sales", "EU_Sales", "JP_Sales", "Other_Sales"]

    if os.path.exists(PUB_MIN10_PATH):
        pub_df = pd.read_csv(PUB_MIN10_PATH)
        print(f"Đã nạp bảng baseline từ: {PUB_MIN10_PATH} ({len(pub_df)} nhà phát hành)")
    else:
        raise FileNotFoundError("Thiếu data/processed/publishers_min10.csv. Hãy chạy bước 1 (data_preparation) trước.")

    OUTPUT_DIR = DATA_PROCESSED / "rq1_rq2"      # bảng kết quả (.csv)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(FIGURES_DIR, exist_ok=True)       # hình (.png)

    X_shares = pub_df[SHARE_COLS].values


    # ------------------------------------------------------------------------------
    # 2. RQ1: Đánh giá các giá trị K cho K-means (Elbow & Silhouette)
    # ------------------------------------------------------------------------------
    k_candidates = range(2, 9)
    metrics_rows = []

    for k in k_candidates:
        km = KMeans(n_clusters=k, random_state=42, n_init=20)
        labels = km.fit_predict(X_shares)
        sil = silhouette_score(X_shares, labels)
        metrics_rows.append({
            "K": k,
            "Inertia_WCSS": km.inertia_,
            "Silhouette_Score": sil,
        })

    metrics_df = pd.DataFrame(metrics_rows)
    print("\n--- RQ1: BẢNG ĐÁNH GIÁ SỐ CỤM K (K-MEANS) ---")
    print(metrics_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    # Vẽ biểu đồ Elbow & Silhouette để chọn K
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    axes[0].plot(metrics_df["K"], metrics_df["Inertia_WCSS"], marker="o")
    axes[0].set_title("Elbow Method (Inertia / WCSS)")
    axes[0].set_xlabel("Số cụm K")
    axes[0].set_ylabel("Tổng bình phương khoảng cách nội cụm")
    axes[0].set_xticks(list(k_candidates))
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(metrics_df["K"], metrics_df["Silhouette_Score"], marker="s")
    axes[1].set_title("Silhouette Score theo số cụm K")
    axes[1].set_xlabel("Số cụm K")
    axes[1].set_ylabel("Silhouette Score")
    axes[1].set_xticks(list(k_candidates))
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    k_eval_plot_path = os.path.join(FIGURES_DIR, "rq1_k_selection.png")
    plt.savefig(k_eval_plot_path, dpi=150)
    plt.show()


    # ------------------------------------------------------------------------------
    # 3. RQ1: Chạy K-means với K được chọn
    # ------------------------------------------------------------------------------

    kmeans_model = KMeans(n_clusters=SELECTED_K, random_state=42, n_init=20)
    pub_df["Cluster"] = kmeans_model.fit_predict(X_shares)

    # Tính tỷ lệ trung bình 4 vùng của từng cụm (trung bình đơn giản theo hãng và theo doanh số)
    cluster_summary = (
        pub_df.groupby("Cluster", as_index=False)
        .agg(
            num_publishers=("Publisher", "count"),
            total_games=("num_games", "sum"),
            total_sales_m=("Total_Region_Sales", "sum"),
            mean_NA_share=("NA_Share", "mean"),
            mean_EU_share=("EU_Share", "mean"),
            mean_JP_share=("JP_Share", "mean"),
            mean_Other_share=("Other_Share", "mean"),
        )
    )

    # Gắn nhãn gợi ý dễ đọc dựa trên tỷ lệ trung bình nổi bật của cụm
    def suggest_cluster_label(row):
        jp = row["mean_JP_share"]
        na = row["mean_NA_share"]
        eu = row["mean_EU_share"]
        if jp >= max(na, eu) and jp > 0.35:
            return "Thiên về Nhật Bản (JP-heavy)"
        if SELECTED_K == 2:                      # chỉ còn hai nhóm Nhật vs. phương Tây
            return "Không tập trung JP (NA-EU)"
        if na >= 0.60 and eu < 0.25:
            return "Nghiêng mạnh Bắc Mỹ (NA-dominant)"
        return "Phân bổ Phương Tây / Đa vùng (NA-EU / Balanced)"

    cluster_summary["Suggested_Profile"] = cluster_summary.apply(suggest_cluster_label, axis=1)
    label_map = dict(zip(cluster_summary["Cluster"], cluster_summary["Suggested_Profile"]))
    pub_df["Cluster_Name"] = pub_df["Cluster"].map(label_map)

    print(f"\n--- RQ1: HỒ SƠ CÁC CỤM K-MEANS (K = {SELECTED_K}) ---")
    display_summary = cluster_summary.copy()
    for col in ["mean_NA_share", "mean_EU_share", "mean_JP_share", "mean_Other_share"]:
        display_summary[col] = (display_summary[col] * 100).round(1)
    display_summary["total_sales_m"] = display_summary["total_sales_m"].round(1)
    print(display_summary.to_string(index=False))

    # Cơ cấu theo DOANH SỐ (khác với trung bình đơn giản theo hãng ở bảng trên)
    w_sales = pub_df.groupby("Cluster")[REGION_COLS].sum()
    w_share = (w_sales.div(w_sales.sum(axis=1), axis=0) * 100).round(1)
    w_share.columns = ["NA_%_theo_doanh_so", "EU_%_theo_doanh_so", "JP_%_theo_doanh_so", "Other_%_theo_doanh_so"]
    print("\nCơ cấu vùng của từng cụm tính theo doanh số (không phải trung bình đơn giản theo hãng):")
    print(w_share.to_string())

    low_jp_cluster = pub_df.groupby("Cluster")["JP_Share"].mean().idxmin()
    mixed = pub_df[(pub_df["Cluster"] == low_jp_cluster) & (pub_df["JP_Share"] >= 0.20)]
    print(f"\nHãng thuộc cụm JP thấp nhưng có JP >= 20% ({len(mixed)} hãng), top theo doanh số:")
    print(mixed.sort_values("Total_Region_Sales", ascending=False)[["Publisher", "Total_Region_Sales", "JP_Share"]].head(6).round(2).to_string(index=False))

    print("\nTop nhà phát hành tiêu biểu (theo doanh số) trong từng cụm:")
    for c_id in sorted(pub_df["Cluster"].unique()):
        sub_c = pub_df[pub_df["Cluster"] == c_id].sort_values("Total_Region_Sales", ascending=False)
        top_names = sub_c["Publisher"].head(6).tolist()
        print(f"  Cụm {c_id} [{label_map[c_id]}] ({len(sub_c)} hãng): {', '.join(top_names)}")


    # ------------------------------------------------------------------------------
    # 4. RQ2: PCA & Kiểm định trục "Phương Tây (NA/EU) vs. Nhật Bản (JP)"
    # ------------------------------------------------------------------------------
    pca = PCA(n_components=4)
    pca_coords = pca.fit_transform(X_shares)

    for i in range(4):
        pub_df[f"PC{i+1}"] = pca_coords[:, i]

    explained_df = pd.DataFrame({
        "Component": [f"PC{i+1}" for i in range(4)],
        "Explained_Variance_Ratio": pca.explained_variance_ratio_,
        "Cumulative_Variance_Ratio": np.cumsum(pca.explained_variance_ratio_),
    })

    loadings_df = pd.DataFrame(
        pca.components_.T,
        index=SHARE_COLS,
        columns=[f"PC{i+1}" for i in range(4)],
    )

    print("\n--- RQ2: TỶ LỆ PHƯƠNG SAI GIẢI THÍCH CỦA PCA ---")
    print(explained_df.to_string(index=False, float_format=lambda x: f"{x:.4f} ({x*100:.2f}%)"))

    print("\n--- RQ2: HỆ SỐ TẢI (LOADINGS) CỦA 4 VÙNG TRÊN CÁC PC ---")
    print(loadings_df.round(4))

    # Kiểm tra định lượng mức độ đối lập Tây (NA + EU) vs. Nhật (JP) trên PC1
    pc1_loadings = loadings_df["PC1"]
    west_mean_loading = pc1_loadings[["NA_Share", "EU_Share"]].mean()
    jp_loading = pc1_loadings["JP_Share"]
    print("\nKiểm định nhanh trên PC1:")
    # LƯU Ý: không dùng "dấu loading đối lập" làm bằng chứng. Vì 4 tỷ trọng cộng lại = 1 nên
    # tổng loading của PC1-PC3 luôn bằng 0 theo cấu trúc (phép kiểm này "đạt" cả với dữ liệu ngẫu nhiên).
    print(f"  - Tổng loading mỗi PC (=0 theo cấu trúc, KHÔNG phải bằng chứng): {loadings_df.sum().round(6).to_dict()}")
    print("  - Tương quan giữa các tỷ trọng vùng (bằng chứng thực sự về cấu trúc):")
    print(pub_df[SHARE_COLS].corr().round(2).to_string())

    from sklearn.cluster import AgglomerativeClustering
    from sklearn.metrics import silhouette_samples

    pub_df["Silhouette_i"] = silhouette_samples(X_shares, pub_df["Cluster"].values)

    ward_lab = AgglomerativeClustering(n_clusters=SELECTED_K, linkage="ward").fit_predict(X_shares)
    # Nhãn cụm là tuỳ ý -> căn nhãn Ward theo nhãn K-means bằng "đa số"
    ward_to_km = {w: pd.Series(pub_df["Cluster"].values[ward_lab == w]).mode()[0] for w in np.unique(ward_lab)}
    pub_df["Ward_Cluster"] = pd.Series(ward_lab).map(ward_to_km).values
    pub_df["Disagree_KM_Ward"] = pub_df["Cluster"] != pub_df["Ward_Cluster"]

    pub_df["Boundary_Flag"] = (
        (pub_df["Silhouette_i"] < 0.25)                 # gắn yếu với cụm của mình
        | pub_df["Disagree_KM_Ward"]                    # hai thuật toán xếp khác nhau
        | pub_df["JP_Share"].between(0.20, 0.50)        # vùng "lai" Nhật–phương Tây (ngưỡng mô tả, không phải kiểm định)
    )
    print(f"\nHãng ở vùng chuyển tiếp: {int(pub_df['Boundary_Flag'].sum())}/{len(pub_df)}")
    print(f"  - Silhouette cá nhân < 0,25: {int((pub_df['Silhouette_i'] < 0.25).sum())}")
    print(f"  - K-means và Ward xếp khác nhau: {int(pub_df['Disagree_KM_Ward'].sum())}")
    print(f"  - JP_Share trong khoảng 20–50%: {int(pub_df['JP_Share'].between(0.20, 0.50).sum())}")
    print("Top hãng vùng chuyển tiếp theo doanh số:")
    print(pub_df[pub_df["Boundary_Flag"]].sort_values("Total_Region_Sales", ascending=False)
          [["Publisher", "Total_Region_Sales", "JP_Share", "Cluster_Name", "Silhouette_i", "Disagree_KM_Ward"]]
          .head(10).round(2).to_string(index=False))

    # PC1/PC2 được các cụm K = 2 "nhìn thấy" đến đâu? (eta² = phần phương sai của điểm PC nằm giữa các cụm)
    def eta_squared(values, labels):
        values, labels = np.asarray(values), np.asarray(labels)
        grand = values.mean()
        ssb = sum((labels == g).sum() * (values[labels == g].mean() - grand) ** 2 for g in np.unique(labels))
        return ssb / ((values - grand) ** 2).sum()

    for pc in ["PC1", "PC2"]:
        print(f"eta² của {pc} theo cụm K-means (K={SELECTED_K}): {eta_squared(pub_df[pc], pub_df['Cluster']):.3f}")
    print("=> eta² PC2 thấp nghĩa là trục NA-vs-EU (PC2) hầu như không được các cụm thể hiện.")

    fig, ax = plt.subplots(figsize=(8.5, 4))
    bins = np.arange(0, 105, 5)
    for c_id in sorted(pub_df["Cluster"].unique()):
        ax.hist(pub_df.loc[pub_df["Cluster"] == c_id, "JP_Share"] * 100, bins=bins, alpha=0.7,
                label=f"Cụm {c_id}: {label_map[c_id]}")
    ax.axvspan(20, 50, color="gray", alpha=0.15, label="Vùng chuyển tiếp (JP 20–50%)")
    ax.set_xlabel("Tỷ trọng JP của nhà phát hành (%)")
    ax.set_ylabel("Số nhà phát hành")
    ax.set_title("Phân bố JP_Share: ranh giới giữa hai cụm là một dải liên tục")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, "rq1_boundary_jp_share_hist.png"), dpi=150)
    plt.show()

    # ------------------------------------------------------------------------------
    # 5. Trực quan hóa bản đồ PCA (PC1 vs. PC2) theo cụm K-means + Biplot vectors
    # ------------------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(9.5, 6.2))

    for c_id in sorted(pub_df["Cluster"].unique()):
        sub = pub_df[pub_df["Cluster"] == c_id]
        ax.scatter(
            sub["PC1"],
            sub["PC2"],
            s=np.clip(np.sqrt(sub["Total_Region_Sales"]) * 12, 25, 260),
            alpha=0.75,
            label=f"Cụm {c_id}: {label_map[c_id]} (n={len(sub)})",
        )

    # Gắn nhãn một số hãng lớn tiêu biểu để dễ đọc bản đồ
    top_label_pubs = pub_df.sort_values("Total_Region_Sales", ascending=False).head(12)
    for _, row in top_label_pubs.iterrows():
        ax.annotate(
            row["Publisher"],
            (row["PC1"], row["PC2"]),
            textcoords="offset points",
            xytext=(5, 4),
            fontsize=8,
            alpha=0.9,
        )

    # Vẽ mũi tên loadings của các biến vùng miền (phóng đại để dễ nhìn)
    scale_arrow = 0.75
    for var_name in SHARE_COLS:
        lx = loadings_df.loc[var_name, "PC1"] * scale_arrow
        ly = loadings_df.loc[var_name, "PC2"] * scale_arrow
        ax.arrow(0, 0, lx, ly, head_width=0.025, head_length=0.025, linewidth=1.4, color="black", alpha=0.85)
        ax.text(lx * 1.12, ly * 1.12, var_name.replace("_Share", ""), fontsize=9, fontweight="bold")

    ax.axhline(0, color="gray", linestyle="--", linewidth=0.8, alpha=0.6)
    ax.axvline(0, color="gray", linestyle="--", linewidth=0.8, alpha=0.6)
    ax.set_title("Bản đồ PCA cơ cấu doanh số Nhà phát hành (PC1 vs. PC2) & Phân cụm K-means")
    ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.2f}% phương sai)")
    ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.2f}% phương sai)")
    ax.legend(loc="best", fontsize=8.5)
    ax.grid(True, alpha=0.25)

    plt.tight_layout()
    pca_plot_path = os.path.join(FIGURES_DIR, "rq2_pca_clusters_biplot.png")
    plt.savefig(pca_plot_path, dpi=150)
    plt.show()


    # ------------------------------------------------------------------------------
    # 6. Lưu kết quả phân cụm & tọa độ PCA cho các phần sau
    # ------------------------------------------------------------------------------
    clustered_out_path = os.path.join(OUTPUT_DIR, "publishers_min10_clustered.csv")
    loadings_out_path = os.path.join(OUTPUT_DIR, "pca_loadings.csv")
    summary_out_path = os.path.join(OUTPUT_DIR, "rq1_cluster_summary.csv")

    pub_df.to_csv(clustered_out_path, index=False)
    loadings_df.to_csv(loadings_out_path)
    cluster_summary.to_csv(summary_out_path, index=False)

    print("\nĐã lưu kết quả bước 2 tại:", OUTPUT_DIR, "và", FIGURES_DIR)
    print(f"  - {k_eval_plot_path}")
    print(f"  - {pca_plot_path}")
    print(f"  - {clustered_out_path}")
    print(f"  - {loadings_out_path}")
    print(f"  - {summary_out_path}")


if __name__ == "__main__":
    main()
