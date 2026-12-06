"""
pca_kmeans.py
Objectives:
  - Answer RQ1: Evaluate the number of clusters K (Elbow, Silhouette) & run K-means
    clustering based on 4-region sales shares (NA_Share, EU_Share, JP_Share, Other_Share).
  - Answer RQ2: Run PCA, analyze explained variance & loadings to test the
    "Western (NA/EU) vs. Japan (JP)" contrast axis and visualize in 2D.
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
    # 1. Load publisher-level baseline data (>= 10 games)
    # ------------------------------------------------------------------------------
    PUB_MIN10_PATH = DATA_PROCESSED / "publishers_min10.csv"
    SHARE_COLS = ["NA_Share", "EU_Share", "JP_Share", "Other_Share"]
    REGION_COLS = ["NA_Sales", "EU_Sales", "JP_Sales", "Other_Sales"]

    if os.path.exists(PUB_MIN10_PATH):
        pub_df = pd.read_csv(PUB_MIN10_PATH)
        print(f"Loaded baseline table from: {PUB_MIN10_PATH} ({len(pub_df)} publishers)")
    else:
        raise FileNotFoundError("Missing data/processed/publishers_min10.csv. Run step 1 (data_preparation) first.")

    OUTPUT_DIR = DATA_PROCESSED / "rq1_rq2"      # output tables (.csv)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(FIGURES_DIR, exist_ok=True)       # output figures (.png)

    X_shares = pub_df[SHARE_COLS].values


    # ------------------------------------------------------------------------------
    # 2. RQ1: Evaluate K values for K-means (Elbow & Silhouette)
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
    print("\n--- RQ1: K-MEANS CLUSTER EVALUATION TABLE (K) ---")
    print(metrics_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    # Plot Elbow & Silhouette curves to select K
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    axes[0].plot(metrics_df["K"], metrics_df["Inertia_WCSS"], marker="o")
    axes[0].set_title("Elbow Method (Inertia / WCSS)")
    axes[0].set_xlabel("Number of clusters K")
    axes[0].set_ylabel("Within-cluster sum of squares (Inertia)")
    axes[0].set_xticks(list(k_candidates))
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(metrics_df["K"], metrics_df["Silhouette_Score"], marker="s")
    axes[1].set_title("Silhouette Score by number of clusters K")
    axes[1].set_xlabel("Number of clusters K")
    axes[1].set_ylabel("Silhouette Score")
    axes[1].set_xticks(list(k_candidates))
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    k_eval_plot_path = os.path.join(FIGURES_DIR, "rq1_k_selection.png")
    plt.savefig(k_eval_plot_path, dpi=150)
    plt.show()


    # ------------------------------------------------------------------------------
    # 3. RQ1: Run K-means with selected K
    # ------------------------------------------------------------------------------

    kmeans_model = KMeans(n_clusters=SELECTED_K, random_state=42, n_init=20)
    pub_df["Cluster"] = kmeans_model.fit_predict(X_shares)

    # Compute mean 4-region shares per cluster (simple average over publishers and by sales)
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

    # Assign readable profile labels based on prominent regional mean shares
    def suggest_cluster_label(row):
        jp = row["mean_JP_share"]
        na = row["mean_NA_share"]
        eu = row["mean_EU_share"]
        if jp >= max(na, eu) and jp > 0.35:
            return "Japan-leaning (JP-heavy)"
        if SELECTED_K == 2:                      # only two groups: Japan vs. West
            return "Non-Japan-focused (NA-EU)"
        if na >= 0.60 and eu < 0.25:
            return "North America-dominant (NA-dominant)"
        return "Western / Multi-region (NA-EU / Balanced)"

    cluster_summary["Suggested_Profile"] = cluster_summary.apply(suggest_cluster_label, axis=1)
    label_map = dict(zip(cluster_summary["Cluster"], cluster_summary["Suggested_Profile"]))
    pub_df["Cluster_Name"] = pub_df["Cluster"].map(label_map)

    print(f"\n--- RQ1: K-MEANS CLUSTER PROFILES (K = {SELECTED_K}) ---")
    display_summary = cluster_summary.copy()
    for col in ["mean_NA_share", "mean_EU_share", "mean_JP_share", "mean_Other_share"]:
        display_summary[col] = (display_summary[col] * 100).round(1)
    display_summary["total_sales_m"] = display_summary["total_sales_m"].round(1)
    print(display_summary.to_string(index=False))

    # Sales-weighted composition (differs from simple publisher average above)
    w_sales = pub_df.groupby("Cluster")[REGION_COLS].sum()
    w_share = (w_sales.div(w_sales.sum(axis=1), axis=0) * 100).round(1)
    w_share.columns = ["NA_%_by_sales", "EU_%_by_sales", "JP_%_by_sales", "Other_%_by_sales"]
    print("\nRegional composition per cluster weighted by sales (not simple publisher average):")
    print(w_share.to_string())

    low_jp_cluster = pub_df.groupby("Cluster")["JP_Share"].mean().idxmin()
    mixed = pub_df[(pub_df["Cluster"] == low_jp_cluster) & (pub_df["JP_Share"] >= 0.20)]
    print(f"\nPublishers in low-JP cluster with JP >= 20% ({len(mixed)} publishers), top by sales:")
    print(mixed.sort_values("Total_Region_Sales", ascending=False)[["Publisher", "Total_Region_Sales", "JP_Share"]].head(6).round(2).to_string(index=False))

    print("\nTop representative publishers (by sales) in each cluster:")
    for c_id in sorted(pub_df["Cluster"].unique()):
        sub_c = pub_df[pub_df["Cluster"] == c_id].sort_values("Total_Region_Sales", ascending=False)
        top_names = sub_c["Publisher"].head(6).tolist()
        print(f"  Cluster {c_id} [{label_map[c_id]}] ({len(sub_c)} publishers): {', '.join(top_names)}")


    # ------------------------------------------------------------------------------
    # 4. RQ2: PCA & Testing the "Western (NA/EU) vs. Japan (JP)" axis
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

    print("\n--- RQ2: PCA EXPLAINED VARIANCE RATIO ---")
    print(explained_df.to_string(index=False, float_format=lambda x: f"{x:.4f} ({x*100:.2f}%)"))

    print("\n--- RQ2: LOADINGS OF THE 4 REGIONS ACROSS PCs ---")
    print(loadings_df.round(4))

    # Quantitative check of West (NA + EU) vs. Japan (JP) contrast on PC1
    pc1_loadings = loadings_df["PC1"]
    west_mean_loading = pc1_loadings[["NA_Share", "EU_Share"]].mean()
    jp_loading = pc1_loadings["JP_Share"]
    print("\nQuick check on PC1:")
    # NOTE: Do not use "opposite loading signs" as evidence. Because the 4 shares sum to 1,
    # loadings on PC1-PC3 sum to 0 structurally (this check "passes" even on random data).
    print(f"  - Sum of loadings per PC (=0 structurally, NOT evidence): {loadings_df.sum().round(6).to_dict()}")
    print("  - Correlations among regional shares (actual structural evidence):")
    print(pub_df[SHARE_COLS].corr().round(2).to_string())

    from sklearn.cluster import AgglomerativeClustering
    from sklearn.metrics import silhouette_samples

    pub_df["Silhouette_i"] = silhouette_samples(X_shares, pub_df["Cluster"].values)

    ward_lab = AgglomerativeClustering(n_clusters=SELECTED_K, linkage="ward").fit_predict(X_shares)
    # Cluster IDs are arbitrary -> align Ward labels to K-means labels by majority vote
    ward_to_km = {w: pd.Series(pub_df["Cluster"].values[ward_lab == w]).mode()[0] for w in np.unique(ward_lab)}
    pub_df["Ward_Cluster"] = pd.Series(ward_lab).map(ward_to_km).values
    pub_df["Disagree_KM_Ward"] = pub_df["Cluster"] != pub_df["Ward_Cluster"]

    pub_df["Boundary_Flag"] = (
        (pub_df["Silhouette_i"] < 0.25)                 # weak attachment to own cluster
        | pub_df["Disagree_KM_Ward"]                    # assigned differently by the two algorithms
        | pub_df["JP_Share"].between(0.20, 0.50)        # Japan–West "hybrid" zone (descriptive threshold, not a test)
    )
    print(f"\nTransition-zone publishers: {int(pub_df['Boundary_Flag'].sum())}/{len(pub_df)}")
    print(f"  - Individual silhouette < 0.25: {int((pub_df['Silhouette_i'] < 0.25).sum())}")
    print(f"  - K-means and Ward disagree: {int(pub_df['Disagree_KM_Ward'].sum())}")
    print(f"  - JP_Share in 20–50%: {int(pub_df['JP_Share'].between(0.20, 0.50).sum())}")
    print("Top transition-zone publishers by sales:")
    print(pub_df[pub_df["Boundary_Flag"]].sort_values("Total_Region_Sales", ascending=False)
          [["Publisher", "Total_Region_Sales", "JP_Share", "Cluster_Name", "Silhouette_i", "Disagree_KM_Ward"]]
          .head(10).round(2).to_string(index=False))

    # How much variance of PC1/PC2 is captured by K = 2 clusters? (eta² = between-cluster share of PC variance)
    def eta_squared(values, labels):
        values, labels = np.asarray(values), np.asarray(labels)
        grand = values.mean()
        ssb = sum((labels == g).sum() * (values[labels == g].mean() - grand) ** 2 for g in np.unique(labels))
        return ssb / ((values - grand) ** 2).sum()

    for pc in ["PC1", "PC2"]:
        print(f"eta² of {pc} by K-means cluster (K={SELECTED_K}): {eta_squared(pub_df[pc], pub_df['Cluster']):.3f}")
    print("=> Low PC2 eta² means the NA-vs-EU axis (PC2) is barely reflected by the clusters.")

    fig, ax = plt.subplots(figsize=(8.5, 4))
    bins = np.arange(0, 105, 5)
    for c_id in sorted(pub_df["Cluster"].unique()):
        ax.hist(pub_df.loc[pub_df["Cluster"] == c_id, "JP_Share"] * 100, bins=bins, alpha=0.7,
                label=f"Cluster {c_id}: {label_map[c_id]}")
    ax.axvspan(20, 50, color="gray", alpha=0.15, label="Transition zone (JP 20–50%)")
    ax.set_xlabel("Publisher JP share (%)")
    ax.set_ylabel("Number of publishers")
    ax.set_title("Distribution of JP_Share: the boundary between clusters is a continuous band")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, "rq1_boundary_jp_share_hist.png"), dpi=150)
    plt.show()

    # ------------------------------------------------------------------------------
    # 5. Visualize PCA map (PC1 vs. PC2) by K-means cluster + Biplot vectors
    # ------------------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(9.5, 6.2))

    for c_id in sorted(pub_df["Cluster"].unique()):
        sub = pub_df[pub_df["Cluster"] == c_id]
        ax.scatter(
            sub["PC1"],
            sub["PC2"],
            s=np.clip(np.sqrt(sub["Total_Region_Sales"]) * 12, 25, 260),
            alpha=0.75,
            label=f"Cluster {c_id}: {label_map[c_id]} (n={len(sub)})",
        )

    # Label top representative large publishers for readability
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

    # Draw loading arrows for regional variables (scaled for visibility)
    scale_arrow = 0.75
    for var_name in SHARE_COLS:
        lx = loadings_df.loc[var_name, "PC1"] * scale_arrow
        ly = loadings_df.loc[var_name, "PC2"] * scale_arrow
        ax.arrow(0, 0, lx, ly, head_width=0.025, head_length=0.025, linewidth=1.4, color="black", alpha=0.85)
        ax.text(lx * 1.12, ly * 1.12, var_name.replace("_Share", ""), fontsize=9, fontweight="bold")

    ax.axhline(0, color="gray", linestyle="--", linewidth=0.8, alpha=0.6)
    ax.axvline(0, color="gray", linestyle="--", linewidth=0.8, alpha=0.6)
    ax.set_title("PCA Map of Publisher Sales Composition (PC1 vs. PC2) & K-means Clusters")
    ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.2f}% variance)")
    ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.2f}% variance)")
    ax.legend(loc="best", fontsize=8.5)
    ax.grid(True, alpha=0.25)

    plt.tight_layout()
    pca_plot_path = os.path.join(FIGURES_DIR, "rq2_pca_clusters_biplot.png")
    plt.savefig(pca_plot_path, dpi=150)
    plt.show()


    # ------------------------------------------------------------------------------
    # 6. Save clustering results & PCA coordinates for downstream steps
    # ------------------------------------------------------------------------------
    clustered_out_path = os.path.join(OUTPUT_DIR, "publishers_min10_clustered.csv")
    loadings_out_path = os.path.join(OUTPUT_DIR, "pca_loadings.csv")
    summary_out_path = os.path.join(OUTPUT_DIR, "rq1_cluster_summary.csv")

    pub_df.to_csv(clustered_out_path, index=False)
    loadings_df.to_csv(loadings_out_path)
    cluster_summary.to_csv(summary_out_path, index=False)

    print("\nSaved Step 2 results to:", OUTPUT_DIR, "and", FIGURES_DIR)
    print(f"  - {k_eval_plot_path}")
    print(f"  - {pca_plot_path}")
    print(f"  - {clustered_out_path}")
    print(f"  - {loadings_out_path}")
    print(f"  - {summary_out_path}")


if __name__ == "__main__":
    main()
