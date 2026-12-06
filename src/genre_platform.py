"""
genre_platform.py
Objective (RQ3):
  1. Analyse the relationship between publisher clusters (Cluster) and game genres
     (Genre) and platforms (Platform), using game counts and regional sales.
  2. Compare how strongly Genre and Platform are associated with differences in
     regional sales composition (using the Kruskal–Wallis test and the η²_H effect size).
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import kruskal
from sklearn.cluster import KMeans

from src.config import (
    DATA_PROCESSED,
    FIGURES_DIR,
)


def main():
    # ------------------------------------------------------------------------------
    # 1. Load clustered publisher data (Part 2) and cleaned game data (Part 1)
    # ------------------------------------------------------------------------------
    CLUSTERED_PUB_PATH = DATA_PROCESSED / "rq1_rq2" / "publishers_min10_clustered.csv"
    CLEAN_GAMES_PATH = DATA_PROCESSED / "games_clean.csv"

    REGION_COLS = ["NA_Sales", "EU_Sales", "JP_Sales", "Other_Sales"]
    SHARE_COLS = ["NA_Share", "EU_Share", "JP_Share", "Other_Share"]

    if os.path.exists(CLUSTERED_PUB_PATH) and os.path.exists(CLEAN_GAMES_PATH):
        pub_clustered = pd.read_csv(CLUSTERED_PUB_PATH)
        games_clean = pd.read_csv(CLEAN_GAMES_PATH)
        print(f"Loaded data from: {CLUSTERED_PUB_PATH} and {CLEAN_GAMES_PATH}")
    else:
        raise FileNotFoundError("Missing data/processed/rq1_rq2/publishers_min10_clustered.csv or data/processed/games_clean.csv. Run steps 1 and 2 first.")

    OUTPUT_DIR = DATA_PROCESSED / "rq3"          # result tables (.csv)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(FIGURES_DIR, exist_ok=True)       # figures (.png)

    # Standardize the Publisher column name in games_clean
    pub_col_in_games = "Publisher_clean" if "Publisher_clean" in games_clean.columns else "Publisher"
    if "Total_Region_Sales" not in games_clean.columns:
        games_clean["Total_Region_Sales"] = games_clean[REGION_COLS].sum(axis=1)

    # Attach each publisher’s cluster label to its game records (baseline publishers)
    games_sub = games_clean.merge(
        pub_clustered[["Publisher", "Cluster", "Cluster_Name"]],
        left_on=pub_col_in_games,
        right_on="Publisher",
        how="inner",
    ).copy()

    # Calculate regional shares for each game record (for the Genre vs. Platform comparison)
    for r_col in REGION_COLS:
        share_name = r_col.replace("_Sales", "_Share_game")
        games_sub[share_name] = games_sub[r_col] / games_sub["Total_Region_Sales"]

    print(f"Game records belonging to baseline publishers: {len(games_sub):,}")


    # ------------------------------------------------------------------------------
    # 2. Genre and Platform distributions by publisher cluster
    # ------------------------------------------------------------------------------
    def top_breakdown_by_cluster(df_in, dim_col, top_n=5):
        rows = []
        for c_id, grp in df_in.groupby("Cluster"):
            c_name = grp["Cluster_Name"].iloc[0]
            total_c_sales = grp["Total_Region_Sales"].sum()
            total_c_games = len(grp)
            g_agg = (
                grp.groupby(dim_col, as_index=False)
                .agg(games=("Name", "count"), sales=("Total_Region_Sales", "sum"))
                .sort_values("sales", ascending=False)
            )
            g_agg["sales_share_pct"] = (g_agg["sales"] / total_c_sales * 100).round(1)
            g_agg["games_share_pct"] = (g_agg["games"] / total_c_games * 100).round(1)
            top_items = [
                f"{r[dim_col]} ({r['sales_share_pct']}% of sales, {r['games_share_pct']}% of games)"
                for _, r in g_agg.head(top_n).iterrows()
            ]
            rows.append({
                "Cluster": c_id,
                "Cluster_Name": c_name,
                f"Top_{top_n}_{dim_col}": " | ".join(top_items),
            })
        return pd.DataFrame(rows)

    genre_by_cluster_df = top_breakdown_by_cluster(games_sub, "Genre", top_n=4)
    platform_by_cluster_df = top_breakdown_by_cluster(games_sub, "Platform", top_n=4)

    print("\n--- RQ3: TOP GENRES BY CLUSTER ---")
    for _, r in genre_by_cluster_df.iterrows():
        print(f"Cluster {r['Cluster']} [{r['Cluster_Name']}]:\n  -> {r['Top_4_Genre']}")

    print("\n--- RQ3: TOP PLATFORMS BY CLUSTER ---")
    for _, r in platform_by_cluster_df.iterrows():
        print(f"Cluster {r['Cluster']} [{r['Cluster_Name']}]:\n  -> {r['Top_4_Platform']}")


    # ------------------------------------------------------------------------------
    # 3. Compare associations with regional differences: Genre vs. Platform
    # ------------------------------------------------------------------------------
    def kruskal_effect_size(df_in, group_col, target_col):
        groups = [g[target_col].values for _, g in df_in.groupby(group_col) if len(g) > 1]
        h_stat, p_val = kruskal(*groups)
        n_obs = len(df_in)
        k_groups = len(groups)
        # Eta-squared formula based on the Kruskal–Wallis statistic: (H - k + 1) / (n - k)
        eta_sq_h = max(0.0, (h_stat - k_groups + 1) / (n_obs - k_groups))
        return {
            "Target_Share": target_col,
            "Grouping_Factor": group_col,
            "Num_Groups": k_groups,
            "Kruskal_H": h_stat,
            "p_value": p_val,
            "Eta_Squared_H": eta_sq_h,
        }

    comparison_rows = []
    for target in ["NA_Share_game", "EU_Share_game", "JP_Share_game", "Other_Share_game"]:
        comparison_rows.append(kruskal_effect_size(games_sub, "Genre", target))
        comparison_rows.append(kruskal_effect_size(games_sub, "Platform", target))

    comp_df = pd.DataFrame(comparison_rows)
    print("\n--- RQ3: COMPARISON OF REGIONAL ASSOCIATIONS: GENRE VS. PLATFORM ---")
    print(
        comp_df.drop(columns=["p_value"]).to_string(     # omit p-values: with n = 15,187, they are effectively zero
            index=False,
            formatters={
                "Kruskal_H": lambda x: f"{x:,.2f}",
                "Eta_Squared_H": lambda x: f"{x:.4f}",
            },
        )
    )

    # Summarize mean η²_H across regions for a quick Genre vs. Platform comparison
    avg_eta = comp_df.groupby("Grouping_Factor")["Eta_Squared_H"].mean().sort_values(ascending=False)
    print("\nMean effect size (Eta_Squared_H) across the four regional shares:")
    for factor_name, val in avg_eta.items():
        print(f"  - {factor_name}: {val:.4f}")
    stronger_factor = avg_eta.index[0]
    print(f"=> Preliminary conclusion: '{stronger_factor}' is more strongly associated with differences in regional sales shares.")
    # Additional robustness check: sales-weighted adjusted R², reducing the influence of very low-sales games
    def weighted_adj_r2(y, factor, w):
        X_d = pd.get_dummies(factor, drop_first=True).astype(float)
        X_d.insert(0, "const", 1.0)
        sw = np.sqrt(w)
        beta = np.linalg.lstsq(X_d.values * sw[:, None], y * sw, rcond=None)[0]
        resid = y - X_d.values @ beta
        ybar = np.average(y, weights=w)
        n, p = X_d.shape
        sse, sst = (w * resid ** 2).sum(), (w * (y - ybar) ** 2).sum()
        return 1 - (sse / (n - p)) / (sst / (n - 1))

    wrows = []
    for label, mask in [("All games", np.ones(len(games_sub), bool)),
                        ("Games with at least 0.1 million units sold", (games_sub["Total_Region_Sales"] >= 0.1).values)]:
        sub = games_sub[mask]
        for target in ["NA_Share_game", "EU_Share_game", "JP_Share_game", "Other_Share_game"]:
            wrows.append({
                "Sample": label, "Target": target, "n": len(sub),
                "AdjR2_Genre": weighted_adj_r2(sub[target].values, sub["Genre"], sub["Total_Region_Sales"].values),
                "AdjR2_Platform": weighted_adj_r2(sub[target].values, sub["Platform"], sub["Total_Region_Sales"].values),
            })
    print("\nRobustness check (all 4 regional shares; sales-weighted):")
    print(pd.DataFrame(wrows).round(3).to_string(index=False))

    # ------------------------------------------------------------------------------
    # 4. Visualize Genre and Platform by cluster and compare η²_H
    # ------------------------------------------------------------------------------
    # Figure 1: Regional sales-share matrix by Genre and Platform for each cluster
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    # Top 8 genres by total sales
    top8_genres = (
        games_sub.groupby("Genre")["Total_Region_Sales"]
        .sum()
        .sort_values(ascending=False)
        .head(8)
        .index.tolist()
    )

    g_all = games_sub.pivot_table(index="Cluster_Name", columns="Genre", values="Total_Region_Sales", aggfunc="sum", fill_value=0)
    g_pivot_pct = g_all.div(g_all.sum(axis=1), axis=0) * 100          # % of the cluster’s TOTAL sales
    g_plot = g_pivot_pct[top8_genres].copy()
    g_plot["Other"] = 100 - g_plot.sum(axis=1)
    g_plot.plot(kind="bar", stacked=True, ax=axes[0], colormap="tab20")

    axes[0].set_title("Sales mix of the top 8 genres by cluster (%)")
    axes[0].set_xlabel("Publisher cluster")
    axes[0].set_ylabel("Share of sales (%)")
    axes[0].tick_params(axis="x", rotation=15)
    axes[0].legend(title="Genre", bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)

    # Top 8 platforms by total sales
    top8_platforms = (
        games_sub.groupby("Platform")["Total_Region_Sales"]
        .sum()
        .sort_values(ascending=False)
        .head(8)
        .index.tolist()
    )

    p_all = games_sub.pivot_table(index="Cluster_Name", columns="Platform", values="Total_Region_Sales", aggfunc="sum", fill_value=0)
    p_pivot_pct = p_all.div(p_all.sum(axis=1), axis=0) * 100
    p_plot = p_pivot_pct[top8_platforms].copy()
    p_plot["Other"] = 100 - p_plot.sum(axis=1)
    p_plot.plot(kind="bar", stacked=True, ax=axes[1], colormap="Set3")

    axes[1].set_title("Sales mix of the top 8 platforms by cluster (%)")
    axes[1].set_xlabel("Publisher cluster")
    axes[1].set_ylabel("Share of sales (%)")
    axes[1].tick_params(axis="x", rotation=15)
    axes[1].legend(title="Platform", bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)

    plt.tight_layout()
    breakdown_plot_path = os.path.join(FIGURES_DIR, "rq3_genre_platform_by_cluster.png")
    plt.savefig(breakdown_plot_path, dpi=150, bbox_inches="tight")
    plt.show()

    # Figure 2: Compare η²_H for Genre and Platform across regional shares
    eta_wide = comp_df.pivot(index="Target_Share", columns="Grouping_Factor", values="Eta_Squared_H")
    eta_wide = eta_wide.loc[["NA_Share_game", "EU_Share_game", "JP_Share_game", "Other_Share_game"]]

    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    eta_wide.plot(kind="bar", ax=ax)
    ax.set_title("Association with regional sales shares: Genre vs. Platform (eta-squared)")
    ax.set_xlabel("Regional sales share (game-record level)")
    ax.set_ylabel("Effect size (Kruskal–Wallis eta-squared)")
    ax.set_xticklabels(["NA_Share", "EU_Share", "JP_Share", "Other_Share"], rotation=0)
    ax.legend(title="Grouping factor")
    ax.grid(True, axis="y", alpha=0.3)

    plt.tight_layout()
    eta_plot_path = os.path.join(FIGURES_DIR, "rq3_eta_squared_comparison.png")
    plt.savefig(eta_plot_path, dpi=150)
    plt.show()


    # ------------------------------------------------------------------------------
    # 5. Save Part 3 results
    # ------------------------------------------------------------------------------
    comp_out_path = os.path.join(OUTPUT_DIR, "rq3_genre_vs_platform_kruskal.csv")
    genre_out_path = os.path.join(OUTPUT_DIR, "rq3_top_genre_by_cluster.csv")
    platform_out_path = os.path.join(OUTPUT_DIR, "rq3_top_platform_by_cluster.csv")

    comp_df.to_csv(comp_out_path, index=False)
    genre_by_cluster_df.to_csv(genre_out_path, index=False)
    platform_by_cluster_df.to_csv(platform_out_path, index=False)

    from scipy.spatial.distance import pdist, squareform

    PLATFORM_FAMILY = {
        "NES": "Nintendo home", "SNES": "Nintendo home", "N64": "Nintendo home", "GC": "Nintendo home",
        "Wii": "Nintendo home", "WiiU": "Nintendo home",
        "GB": "Nintendo handheld", "GBA": "Nintendo handheld", "DS": "Nintendo handheld", "3DS": "Nintendo handheld",
        "PS": "Sony home", "PS2": "Sony home", "PS3": "Sony home", "PS4": "Sony home",
        "PSP": "Sony handheld", "PSV": "Sony handheld",
        "XB": "Microsoft", "X360": "Microsoft", "XOne": "Microsoft", "PC": "PC",
        "GEN": "Sega", "SAT": "Sega", "DC": "Sega", "SCD": "Sega", "GG": "Sega",
    }
    games_sub["Pub"] = games_sub[pub_col_in_games]
    games_sub["PlatformFamily"] = games_sub["Platform"].map(PLATFORM_FAMILY).fillna("Other legacy")
    pubs_order = pub_clustered["Publisher"].tolist()
    Y_shares = pub_clustered[SHARE_COLS].values
    group_labels = pub_clustered["Cluster_Name"].values


    def mix_matrix(df_in, dim_col, weight="sales"):
        """Each row represents a publisher; columns contain the share of each genre or platform family (by sales or game count)."""
        val, agg = ("Total_Region_Sales", "sum") if weight == "sales" else ("Name", "count")
        pv = df_in.pivot_table(index="Pub", columns=dim_col, values=val, aggfunc=agg, fill_value=0).astype(float)
        return pv.div(pv.sum(axis=1), axis=0).reindex(pubs_order).fillna(0.0)


    def permanova(D2, labels, nperm=999, seed=42):
        """PERMANOVA: R² and permutation p-value. D2 is the squared-distance matrix."""
        labels = np.asarray(labels); n = len(labels); groups = np.unique(labels); iu = np.triu_indices(n, 1)
        sst = D2[iu].sum() / n
        def ssw(l):
            s = 0.0
            for g in groups:
                idx = np.where(l == g)[0]; m = len(idx)
                if m > 1:
                    s += D2[np.ix_(idx, idx)][np.triu_indices(m, 1)].sum() / m
            return s
        def pseudo_f(l):
            w = ssw(l); return ((sst - w) / (len(groups) - 1)) / (w / (n - len(groups)))
        f_obs = pseudo_f(labels); r = np.random.default_rng(seed)
        cnt = sum(pseudo_f(r.permutation(labels)) >= f_obs for _ in range(nperm))
        return {"R2": (sst - ssw(labels)) / sst, "pseudo_F": f_obs, "p_perm": (cnt + 1) / (nperm + 1)}


    # C1. Are publisher clusters associated with publishers’ genre and platform-family composition?
    c1_rows = []
    for weight in ["sales", "count"]:
        for name, dim in [("Genre", "Genre"), ("Platform family", "PlatformFamily")]:
            M = mix_matrix(games_sub, dim, weight)
            D2 = squareform(pdist(np.sqrt(M.values))) ** 2            # squared Hellinger distance
            c1_rows.append({"Weight": weight, "Mix": name, **permanova(D2, group_labels)})
    c1_df = pd.DataFrame(c1_rows)
    print("\n--- RQ3 (publisher level): PERMANOVA of genre/platform mix by cluster ---")
    print(c1_df.round(4).to_string(index=False))


    # C2. Is regional composition more strongly associated with Genre or Platform? (multivariate RDA and variance partitioning)
    def ols_sse(Y, X):
        A = np.column_stack([np.ones(len(Y)), X])
        beta, *_ = np.linalg.lstsq(A, Y, rcond=None)
        fit = A @ beta
        return ((Y - fit) ** 2).sum(), fit

    def adj_r2(Y, X):
        n = len(Y); sst = ((Y - Y.mean(axis=0)) ** 2).sum(); sse, _ = ols_sse(Y, X)
        r2 = 1 - sse / sst; m = np.linalg.matrix_rank(X - X.mean(axis=0))
        return 1 - (1 - r2) * (n - 1) / (n - m - 1)

    def perm_unique(Y, Xb, Xa, nperm=999, seed=42):
        """Test the UNIQUE contribution of Xa after controlling for Xb (Freedman–Lane)."""
        n = len(Y); Xf = np.column_stack([Xb, Xa])
        sb, fb = ols_sse(Y, Xb); sf, _ = ols_sse(Y, Xf)
        q = np.linalg.matrix_rank(Xa - Xa.mean(axis=0)); pf = np.linalg.matrix_rank(Xf - Xf.mean(axis=0))
        f_obs = ((sb - sf) / q) / (sf / (n - pf - 1)); res = Y - fb; r = np.random.default_rng(seed); cnt = 0
        for _ in range(nperm):
            Yp = fb + res[r.permutation(n)]
            b_, _ = ols_sse(Yp, Xb); f_, _ = ols_sse(Yp, Xf)
            cnt += ((b_ - f_) / q) / (f_ / (n - pf - 1)) >= f_obs
        return (cnt + 1) / (nperm + 1)

    def drop_one(M):
        M = M.loc[:, M.sum() > 0]
        return M.iloc[:, :-1].values          # Drop one column to avoid perfect multicollinearity because shares sum to one

    def partition(mask, weight, label):
        pubs_m = [p for p, k in zip(pubs_order, mask) if k]
        G = drop_one(mix_matrix(games_sub, "Genre", weight).loc[pubs_m])
        P = drop_one(mix_matrix(games_sub, "PlatformFamily", weight).loc[pubs_m])
        Y = pub_clustered.loc[mask, SHARE_COLS].values
        a_g, a_p, a_gp = adj_r2(Y, G), adj_r2(Y, P), adj_r2(Y, np.column_stack([G, P]))
        return {"Scenario": label, "n": len(Y), "adjR2_Genre": a_g, "adjR2_Platform": a_p, "adjR2_both": a_gp,
                "Genre_unique": a_gp - a_p, "Platform_unique": a_gp - a_g, "Shared": a_g + a_p - a_gp,
                "p_Genre_unique": perm_unique(Y, P, G), "p_Platform_unique": perm_unique(Y, G, P)}

    holder = pub_clustered["Publisher"].str.contains("Nintendo|Sony|Microsoft|Sega", case=False, regex=True).values
    vp_df = pd.DataFrame([
        partition(np.ones(len(pub_clustered), bool), "sales", "All publishers (sales-weighted)"),
        partition(~holder, "sales", "Exclude platform owners"),
        partition(np.ones(len(pub_clustered), bool), "count", "All publishers (by game count)"),
    ])
    print("\n--- RQ3 (publisher level): regional composition ~ Genre + Platform family (adjusted R²) ---")
    print(vp_df.round(3).T.to_string(header=False))
    vp_df.to_csv(os.path.join(OUTPUT_DIR, "rq3_publisher_level_variation_partitioning.csv"), index=False)
    c1_df.to_csv(os.path.join(OUTPUT_DIR, "rq3_publisher_level_permanova.csv"), index=False)

    print("\nStep 3 results saved to:", OUTPUT_DIR, "and", FIGURES_DIR)
    print(f"  - {breakdown_plot_path}")
    print(f"  - {eta_plot_path}")
    print(f"  - {comp_out_path}")
    print(f"  - {genre_out_path}")
    print(f"  - {platform_out_path}")


if __name__ == "__main__":
    main()
