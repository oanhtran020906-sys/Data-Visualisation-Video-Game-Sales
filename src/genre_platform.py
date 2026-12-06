"""
genre_platform.py
Mục tiêu (RQ3):
  1. Phân tích mối liên hệ giữa các cụm nhà phát hành (Cluster) với Thể loại
     (Genre) và Hệ máy (Platform) theo số lượng game và doanh số vùng.
  2. So sánh mức độ gắn kết của Genre và Platform với sự khác biệt cơ cấu
     vùng miền (qua kiểm định Kruskal-Wallis & effect size eta^2_H).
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
    # 1. Nạp dữ liệu đã phân cụm (Phần 2) & dữ liệu game sạch (Phần 1)
    # ------------------------------------------------------------------------------
    CLUSTERED_PUB_PATH = DATA_PROCESSED / "rq1_rq2" / "publishers_min10_clustered.csv"
    CLEAN_GAMES_PATH = DATA_PROCESSED / "games_clean.csv"

    REGION_COLS = ["NA_Sales", "EU_Sales", "JP_Sales", "Other_Sales"]
    SHARE_COLS = ["NA_Share", "EU_Share", "JP_Share", "Other_Share"]

    if os.path.exists(CLUSTERED_PUB_PATH) and os.path.exists(CLEAN_GAMES_PATH):
        pub_clustered = pd.read_csv(CLUSTERED_PUB_PATH)
        games_clean = pd.read_csv(CLEAN_GAMES_PATH)
        print(f"Đã nạp dữ liệu từ: {CLUSTERED_PUB_PATH} và {CLEAN_GAMES_PATH}")
    else:
        raise FileNotFoundError("Thiếu data/processed/rq1_rq2/publishers_min10_clustered.csv hoặc data/processed/games_clean.csv. Hãy chạy bước 1 và bước 2 trước.")

    OUTPUT_DIR = DATA_PROCESSED / "rq3"          # bảng kết quả (.csv)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(FIGURES_DIR, exist_ok=True)       # hình (.png)

    # Chuẩn hóa tên cột Publisher trong games_clean
    pub_col_in_games = "Publisher_clean" if "Publisher_clean" in games_clean.columns else "Publisher"
    if "Total_Region_Sales" not in games_clean.columns:
        games_clean["Total_Region_Sales"] = games_clean[REGION_COLS].sum(axis=1)

    # Ghép nhãn Cluster của nhà phát hành vào từng bản ghi game (thuộc nhóm baseline)
    games_sub = games_clean.merge(
        pub_clustered[["Publisher", "Cluster", "Cluster_Name"]],
        left_on=pub_col_in_games,
        right_on="Publisher",
        how="inner",
    ).copy()

    # Tính tỷ trọng vùng của từng bản ghi game (phục vụ so sánh Genre vs Platform)
    for r_col in REGION_COLS:
        share_name = r_col.replace("_Sales", "_Share_game")
        games_sub[share_name] = games_sub[r_col] / games_sub["Total_Region_Sales"]

    print(f"Số bản ghi game thuộc các nhà phát hành baseline: {len(games_sub):,}")


    # ------------------------------------------------------------------------------
    # 2. Phân bố Genre và Platform theo từng Cụm nhà phát hành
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
                f"{r[dim_col]} ({r['sales_share_pct']}% doanh số, {r['games_share_pct']}% game)"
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

    print("\n--- RQ3: TOP THỂ LOẠI (GENRE) THEO TỪNG CỤM ---")
    for _, r in genre_by_cluster_df.iterrows():
        print(f"Cụm {r['Cluster']} [{r['Cluster_Name']}]:\n  -> {r['Top_4_Genre']}")

    print("\n--- RQ3: TOP HỆ MÁY (PLATFORM) THEO TỪNG CỤM ---")
    for _, r in platform_by_cluster_df.iterrows():
        print(f"Cụm {r['Cluster']} [{r['Cluster_Name']}]:\n  -> {r['Top_4_Platform']}")


    # ------------------------------------------------------------------------------
    # 3. So sánh mức độ gắn kết với sự khác biệt vùng miền: Genre vs. Platform
    # ------------------------------------------------------------------------------
    def kruskal_effect_size(df_in, group_col, target_col):
        groups = [g[target_col].values for _, g in df_in.groupby(group_col) if len(g) > 1]
        h_stat, p_val = kruskal(*groups)
        n_obs = len(df_in)
        k_groups = len(groups)
        # Công thức eta-squared dựa trên thống kê Kruskal-Wallis: (H - k + 1) / (n - k)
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
    print("\n--- RQ3: SO SÁNH MỨC ĐỘ GẮN KẾT VÙNG MIỀN GIỮA GENRE VÀ PLATFORM ---")
    print(
        comp_df.drop(columns=["p_value"]).to_string(     # bỏ p-value: với n = 15.187 luôn ~0
            index=False,
            formatters={
                "Kruskal_H": lambda x: f"{x:,.2f}",
                "Eta_Squared_H": lambda x: f"{x:.4f}",
            },
        )
    )

    # Tóm tắt trung bình eta^2_H qua các vùng để kết luận nhanh Genre vs Platform
    avg_eta = comp_df.groupby("Grouping_Factor")["Eta_Squared_H"].mean().sort_values(ascending=False)
    print("\nĐộ lớn hiệu ứng trung bình (Eta_Squared_H) qua 4 tỷ trọng vùng:")
    for factor_name, val in avg_eta.items():
        print(f"  - {factor_name}: {val:.4f}")
    stronger_factor = avg_eta.index[0]
    print(f"=> Kết luận sơ bộ: '{stronger_factor}' có mức gắn kết với khác biệt tỷ trọng vùng miền cao hơn.")
    # Kiểm tra độ vững (bổ sung): R² hiệu chỉnh CÓ TRỌNG SỐ doanh số, để game doanh số rất thấp không gây nhiễu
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
    for label, mask in [("Tất cả game", np.ones(len(games_sub), bool)),
                        ("Chỉ game >= 0,1 triệu bản", (games_sub["Total_Region_Sales"] >= 0.1).values)]:
        sub = games_sub[mask]
        for target in ["NA_Share_game", "EU_Share_game", "JP_Share_game", "Other_Share_game"]:
            wrows.append({
                "Mau": label, "Target": target, "n": len(sub),
                "AdjR2_Genre": weighted_adj_r2(sub[target].values, sub["Genre"], sub["Total_Region_Sales"].values),
                "AdjR2_Platform": weighted_adj_r2(sub[target].values, sub["Platform"], sub["Total_Region_Sales"].values),
            })
    print("\nKiểm tra độ vững (JP_Share_game, trọng số = doanh số):")
    print(pd.DataFrame(wrows).round(3).to_string(index=False))

    # ------------------------------------------------------------------------------
    # 4. Trực quan hóa Genre & Platform theo Cụm và So sánh Eta^2_H
    # ------------------------------------------------------------------------------
    # Biểu đồ 1: Ma trận tỷ trọng doanh số theo Genre & Platform cho từng Cụm
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    # Top 8 Genre theo tổng doanh số
    top8_genres = (
        games_sub.groupby("Genre")["Total_Region_Sales"]
        .sum()
        .sort_values(ascending=False)
        .head(8)
        .index.tolist()
    )

    g_all = games_sub.pivot_table(index="Cluster_Name", columns="Genre", values="Total_Region_Sales", aggfunc="sum", fill_value=0)
    g_pivot_pct = g_all.div(g_all.sum(axis=1), axis=0) * 100          # % trên TOÀN BỘ doanh số của cụm
    g_plot = g_pivot_pct[top8_genres].copy()
    g_plot["Khác"] = 100 - g_plot.sum(axis=1)
    g_plot.plot(kind="bar", stacked=True, ax=axes[0], colormap="tab20")

    axes[0].set_title("Cơ cấu doanh số Top 8 Thể loại (Genre) theo Cụm (%)")
    axes[0].set_xlabel("Cụm nhà phát hành")
    axes[0].set_ylabel("Tỷ trọng doanh số (%)")
    axes[0].tick_params(axis="x", rotation=15)
    axes[0].legend(title="Genre", bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)

    # Top 8 Platform theo tổng doanh số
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
    p_plot["Khác"] = 100 - p_plot.sum(axis=1)
    p_plot.plot(kind="bar", stacked=True, ax=axes[1], colormap="Set3")

    axes[1].set_title("Cơ cấu doanh số Top 8 Hệ máy (Platform) theo Cụm (%)")
    axes[1].set_xlabel("Cụm nhà phát hành")
    axes[1].set_ylabel("Tỷ trọng doanh số (%)")
    axes[1].tick_params(axis="x", rotation=15)
    axes[1].legend(title="Platform", bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)

    plt.tight_layout()
    breakdown_plot_path = os.path.join(FIGURES_DIR, "rq3_genre_platform_by_cluster.png")
    plt.savefig(breakdown_plot_path, dpi=150, bbox_inches="tight")
    plt.show()

    # Biểu đồ 2: So sánh Eta^2_H giữa Genre và Platform trên từng tỷ trọng vùng
    eta_wide = comp_df.pivot(index="Target_Share", columns="Grouping_Factor", values="Eta_Squared_H")
    eta_wide = eta_wide.loc[["NA_Share_game", "EU_Share_game", "JP_Share_game", "Other_Share_game"]]

    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    eta_wide.plot(kind="bar", ax=ax)
    ax.set_title("Mức độ gắn kết với tỷ trọng vùng miền: Genre vs. Platform (Eta-squared)")
    ax.set_xlabel("Tỷ trọng doanh số vùng (cấp bản ghi game)")
    ax.set_ylabel("Effect Size (Eta-squared từ Kruskal-Wallis)")
    ax.set_xticklabels(["NA_Share", "EU_Share", "JP_Share", "Other_Share"], rotation=0)
    ax.legend(title="Yếu tố phân nhóm")
    ax.grid(True, axis="y", alpha=0.3)

    plt.tight_layout()
    eta_plot_path = os.path.join(FIGURES_DIR, "rq3_eta_squared_comparison.png")
    plt.savefig(eta_plot_path, dpi=150)
    plt.show()


    # ------------------------------------------------------------------------------
    # 5. Lưu kết quả Phần 3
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
        """Mỗi hàng = một nhà phát hành; cột = tỷ trọng từng genre / platform-family (theo doanh số hoặc số game)."""
        val, agg = ("Total_Region_Sales", "sum") if weight == "sales" else ("Name", "count")
        pv = df_in.pivot_table(index="Pub", columns=dim_col, values=val, aggfunc=agg, fill_value=0).astype(float)
        return pv.div(pv.sum(axis=1), axis=0).reindex(pubs_order).fillna(0.0)


    def permanova(D2, labels, nperm=999, seed=42):
        """PERMANOVA: R² và p-value hoán vị. D2 = ma trận khoảng cách bình phương."""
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


    # C1. Cụm (K-means) có gắn với cơ cấu genre / platform-family của nhà phát hành không?
    c1_rows = []
    for weight in ["sales", "count"]:
        for name, dim in [("Genre", "Genre"), ("Platform family", "PlatformFamily")]:
            M = mix_matrix(games_sub, dim, weight)
            D2 = squareform(pdist(np.sqrt(M.values))) ** 2            # khoảng cách Hellinger bình phương
            c1_rows.append({"Trọng số": weight, "Cơ cấu": name, **permanova(D2, group_labels)})
    c1_df = pd.DataFrame(c1_rows)
    print("\n--- RQ3 (cấp nhà phát hành): PERMANOVA cơ cấu genre/platform ~ cụm ---")
    print(c1_df.round(4).to_string(index=False))


    # C2. Genre hay Platform gắn với cơ cấu vùng nhiều hơn? (phân tách phương sai, RDA đa biến)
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
        """Kiểm định phần đóng góp RIÊNG của Xa sau khi đã kiểm soát Xb (Freedman–Lane)."""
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
        return M.iloc[:, :-1].values          # bỏ 1 cột để tránh cộng tuyến do tổng tỷ trọng = 1

    def partition(mask, weight, label):
        pubs_m = [p for p, k in zip(pubs_order, mask) if k]
        G = drop_one(mix_matrix(games_sub, "Genre", weight).loc[pubs_m])
        P = drop_one(mix_matrix(games_sub, "PlatformFamily", weight).loc[pubs_m])
        Y = pub_clustered.loc[mask, SHARE_COLS].values
        a_g, a_p, a_gp = adj_r2(Y, G), adj_r2(Y, P), adj_r2(Y, np.column_stack([G, P]))
        return {"Kịch bản": label, "n": len(Y), "adjR2_Genre": a_g, "adjR2_Platform": a_p, "adjR2_cả_hai": a_gp,
                "Genre_riêng": a_gp - a_p, "Platform_riêng": a_gp - a_g, "Chung": a_g + a_p - a_gp,
                "p_Genre_riêng": perm_unique(Y, P, G), "p_Platform_riêng": perm_unique(Y, G, P)}

    holder = pub_clustered["Publisher"].str.contains("Nintendo|Sony|Microsoft|Sega", case=False, regex=True).values
    vp_df = pd.DataFrame([
        partition(np.ones(len(pub_clustered), bool), "sales", "Tất cả nhà phát hành (theo doanh số)"),
        partition(~holder, "sales", "Loại chủ sở hữu nền tảng"),
        partition(np.ones(len(pub_clustered), bool), "count", "Tất cả (theo số game)"),
    ])
    print("\n--- RQ3 (cấp nhà phát hành): cơ cấu vùng ~ Genre + Platform-family (R² hiệu chỉnh) ---")
    print(vp_df.round(3).T.to_string(header=False))
    vp_df.to_csv(os.path.join(OUTPUT_DIR, "rq3_publisher_level_variation_partitioning.csv"), index=False)
    c1_df.to_csv(os.path.join(OUTPUT_DIR, "rq3_publisher_level_permanova.csv"), index=False)

    print("\nĐã lưu kết quả bước 3 tại:", OUTPUT_DIR, "và", FIGURES_DIR)
    print(f"  - {breakdown_plot_path}")
    print(f"  - {eta_plot_path}")
    print(f"  - {comp_out_path}")
    print(f"  - {genre_out_path}")
    print(f"  - {platform_out_path}")


if __name__ == "__main__":
    main()
