"""
data_preparation.py
Mục tiêu: Làm sạch dữ liệu vgsales.csv, kiểm tra chất lượng dữ liệu,
và xây dựng bảng cơ cấu doanh số theo từng Nhà phát hành (Publisher).
"""

import os
import numpy as np
import pandas as pd

from src.config import (
    DATA_PROCESSED,
    MIN_TITLES_BASELINE,
    RAW_DATA_PATH,
)


def main():
    # Đường dẫn & tham số dùng chung được khai báo trong src/config.py
    data_path = RAW_DATA_PATH
    if not data_path.exists():
        raise FileNotFoundError(
            f"Không tìm thấy '{data_path}'. Hãy đặt vgsales.csv vào thư mục data/raw/."
        )

    df_raw = pd.read_csv(data_path)
    print(f"Đã nạp dữ liệu từ: {data_path}")
    print(f"Kích thước dữ liệu gốc: {df_raw.shape[0]:,} dòng x {df_raw.shape[1]} cột")

    # Tạo thư mục lưu dữ liệu đã xử lý
    OUTPUT_DIR = DATA_PROCESSED
    os.makedirs(OUTPUT_DIR, exist_ok=True)


    # ------------------------------------------------------------------------------
    # 2. Kiểm tra chất lượng dữ liệu gốc & các điểm bất thường
    # ------------------------------------------------------------------------------
    REGION_COLS = ["NA_Sales", "EU_Sales", "JP_Sales", "Other_Sales"]
    ALL_SALES_COLS = REGION_COLS + ["Global_Sales"]

    print("\n--- KIỂM TRA DỮ LIỆU GỐC ---")
    print("Số lượng giá trị thiếu (NaN) theo từng cột:")
    print(df_raw.isnull().sum()[df_raw.isnull().sum() > 0])

    unknown_pub_count = (df_raw["Publisher"].astype(str).str.strip().str.lower() == "unknown").sum()
    print(f"Số dòng có Publisher là 'Unknown': {unknown_pub_count}")

    # Kiểm tra độ lệch giữa tổng 4 vùng và Global_Sales (do làm tròn thập phân)
    reg_sum_raw = df_raw[REGION_COLS].sum(axis=1)
    diff_raw = (df_raw["Global_Sales"] - reg_sum_raw).abs()
    print(f"Độ lệch lớn nhất giữa Global_Sales và tổng 4 vùng: {diff_raw.max():.4f} triệu bản")
    print(f"Số dòng có Global_Sales <= 0: {(df_raw['Global_Sales'] <= 0).sum()}")

    # Kiểm tra phân bố năm phát hành và dữ liệu sau năm 2016
    years_non_null = df_raw["Year"].dropna()
    print(f"Khoảng năm phát hành: {int(years_non_null.min())} - {int(years_non_null.max())}")
    print(f"Số dòng có Year > 2016: {(df_raw['Year'] > 2016).sum()}")


    # ------------------------------------------------------------------------------
    # 3. Làm sạch dữ liệu cấp bản ghi game (Game-Platform level)
    # ------------------------------------------------------------------------------
    df_clean = df_raw.copy()

    # Chuẩn hóa tên Publisher và loại bỏ các bản ghi thiếu hoặc không xác định
    df_clean["Publisher_clean"] = df_clean["Publisher"].astype(str).str.strip()
    invalid_publishers = {"", "nan", "none", "n/a", "na", "unknown"}

    # 3a. Chuẩn hóa tên Publisher bằng bảng ánh xạ có kiểm soát (KHÔNG dùng fuzzy matching tự động)
    PUBLISHER_MAP = {
        # Nhóm A: cùng một công ty (đổi tên / nhãn phụ / cách viết khác)
        "Square": "Square Enix", "SquareSoft": "Square Enix",
        "Activision Value": "Activision", "Activision Blizzard": "Activision",
        "Milestone": "Milestone S.r.l.", "Milestone S.r.l": "Milestone S.r.l.",
        "Ascaron Entertainment GmbH": "Ascaron Entertainment",
        "Interplay Productions": "Interplay",
        "Rebellion Developments": "Rebellion",
        "Codemasters Online": "Codemasters",
        "Hudson Entertainment": "Hudson Soft",
        "Marvelous Entertainment": "Marvelous Interactive", "Marvelous Games": "Marvelous Interactive",
        "Zoo Games": "Zoo Digital Publishing",
        "Ubisoft Annecy": "Ubisoft",
        # Chi nhánh theo vùng của Sony: gộp để cơ cấu vùng không bị quyết định sẵn bởi tên chi nhánh
        "Sony Computer Entertainment America": "Sony Computer Entertainment",
        "Sony Computer Entertainment Europe": "Sony Computer Entertainment",
    }
    # KHÔNG gộp: "Marvel Entertainment" (khác Marvelous), "Sony Online Entertainment", "Sony Music Entertainment",
    #            "Electronic Arts Victor" (nhãn Nhật của EA, gộp sẽ làm lệch cơ cấu JP của EA).
    # Nhóm B (cần quyết định có chủ ý và ghi vào README): "Enix Corporation", "Square EA", "Infogrames"->"Atari", "Koch Media"->"Deep Silver".
    n_pub_before = df_clean["Publisher_clean"].nunique()
    df_clean["Publisher_clean"] = df_clean["Publisher_clean"].replace(PUBLISHER_MAP)
    print(f"Chuẩn hóa tên Publisher: {n_pub_before} -> {df_clean['Publisher_clean'].nunique()} tên")


    df_clean = df_clean[
        df_clean["Publisher"].notna()
        & (~df_clean["Publisher_clean"].str.lower().isin(invalid_publishers))
    ].copy()

    # Đảm bảo không có giá trị doanh số âm và giữ các dòng có tổng doanh số > 0
    for col in ALL_SALES_COLS:
        df_clean[col] = pd.to_numeric(df_clean[col], errors="coerce").fillna(0.0)

    df_clean["Calc_Global_Sales"] = df_clean[REGION_COLS].sum(axis=1)
    df_clean = df_clean[df_clean["Calc_Global_Sales"] > 0].copy()

    # 3b. Loại bản ghi có năm phát hành không hợp lệ (> 2016; dữ liệu gốc chỉ có 4 dòng)
    bad_year = df_clean["Year"] > 2016
    print(f"Loại {int(bad_year.sum())} dòng có Year > 2016")
    df_clean = df_clean[~bad_year].copy()

    # 3c. Loại bản ghi trùng (cùng Name + Platform + Year); giữ dòng đứng trước (Rank nhỏ hơn = doanh số lớn hơn)
    dup_mask = df_clean.duplicated(subset=["Name", "Platform", "Year"], keep="first")
    print(f"Loại {int(dup_mask.sum())} dòng trùng Name+Platform+Year:")
    print(df_clean.loc[dup_mask, ["Rank", "Name", "Platform", "Year", "Publisher_clean", "Global_Sales"]].to_string(index=False))
    df_clean = df_clean[~dup_mask].copy()
    # Lưu ý: Need for Speed: Most Wanted (2005 vs 2012) là hai game khác nhau -> khác Year nên KHÔNG bị loại.

    # Xử lý kiểu số nguyên cho Year (giữ NaN bằng nullable Int64 để không mất dòng khi phân tích không theo năm)
    df_clean["Year_clean"] = pd.to_numeric(df_clean["Year"], errors="coerce").round().astype("Int64")

    # Gắn nhãn giai đoạn thời gian phục vụ RQ4 (khi có Year_clean)
    def assign_era(year_val):
        if pd.isna(year_val):
            return "Unknown_Year"
        if year_val < 2000:
            return "Pre-2000 (<2000)"
        elif year_val <= 2008:
            return "2000-2008"
        else:
            return "2009 onwards (>=2009)"

    df_clean["Era"] = df_clean["Year_clean"].apply(assign_era)

    print("\n--- SAU KHI LÀM SẠCH CẤP BẢN GHI ---")
    print(f"Số dòng hợp lệ còn lại: {len(df_clean):,} (loại {len(df_raw) - len(df_clean):,} dòng)")
    print(f"Số nhà phát hành hợp lệ: {df_clean['Publisher_clean'].nunique()}")
    print("Phân bố theo giai đoạn (Era):")
    print(df_clean["Era"].value_counts())


    # ------------------------------------------------------------------------------
    # 4. Xây dựng bảng cơ cấu doanh số theo Nhà phát hành (Publisher level)
    # ------------------------------------------------------------------------------
    pub_df = (
        df_clean.groupby("Publisher_clean", as_index=False)
        .agg(
            num_games=("Name", "count"),
            unique_titles=("Name", "nunique"),
            num_platforms=("Platform", "nunique"),
            num_genres=("Genre", "nunique"),
            min_year=("Year_clean", "min"),
            max_year=("Year_clean", "max"),
            NA_Sales=("NA_Sales", "sum"),
            EU_Sales=("EU_Sales", "sum"),
            JP_Sales=("JP_Sales", "sum"),
            Other_Sales=("Other_Sales", "sum"),
            Reported_Global_Sales=("Global_Sales", "sum"),
            Total_Region_Sales=("Calc_Global_Sales", "sum"),
        )
        .rename(columns={"Publisher_clean": "Publisher"})
    )

    # Tính tỷ trọng (%) của từng vùng trên tổng doanh số 4 vùng của nhà phát hành
    SHARE_COLS = ["NA_Share", "EU_Share", "JP_Share", "Other_Share"]
    for reg_col, share_col in zip(REGION_COLS, SHARE_COLS):
        pub_df[share_col] = pub_df[reg_col] / pub_df["Total_Region_Sales"]

    # Kiểm tra tổng tỷ trọng của mỗi nhà phát hành luôn bằng 1.0
    max_share_err = (pub_df[SHARE_COLS].sum(axis=1) - 1.0).abs().max()
    assert max_share_err < 1e-9, f"Lỗi tổng tỷ trọng không bằng 1: {max_share_err}"

    # Sắp xếp theo tổng doanh số giảm dần
    pub_df = pub_df.sort_values("Total_Region_Sales", ascending=False).reset_index(drop=True)

    # Tạo tập dữ liệu chuẩn (mặc định >= 10 game) để dùng làm baseline cho RQ1-RQ3
    pub_min10 = pub_df[pub_df["unique_titles"] >= MIN_TITLES_BASELINE].reset_index(drop=True)

    print("\n--- TỔNG HỢP BẢNG CẤP NHÀ PHÁT HÀNH ---")
    print(f"Tổng số nhà phát hành: {len(pub_df)}")
    print(f"Số nhà phát hành có >= 5 game:  {(pub_df['unique_titles'] >= 5).sum()}")
    print(f"Số nhà phát hành có >= 10 game: {(pub_df['unique_titles'] >= 10).sum()} (dùng làm baseline)")
    print(f"Số nhà phát hành có >= 20 game: {(pub_df['unique_titles'] >= 20).sum()}")

    print("\nTop 10 nhà phát hành theo tổng doanh số và cơ cấu vùng (%):")
    preview_cols = ["Publisher", "num_games", "Total_Region_Sales"] + SHARE_COLS
    preview_df = pub_df[preview_cols].head(10).copy()
    preview_df["Total_Region_Sales"] = preview_df["Total_Region_Sales"].round(2)
    for sc in SHARE_COLS:
        preview_df[sc] = (preview_df[sc] * 100).round(1)
    print(preview_df.to_string(index=False))


    # ------------------------------------------------------------------------------
    # 5. Lưu dữ liệu đã xử lý ra file
    # ------------------------------------------------------------------------------
    clean_games_path = os.path.join(OUTPUT_DIR, "games_clean.csv")
    pubs_all_path = os.path.join(OUTPUT_DIR, "publishers_all.csv")
    pubs_min10_path = os.path.join(OUTPUT_DIR, "publishers_min10.csv")

    df_clean.to_csv(clean_games_path, index=False)
    pub_df.to_csv(pubs_all_path, index=False)
    pub_min10.to_csv(pubs_min10_path, index=False)

    print("\nĐã lưu thành công các file đầu ra:")
    print(f"  - {clean_games_path} ({len(df_clean):,} dòng)")
    print(f"  - {pubs_all_path} ({len(pub_df):,} nhà phát hành)")
    print(f"  - {pubs_min10_path} ({len(pub_min10):,} nhà phát hành)")


if __name__ == "__main__":
    main()
