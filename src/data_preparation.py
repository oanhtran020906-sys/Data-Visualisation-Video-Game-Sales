"""
data_preparation.py
Purpose: Clean vgsales.csv, audit data quality,
and build the sales-composition table for each Publisher.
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
    # Shared paths and parameters defined in src/config.py
    data_path = RAW_DATA_PATH
    if not data_path.exists():
        raise FileNotFoundError(
            f"Could not find '{data_path}'. Place vgsales.csv in the data/raw/ directory."
        )

    df_raw = pd.read_csv(data_path)
    print(f"Loaded data from: {data_path}")
    print(f"Raw data shape: {df_raw.shape[0]:,} rows x {df_raw.shape[1]} columns")

    # Create output directory for processed data
    OUTPUT_DIR = DATA_PROCESSED
    os.makedirs(OUTPUT_DIR, exist_ok=True)


    # ------------------------------------------------------------------------------
    # 2. Audit raw data quality & anomalies
    # ------------------------------------------------------------------------------
    REGION_COLS = ["NA_Sales", "EU_Sales", "JP_Sales", "Other_Sales"]
    ALL_SALES_COLS = REGION_COLS + ["Global_Sales"]

    print("\n--- RAW DATA CHECK ---")
    print("Missing values (NaN) per column:")
    print(df_raw.isnull().sum()[df_raw.isnull().sum() > 0])

    unknown_pub_count = (df_raw["Publisher"].astype(str).str.strip().str.lower() == "unknown").sum()
    print(f"Rows with Publisher equal to 'Unknown': {unknown_pub_count}")

    # Check gap between Global_Sales and the sum of the four regions (due to decimal rounding)
    reg_sum_raw = df_raw[REGION_COLS].sum(axis=1)
    diff_raw = (df_raw["Global_Sales"] - reg_sum_raw).abs()
    print(f"Largest gap between Global_Sales and the sum of the 4 regions: {diff_raw.max():.4f} million copies")
    print(f"Rows with Global_Sales <= 0: {(df_raw['Global_Sales'] <= 0).sum()}")

    # Check release-year range and rows after 2016
    years_non_null = df_raw["Year"].dropna()
    print(f"Release year range: {int(years_non_null.min())} - {int(years_non_null.max())}")
    print(f"Rows with Year > 2016: {(df_raw['Year'] > 2016).sum()}")


    # ------------------------------------------------------------------------------
    # 3. Clean data at game-platform record level
    # ------------------------------------------------------------------------------
    df_clean = df_raw.copy()

    # Standardise Publisher names and remove missing or unknown records
    df_clean["Publisher_clean"] = df_clean["Publisher"].astype(str).str.strip()
    invalid_publishers = {"", "nan", "none", "n/a", "na", "unknown"}

    # 3a. Standardise Publisher names via a controlled mapping table (NO automatic fuzzy matching)
    PUBLISHER_MAP = {
        # Group A: same company (rebrand / subsidiary label / spelling variant)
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
        # Sony regional branches: merged so regional mix is not predetermined by branch name
        "Sony Computer Entertainment America": "Sony Computer Entertainment",
        "Sony Computer Entertainment Europe": "Sony Computer Entertainment",
    }
    # DO NOT merge: "Marvel Entertainment" (distinct from Marvelous), "Sony Online Entertainment", "Sony Music Entertainment",
    #               "Electronic Arts Victor" (EA's Japanese label; merging would distort EA's JP share).
    # Group B (requires deliberate decision and documentation in README): "Enix Corporation", "Square EA", "Infogrames"->"Atari", "Koch Media"->"Deep Silver".
    n_pub_before = df_clean["Publisher_clean"].nunique()
    df_clean["Publisher_clean"] = df_clean["Publisher_clean"].replace(PUBLISHER_MAP)
    print(f"Standardised Publisher names: {n_pub_before} -> {df_clean['Publisher_clean'].nunique()} names")


    df_clean = df_clean[
        df_clean["Publisher"].notna()
        & (~df_clean["Publisher_clean"].str.lower().isin(invalid_publishers))
    ].copy()

    # Ensure no negative sales values and keep rows with total sales > 0
    for col in ALL_SALES_COLS:
        df_clean[col] = pd.to_numeric(df_clean[col], errors="coerce").fillna(0.0)

    df_clean["Calc_Global_Sales"] = df_clean[REGION_COLS].sum(axis=1)
    df_clean = df_clean[df_clean["Calc_Global_Sales"] > 0].copy()

    # 3b. Drop rows with invalid release year (> 2016; only 4 rows in raw data)
    bad_year = df_clean["Year"] > 2016
    print(f"Dropped {int(bad_year.sum())} rows with Year > 2016")
    df_clean = df_clean[~bad_year].copy()

    # 3c. Drop duplicate rows (same Name + Platform + Year); keep the first row (smaller Rank = higher sales)
    dup_mask = df_clean.duplicated(subset=["Name", "Platform", "Year"], keep="first")
    print(f"Dropped {int(dup_mask.sum())} duplicate rows on Name+Platform+Year:")
    print(df_clean.loc[dup_mask, ["Rank", "Name", "Platform", "Year", "Publisher_clean", "Global_Sales"]].to_string(index=False))
    df_clean = df_clean[~dup_mask].copy()
    # Note: Need for Speed: Most Wanted (2005 vs 2012) are two distinct games -> different Year, so NOT dropped.

    # Convert Year to integer (preserve NaN with nullable Int64 so non-period analyses keep these rows)
    df_clean["Year_clean"] = pd.to_numeric(df_clean["Year"], errors="coerce").round().astype("Int64")

    # Label time periods for RQ4 (when Year_clean is available)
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

    print("\n--- AFTER RECORD-LEVEL CLEANING ---")
    print(f"Valid rows remaining: {len(df_clean):,} (dropped {len(df_raw) - len(df_clean):,} rows)")
    print(f"Valid publishers: {df_clean['Publisher_clean'].nunique()}")
    print("Distribution by period (Era):")
    print(df_clean["Era"].value_counts())


    # ------------------------------------------------------------------------------
    # 4. Build sales-composition table by Publisher (Publisher level)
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

    # Compute each region's share of the publisher's 4-region sales total
    SHARE_COLS = ["NA_Share", "EU_Share", "JP_Share", "Other_Share"]
    for reg_col, share_col in zip(REGION_COLS, SHARE_COLS):
        pub_df[share_col] = pub_df[reg_col] / pub_df["Total_Region_Sales"]

    # Verify that each publisher's regional shares sum to 1.0
    max_share_err = (pub_df[SHARE_COLS].sum(axis=1) - 1.0).abs().max()
    assert max_share_err < 1e-9, f"Regional shares do not sum to 1: {max_share_err}"

    # Sort by total sales descending
    pub_df = pub_df.sort_values("Total_Region_Sales", ascending=False).reset_index(drop=True)

    # Build the baseline table (default >= 10 distinct titles) for RQ1-RQ3
    pub_min10 = pub_df[pub_df["unique_titles"] >= MIN_TITLES_BASELINE].reset_index(drop=True)

    print("\n--- PUBLISHER-LEVEL SUMMARY ---")
    print(f"Total publishers: {len(pub_df)}")
    print(f"Publishers with >= 5 distinct titles:  {(pub_df['unique_titles'] >= 5).sum()}")
    print(f"Publishers with >= 10 distinct titles: {(pub_df['unique_titles'] >= 10).sum()} (baseline)")
    print(f"Publishers with >= 20 distinct titles: {(pub_df['unique_titles'] >= 20).sum()}")

    print("\nTop 10 publishers by total sales and regional mix (%):")
    preview_cols = ["Publisher", "num_games", "Total_Region_Sales"] + SHARE_COLS
    preview_df = pub_df[preview_cols].head(10).copy()
    preview_df["Total_Region_Sales"] = preview_df["Total_Region_Sales"].round(2)
    for sc in SHARE_COLS:
        preview_df[sc] = (preview_df[sc] * 100).round(1)
    print(preview_df.to_string(index=False))


    # ------------------------------------------------------------------------------
    # 5. Save processed datasets to disk
    # ------------------------------------------------------------------------------
    clean_games_path = os.path.join(OUTPUT_DIR, "games_clean.csv")
    pubs_all_path = os.path.join(OUTPUT_DIR, "publishers_all.csv")
    pubs_min10_path = os.path.join(OUTPUT_DIR, "publishers_min10.csv")

    df_clean.to_csv(clean_games_path, index=False)
    pub_df.to_csv(pubs_all_path, index=False)
    pub_min10.to_csv(pubs_min10_path, index=False)

    print("\nSaved output files successfully:")
    print(f"  - {clean_games_path} ({len(df_clean):,} rows)")
    print(f"  - {pubs_all_path} ({len(pub_df):,} publishers)")
    print(f"  - {pubs_min10_path} ({len(pub_min10):,} publishers)")


if __name__ == "__main__":
    main()