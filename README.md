# Regional Taste Profiles in the Video Game Market

**A PCA and Clustering Analysis of Publisher Sales Composition**

This project asks whether video game publishers fall into distinct groups according to *where* their games sell: North America (NA), Europe (EU), Japan (JP) or the rest of the world (Other). Each publisher is described by four regional sales shares that add up to 1. The shares are explored with **PCA** and grouped with **K-means**, the grouping is cross-checked with **Ward hierarchical clustering**, and its stability is tested under different analysis choices. Data: `vgsales.csv`.

Individual final project for *Research Through Data Visualisation* (Faculty of Data Science and Artificial Intelligence, National Economics University).

## Table of contents

1. [Research questions and main findings](#1-research-questions-and-main-findings)
2. [Project structure](#2-project-structure)
3. [Quick start](#3-quick-start)
4. [Data](#4-data)
5. [Installation, step by step](#5-installation-step-by-step)
6. [How to run](#6-how-to-run)
7. [Pipeline in detail](#7-pipeline-in-detail)
8. [Parameters and random seeds](#8-parameters-and-random-seeds)
9. [Reproducing the reported results](#9-reproducing-the-reported-results)
10. [Troubleshooting](#10-troubleshooting)
11. [Limitations](#11-limitations)

---

## 1. Research questions and main findings

| RQ | Question | Step |
|---|---|---|
| RQ1 | How many distinct groups of publishers emerge from their regional sales composition (NA, EU, JP, Other)? | 2 |
| RQ2 | What are the main dimensions of variation, and is a "Western vs. Japanese market" axis dominant? | 2 |
| RQ3 | How do the groups relate to genres and platforms, and are regional differences more closely tied to genre or to platform? | 3 |
| RQ4 | Are the groups robust to the clustering algorithm, the data transformation, the minimum number of games, and the time period? | 4 |

**Main findings** (baseline of 134 publishers with at least 10 distinct titles; `SELECTED_K = 2`):

- **RQ1.** The silhouette score is highest for two clusters (0.656), so the data support two groups: a large *not Japan-focused* group (93 publishers; mean shares NA 58.0%, EU 27.3%, JP 6.5%) and a *Japan-heavy* group (41 publishers; JP 79.8%). The Japan-heavy group is 31% of publishers but only about 8% of sales. The boundary between the groups is a continuum: 14 publishers lie in the 20–50% Japan-share band.
- **RQ2.** PC1 explains 85.7% of the variance and contrasts JP against NA and EU. PC2 explains 14.0% and contrasts NA against EU. The two clusters separate publishers along PC1 (η² = 0.855) but not along PC2 (η² = 0.010).
- **RQ3.** The clusters differ clearly in genre (Role-Playing is 41.4% of sales in the Japan-heavy group). For individual games, platform is more strongly tied to regional share than genre (mean η² 0.268 vs. 0.071). At publisher level the two are close, with genre slightly ahead and a large shared part (adjusted R² 0.422 for genre, 0.388 for platform family, 0.515 together).
- **RQ4.** The two-group split is stable across Ward clustering (ARI 0.77), standardisation (ARI 0.94), minimum-title thresholds (ARI 1.00 and 0.94) and three time periods (93–97% of publishers keep their group). The CLR transformation is the exception: its result depends on the constant `eps` (ARI 0.35–0.77).

Each notebook contains the detailed explanation and interpretation behind these statements.

## 2. Project structure

```
Data-Visualisation/
├── data/
│   ├── raw/                     # vgsales.csv (original data, never edited)
│   └── processed/               # games_clean.csv, publishers_*.csv, plus rq1_rq2/, rq3/, rq4/ result tables
├── figures/                     # exported figures (.png) for the paper and slides
├── notebooks/
│   ├── 01_data_preparing.ipynb        # step 1
│   ├── 02_rq1_rq2_pca_kmeans.ipynb    # step 2
│   ├── 03_rq3_genre_platform.ipynb    # step 3
│   └── 04_rq4_robustness.ipynb        # step 4
├── references/                  # literature and reference material
├── slides/                      # defence slides
├── src/
│   ├── config.py                # paths and parameters (SELECTED_K, RANDOM_STATE, ...)
│   ├── data_preparation.py      # step 1: cleaning, publisher-level table
│   ├── pca_kmeans.py            # step 2: RQ1 (K-means) and RQ2 (PCA)
│   ├── genre_platform.py        # step 3: RQ3 (genre vs. platform)
│   ├── robustness.py            # step 4: RQ4 (robustness)
│   └── run_all.py               # runs all four steps
├── README.md
└── requirements.txt
```

All analysis logic lives in `src/`. Each notebook only calls the `main()` function of one module and displays the results, so running the notebooks or running the modules from the terminal gives the same output. Every notebook starts with a short explanation (research question, input and output files, method, how to read the results) and ends with the results of the last run and an interpretation.

## 3. Quick start

Run these commands from the project root (details in sections 5 and 6):

```bash
python -m venv .venv
# activate the environment (see section 5), then:
pip install -r requirements.txt
# copy vgsales.csv into data/raw/
python -m src.run_all
```

Tables are written to `data/processed/` and figures to `figures/`.

## 4. Data

| | |
|---|---|
| File | `data/raw/vgsales.csv` |
| Source | Kaggle, *Video Game Sales* dataset: <https://www.kaggle.com/datasets/gregorut/videogamesales> |
| Size | 16,598 rows × 11 columns |
| Columns | `Rank, Name, Platform, Year, Genre, Publisher, NA_Sales, EU_Sales, JP_Sales, Other_Sales, Global_Sales` |
| Unit of sales | Millions of copies |
| Known issues | 271 missing `Year`, 58 missing `Publisher`, 203 publishers named `Unknown`, release years up to 2020 (only 4 rows after 2016), 2 duplicate rows, `Global_Sales` differs from the sum of the four regions by at most 0.02 |

Do not edit the raw file. Every cleaning decision is made in code (`src/data_preparation.py`) and reported in the printed output of step 1. The raw file is not included in the repository; download it from the source above and place it in `data/raw/`.

## 5. Installation, step by step

**1. Get the code** and open the project root `Data-Visualisation/` in VS Code (*File → Open Folder*).

**2. Create a virtual environment** (terminal, project root):

```bash
python -m venv .venv
```

**3. Activate it:**

```bash
# Windows PowerShell
.venv\Scripts\Activate.ps1
# Windows cmd
.venv\Scripts\activate.bat
# macOS / Linux
source .venv/bin/activate
```

If PowerShell refuses to run the script, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once and activate again.

**4. Install the libraries:**

```bash
pip install -r requirements.txt
```

**5. Install the VS Code extensions** *Python* and *Jupyter* (both by Microsoft).

**6. Select the kernel** for the notebooks: open a notebook, click *Select Kernel* (top right) → *Python Environments* → choose `.venv`.

**7. Add the data:** copy `vgsales.csv` into `data/raw/`.

## 6. How to run

Always work from the **project root** (the folder that contains `src/` and `README.md`). Choose one of the two ways below.

### Option A: notebooks

Open each notebook and choose *Run All*, in this order:

| Order | Notebook | Needs first |
|---|---|---|
| 1 | `notebooks/01_data_preparing.ipynb` | nothing |
| 2 | `notebooks/02_rq1_rq2_pca_kmeans.ipynb` | notebook 01 |
| 3 | `notebooks/03_rq3_genre_platform.ipynb` | notebooks 01 and 02 |
| 4 | `notebooks/04_rq4_robustness.ipynb` | notebook 01 |

### Option B: terminal

Run the whole pipeline with one command:

```bash
python -m src.run_all
```

Or run the steps one by one, in order:

```bash
python -m src.data_preparation
python -m src.pca_kmeans
python -m src.genre_platform
python -m src.robustness
```

`run_all` switches Matplotlib to a backend without windows, so figures are only saved to `figures/`. When you run a single module in a terminal, `plt.show()` may open a window and pause the program. To avoid this, set the backend first:

```bash
# macOS / Linux
MPLBACKEND=Agg python -m src.pca_kmeans
# Windows PowerShell
$env:MPLBACKEND="Agg"; python -m src.pca_kmeans
```

Running a step again overwrites its earlier outputs; nothing needs to be deleted by hand.

## 7. Pipeline in detail

### Step 1. Data preparation (`src/data_preparation.py`)

- **Input:** `data/raw/vgsales.csv`
- **Output:** `data/processed/games_clean.csv`, `publishers_all.csv`, `publishers_min10.csv`
- **What it does:**
  1. Audits the raw data (missing values, `Unknown` publishers, gap between `Global_Sales` and the sum of the four regions, range of years).
  2. Standardises publisher names with a fixed, hand-written mapping (`PUBLISHER_MAP`, 17 names merged); no automatic fuzzy matching.
  3. Removes rows with a missing or `Unknown` publisher, rows whose total sales over the four regions is not above 0, rows with `Year > 2016`, and duplicates of `Name + Platform + Year` (the first row, with the smaller `Rank`, is kept).
  4. Labels each game with a period (`Era`): before 2000, 2000–2008, 2009 onwards, or unknown year.
  5. Aggregates to one row per publisher and computes the four regional shares (`NA_Share`, `EU_Share`, `JP_Share`, `Other_Share`), which add up to 1 (checked with an `assert`).
  6. Builds the baseline table `publishers_min10.csv`: publishers with at least 10 distinct titles.

### Step 2. RQ1 and RQ2 (`src/pca_kmeans.py`)

- **Input:** `data/processed/publishers_min10.csv`
- **Output:** `data/processed/rq1_rq2/` (`publishers_min10_clustered.csv`, `pca_loadings.csv`, `rq1_cluster_summary.csv`); figures `figures/rq1_k_selection.png`, `rq1_boundary_jp_share_hist.png`, `rq2_pca_clusters_biplot.png`
- **What it does:** evaluates K = 2 to 8 with inertia and silhouette, fits K-means with `SELECTED_K`, cross-checks with Ward clustering, flags publishers near the border between clusters, runs a 4-component PCA on the four shares, and draws the PCA map (biplot).

### Step 3. RQ3 (`src/genre_platform.py`)

- **Input:** `data/processed/rq1_rq2/publishers_min10_clustered.csv`, `data/processed/games_clean.csv`
- **Output:** `data/processed/rq3/` (`rq3_genre_vs_platform_kruskal.csv`, `rq3_top_genre_by_cluster.csv`, `rq3_top_platform_by_cluster.csv`, `rq3_publisher_level_permanova.csv`, `rq3_publisher_level_variation_partitioning.csv`); figures `figures/rq3_genre_platform_by_cluster.png`, `rq3_eta_squared_comparison.png`
- **What it does:** describes the genre and platform mix of each cluster; compares genre and platform at game level (Kruskal–Wallis effect size η², with a sales-weighted adjusted R² as robustness check); and at publisher level tests whether the clusters differ in genre and platform-family mix (PERMANOVA) and splits the explained variation into parts unique to genre, unique to platform, and shared (variance partitioning, 999 permutations).

### Step 4. RQ4 (`src/robustness.py`)

- **Input:** `data/processed/games_clean.csv`
- **Output:** `data/processed/rq4/` (`rq4_transform_ari.csv`, `rq4_threshold_sensitivity.csv`, `rq4_era_comparison.csv`, `rq4_era_stability.csv`); figures `figures/rq4_hierarchical_dendrogram.png`, `rq4_era_regional_shares.png`
- **What it does:** compares K-means with Ward clustering (Adjusted Rand Index, ARI); compares raw shares, standardised shares and CLR-transformed shares, including the sensitivity of CLR to its constant `eps`; repeats the clustering with at least 5, 10 and 20 titles; and compares three time periods, including whether each publisher keeps its baseline group over time.

## 8. Parameters and random seeds

**Adjustable in `src/config.py`:**

| Parameter | Meaning | Value used for the reported results |
|---|---|---|
| `SELECTED_K` | Number of K-means clusters used in steps 2–4 | `2` |
| `RANDOM_STATE` | General random seed | `42` |
| `MIN_TITLES_BASELINE` | Minimum number of distinct titles for the baseline | `10` |

**Fixed in the code (not in `config.py`):**

| Constant | Value | Used in |
|---|---|---|
| `KMeans(random_state, n_init)` | `42`, `20` | steps 2 and 4 |
| Range of K evaluated | 2 to 8 | step 2 |
| Individual silhouette below which a publisher is flagged as "border" | `0.25` | step 2 |
| JP-share band flagged as "border" (descriptive only) | 20% to 50% | step 2 |
| Permutations and seed (PERMANOVA, variance partitioning) | `999`, `42` | step 3 |
| CLR constant `eps`: default and values tested | `1e-4`; `1e-5, 1e-4, 1e-3, 1e-2, 5e-2` | step 4 |
| Minimum-title thresholds tested | 5, 10, 20 | step 4 |
| Periods | before 2000, 2000–2008, 2009 onwards; at least 5 titles per period | step 4 |
| Latest valid release year | 2016 | step 1 |

To try another K, change `SELECTED_K` and run again from step 2. Step 1 does not depend on K; steps 2, 3 and 4 do (step 3 for its cluster tables, step 4 for its checks).

## 9. Reproducing the reported results

The results depend on four things: the data, the parameters, the random seeds, and the library versions. Seeds are fixed in the code, so what remains is to match the first, second and fourth.

**Environment used for the reported results**

| Item | Value |
|---|---|
| Python | 3.14.0 |
| Operating system | Windows |
| numpy, pandas, matplotlib, scipy, scikit-learn | TODO: fill in your versions with the command below, then pin them in `requirements.txt` |

```bash
python --version
pip list --format=freeze | grep -iE "^(numpy|pandas|matplotlib|scipy|scikit-learn)=="
```

On Windows PowerShell use `findstr /R /I "^numpy== ^pandas== ^matplotlib== ^scipy== ^scikit-learn=="` instead of `grep`. `requirements.txt` currently sets only lower bounds (`>=`), which runs correctly but does not guarantee identical decimals; replace the bounds with exact versions (for example `pandas==2.2.3`) for exact reproduction. The code needs at least `scikit-learn >= 1.2` and `pandas >= 2.0`.

**Check the data file**

```bash
# macOS / Linux
shasum -a 256 data/raw/vgsales.csv
# Windows
certutil -hashfile data\raw\vgsales.csv SHA256
```

SHA-256 of the file used: TODO (paste the value). The raw file must have 16,598 rows and 11 columns.

**Reference results** (`SELECTED_K = 2`). After running, compare your printed output with these values. If a step differs, fix it before looking at later steps, because later steps inherit differences.

| Step | Quantity | Reference value |
|---|---|---|
| 1 | Rows × columns of raw data | 16,598 × 11 |
| 1 | Publisher names before → after mapping | 578 → 561 |
| 1 | Rows removed / kept | 268 / **16,330** |
| 1 | Games per period: 2000–2008 / 2009 onwards / before 2000 / unknown year | 7,735 / 6,478 / 1,972 / 145 |
| 1 | Publishers: all / at least 5 / 10 / 20 titles | 560 / 212 / **134** / 71 |
| 2 | Silhouette for K = 2, 3, 4, 5, 6, 7, 8 | 0.6557, 0.4417, 0.4888, 0.5159, 0.5152, 0.4781, 0.4604 |
| 2 | Cluster sizes (not Japan-focused / Japan-heavy) | 93 / 41 |
| 2 | PCA explained variance PC1 / PC2 / PC3 | 85.71% / 14.00% / 0.29% |
| 2 | Border publishers | 14 of 134 |
| 2 | η² of PC1 / PC2 by cluster | 0.855 / 0.010 |
| 3 | Game rows of baseline publishers | 15,052 |
| 3 | Mean η² Platform / Genre (game level) | 0.2678 / 0.0712 |
| 3 | Adjusted R² genre / platform family / both (publisher level, by sales) | 0.422 / 0.388 / 0.515 |
| 3 | PERMANOVA R² genre / platform family (by sales) | 0.0930 / 0.0774 |
| 4 | ARI K-means vs. Ward | 0.7716 |
| 4 | ARI raw shares vs. StandardScaler / vs. CLR (`eps` = 1e-4) | 0.9395 / 0.408 |
| 4 | ARI baseline vs. threshold 5 / vs. threshold 20 | 1.0000 / 0.9400 |
| 4 | Publishers keeping their baseline group: before 2000 / 2000–2008 / 2009 onwards | 95.8% / 93.4% / 96.6% |

**Compare the output tables** `data/processed/rq1_rq2/publishers_min10_clustered.csv` (column `Cluster`) and the tables in `rq3/` and `rq4/` with your own reference copies. Counts and cluster memberships must match exactly; differences from the sixth decimal place onward are normal across library versions.

Cluster numbers (0, 1) from K-means are arbitrary labels. Compare clusters by their regional profile or by the list of publishers in them, not by the label number.

## 10. Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `FileNotFoundError: ... vgsales.csv` | The file is not in `data/raw/`, or it has a different name. |
| `FileNotFoundError: ... publishers_min10.csv` (or `games_clean.csv`, `..._clustered.csv`) | An earlier step has not been run. Run the steps in order 1 → 2 → 3 → 4. |
| `ModuleNotFoundError: No module named 'src'` | You are not in the project root. `cd` to it and run `python -m src.<module>`. For notebooks, select the `.venv` kernel and open the project root folder in VS Code. |
| `TypeError: ... unexpected keyword argument 'metric'` | scikit-learn is too old. Run `pip install -U "scikit-learn>=1.2"`. |
| A terminal run hangs after printing a step | `plt.show()` is waiting for a figure window to be closed. Close it, or set `MPLBACKEND=Agg` (section 6). |
| Vietnamese characters in the printed output are garbled in a Windows terminal | Set `PYTHONUTF8=1` (PowerShell: `$env:PYTHONUTF8="1"`) and run again. Some printed labels in the code are in Vietnamese. |
| Numbers differ slightly from the reference results | Check in this order: data checksum, `SELECTED_K`, library versions (sections 8 and 9). |
| The `.venv` kernel is missing in the notebook | Run `pip install ipykernel` inside `.venv`, then run *Developer: Reload Window* in VS Code. |

## 11. Limitations

- The unit of analysis is the publisher, and the shares describe sales of the games each publisher released in this dataset, not the publisher's whole business.
- Only publishers with at least 10 distinct titles (134 of 560) are in the baseline; smaller publishers are examined only in the threshold check of step 4.
- The publisher-name mapping is a modelling choice. Merging the regional branches of Sony, for example, changes the regional shares of that publisher.
- The 145 games with an unknown release year are kept for all analyses except the time-period comparison.
- The robustness checks in step 4 test the stability of the chosen partition (`SELECTED_K`), not whether that number of groups is correct; that choice is made in step 2.
- Genre and platform are associated with regional differences in this data; the analysis does not show that either causes them.
