# Predicting Sustained Declines in Medicaid Provider Service Activity — analysis code

Code that reproduces the results, tables and figures of the Work Project *Predicting Sustained Declines in Medicaid Provider Service Activity: Rare-Event Forecasting and Operational Evaluation* (Korbinian Dietl, Nova School of Business and Economics, MSc Business Analytics).

The code is an analytical working file: the notebooks compute and store results (tables, figures, scores) and contain no interpretation. Interpretation is in the thesis. The data measure *recorded Medicaid-paid service activity*, not access to care or need.

## 1. Layout

```
README.md
requirements.txt
run_all.py            run notebooks by id from the command line (sets the sample size)
run_large.py          overnight orchestrator for the 50% confirmation sample (builds tables, fits and scores models)
notebooks/            numbered notebooks, one purpose each (section 4)
src/                  modules imported by the notebooks (paths, features, models, evaluation, figures)
data/raw/             INPUT: put the source files here (section 3)
data/interim/         built by notebook 01 and 05 (parquet versions of the raw files)
data/processed/       built by the notebooks (panel, model tables, feature tables, stored model scores)
reports/              all results (section 5)
```

## 2. Environment

- Python 3 (developed with 3.13), a Jupyter kernel named `python3`.
- `pip install -r requirements.txt` (versions of the environment used for the thesis: see the note at the end of this file).
- Hardware used: a laptop with 16 GB RAM. The 5% development sample and the 20% descriptive sample run on such a machine. The 50% confirmation sample is built and fitted by `run_large.py`, which watches memory and time and runs overnight (default limit 9.5 hours).
- Disk: plan for about 100 GB free (observed: raw files incl. archives 53 GB, `data/interim` 9 GB, `data/processed` 25 GB, results below 1 GB).
- The scripts are run from the project root. Notebooks are run with `notebooks/` as the working directory (the notebooks add `..` to the path).
- Samples are nested subsets of providers (`hash(provider_id) % 100 < SAMPLE_PCT`), so the 5% sample lies inside the 20% and the 50% sample. Global seed: `SEED = 42` in `src/paths.py`.

## 3. Data: what is needed and where it goes

Put every file in `data/raw/` (folder names of archives as listed). No data is included in this repository. Each notebook reads only the files named below; `src/paths.py` defines the folders (`MEDICAID_DATA_DIR` can point `data/raw` elsewhere).

| File in `data/raw/` | Content | Read by |
|---|---|---|
| `medicaid-provider-spending.csv` | Medicaid provider spending, HCPCS file: patients, claim lines and Medicaid-paid amount by billing NPI, servicing NPI, HCPCS code and month, January 2018 to December 2024 (cells below 12 claim lines or 12 patients omitted) | 01, 24b |
| `medicaid-provider-spending-ndc.csv` | Medicaid provider spending, NDC (pharmacy) file | 01, 24b |
| `medicaid-provider-enrollment-segments.csv` | Medicaid provider enrollment segments (status, provider type, state) | 01, 24b |
| `medicare-revoked-providers-and-suppliers.csv` | Medicare revoked providers and suppliers (revocation dates) | 01, 24b |
| `NPI-*.zip` (or the unpacked NPPES files in `nppes/`) | NPPES registry snapshot (February 2026): full file and deactivated NPIs | 05 |
| `npi_to_zip5_cleaned_v7_duckdb.csv` | NPI to ZIP code table (cross-check of the NPPES address) | 05 |
| `npi_county_bridge_hud_v1_duckdb.csv` | NPI to county bridge built from the HUD ZIP-to-county crosswalk | 11, 12 |
| `county_static_v2.csv` | Static county table (Area Deprivation Index, CDC Social Vulnerability Index) | 12 |
| `pi-dataset-october-2026-release.csv` | CMS Medicaid and CHIP enrollment indicators (state-month) | 07 |
| `ManagedCare-montly-102025.csv` | CMS managed-care enrollment (state-month) | 07 |
| `dq_county_month_v1.parquet` | T-MSIS data-quality flags (county-month) | 07 |
| `DAC_NationalDownloadableFile.csv` | CMS Doctors and Clinicians national file (graduation year) | 14 |
| `HRSA-*.zip` | HRSA shortage-area files (`BCD_HPSA_FCT_DET_PC/DH/MH.csv`, `MUA_DET.csv`) | 16 |
| `FQHC-*.zip` | HRSA health-center sites (`Health_Center_Service_Delivery_and_LookAlike_Sites.csv`) | 16 |
| `CRE-*.zip` | Census Community Resilience Estimates (tract file) | 16 |

Notes: `npi_to_zip5_cleaned_v7_duckdb.csv`, `npi_county_bridge_hud_v1_duckdb.csv`, `county_static_v2.csv` and `dq_county_month_v1.parquet` are derived tables prepared outside this repository; they must be supplied as they are. Notebooks 05 and 16 unpack the NPPES, HRSA, FQHC and CRE archives themselves (into `data/raw/`); the four CSV files of notebook 01 must already be unzipped.

## 4. Running the analysis

Notebooks are numbered in the order of the analysis. Run them from Jupyter (top to bottom; the first code cell holds the parameters, e.g. `SAMPLE_PCT`) or from the command line:

```
python run_all.py --pct 5 --steps 01 05 07 08 09 11 12 14 16
```

`--pct` overwrites `SAMPLE_PCT`; `--steps` takes notebook ids and runs them in the given order. Results are written by the notebooks themselves.

| Stage | Notebook | Content | Sample | Needs |
|---|---|---|---|---|
| Build | `01_build_panel` | Parquet versions of the raw files, clinician-month activity, gap-free panel, target, eligibility, gate, chronological split, model tables | 5 and 20 | raw data |
| | `05` `07` `08` `09` `11` `12` `14` `16` | Feature families: provider registry (05), state-month context (07), peer trends (08), billing-group composition (09), history / billing group / HCPCS code / price (11), county (12), clinician age (14), health-resource context (16) | 5 | 01 (08 needs 05, 16 needs 12) |
| | `06_eda` | Descriptive analysis of the spending data | 20 | 01 at 20 |
| | `17_feature_map` | Every candidate feature under one evaluation protocol (feature map) | 5 | 01, 05–16 |
| Models, 5% | `02_baseline` | Naive rules and L2 logistic regression; stores the logistic scores (`02_pred_B_hist_group_code_p5`), read by 18 as its logistic reference row | 5 | 01, 11 |
| | `18_imbalance_ablation` | Naive rule, logistic regression, XGBoost, tuning (levels 1–2); stores scores | 5 | 01, 11, 02 |
| | `20_levels_3_6` | Weighting, undersampling, SMOTENC, focal and hybrid loss, voting, stacking, thresholds | 5 | 18 |
| | `22_seed_robustness`, `33_external_ablation` | Seed noise; external data by family | 5 | 18, 05–16 |
| | `23_final_run` | Tuned XGBoost with external features, voting, thresholds; stores scores | 5 | 18, 05–16 |
| COVID-19 | `24_covid_adjust`, `24b_panel_covid`, `25_covid_compare`, `27_covid_window_test` | Market-level adjustment, rebuilt tables (`_p5c`), comparison, training-window variants | 5 | 01, 18 (24b needs 24) |
| Target and evaluation | `26`, `28`, `29`, `30`, `32` | Event study and revocations, timing and overlap, first-origin evaluation, headline and paired evaluation, sample composition | 5 | 18, 23, 24b, 05 |
| Suppression | `34`, `35`, `36`, `37`, `40`, `53` | Reporting audit, outcome categories, scenarios, descriptives, code level, billing-only cells | 5 | 01, 18 (36, 37, 40 need 35) |
| Categories and exploratory model | `44_strengths_operational`, `46_target_nonzero`, `48_label_programme`, `52_context_checks` | Operational evaluation at a monthly budget; class counts and event studies by drop threshold; exploratory continued-activity model; descriptive checks | 5 | 44 needs 35; 48 needs 18 |
| Confirmation (50%) | `run_large.py`, then `45_large_evaluation`, `49_outcome_decomposition`, `51_prediction_checks` | 50% sample: build, fit with frozen settings, evaluation; decomposition of stored scores and checks at 5% and 50% | 5 and 50 | 18, 23, 46, 48 and the `run_large.py` run |
| Figures | `50_thesis_figures` | All thesis figures (one file per panel) | 5 and 50 | all of the above |

Command for the 50% sample (about one night; keep the machine awake, e.g. `caffeinate -i` on macOS): `python run_large.py --build-ladder 50 --model-ladder 50`.

## 5. Where results appear

| Location | Content |
|---|---|
| `reports/summaries/NN_*.md` | Result tables of notebook NN (plain tables; `_p5` = 5% sample) |
| `reports/tables/NN_*.csv` | The same and further tables as CSV |
| `reports/figures/NN_*.png` | Exploratory figures of notebook NN |
| `reports/figures_thesis/` | Thesis figures, PNG and PDF, one file per panel; `manifest.csv` lists them |
| `reports/imbalance_ablation/B_hist_group_code_p5/` | Models of notebooks 18 and 20 (`results.csv`, `threshold_metrics.csv`, tuning and treatment tables) |
| `reports/feature_sets/` | Notebooks 22 and 33 (seed check, external ablation) |
| `reports/final_run/` | Notebook 23 |
| `reports/feature_map/` | Notebook 17 (`feature_map.xlsx`, `feature_map.csv`) |
| `reports/label48/` | Notebook 48 |
| `reports/large_run/p50/` | `run_large.py` (fits, scores summary); logs in `runs/large_<timestamp>/` |
| `data/processed/*_scores/` | Stored test, validation and training scores of every fitted model (used by the evaluation notebooks, nothing is refitted there) |

## 6. Thesis items and the notebooks that produce them

| Thesis item | Notebook(s) |
|---|---|
| Figure: monthly activity | 50 (data from 01) |
| Figure: declines by baseline volume and cell size | 34 → 50 |
| Figure: code breadth | 40 → 50 |
| Figure: event study | 26 → 50 |
| Figure: timeline | 28 → 50 |
| Figures: reporting categories, suppression scenarios | 35, 36 → 50 |
| Figure: COVID-19 adjustment | 24 → 50 |
| Figures: outcome profiles | 46 → 50 |
| Figures: headline ranking (50%) | 45 → 50 |
| Figures: composition, lift and recall, cross-evaluation | 49 → 50 |
| Figure: operational screening | 44 → 50 |
| Table: outcome categories | 46 |
| Table: imbalance treatments | 18, 20 |
| Table: model comparison | 18 (5%), 45 (50%) |
| Table: supporting metrics | 18, 20 (5%), 45 (50%) |
| Table: COVID-19 sensitivity | 25, 27 |
| Table: external data by family | 33 |
| Table: outcome-category decomposition | 49, 51 |
| Table: suppression scenarios | 36 |
| Table: identifier audit | 34 |
| Table: operational screening | 44 (5%), 51 (50%) |
| Feature map (separate file) | 17 |

<!-- USER: after the final run, pin the package versions of the environment that produced the results (pip freeze) and note them here or in requirements.txt. -->
