# Predicting Sustained Declines in Medicaid Provider Service Activity — analysis code

Code that reproduces the results, tables and figures of the Work Project *Predicting Sustained Declines in Medicaid Provider Service Activity: Rare-Event Forecasting and Operational Evaluation* (Korbinian Dietl, Nova School of Business and Economics, MSc Business Analytics).

The code is an analytical working file: the notebooks compute and store results (tables, figures, scores) and contain no interpretation. Interpretation is in the thesis. The data measure *recorded Medicaid-paid service activity*, not access to care or need.

## 1. Layout

```
README.md
requirements.txt
run_all.py            run notebooks by id from the command line (sets the sample size)
run_large.py          overnight orchestrator for the 50% confirmation sample (builds tables, fits and scores models)
notebooks/            notebooks 01-38 in workflow order, one purpose each (section 4)
src/                  modules imported by the notebooks (paths, features, models, evaluation, figures)
data/raw/             INPUT: put the source files here (section 3)
data/interim/         built by notebooks 01 and 04 (parquet versions of the raw files)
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
| `medicaid-provider-spending.csv` | Medicaid provider spending, HCPCS file: patients, claim lines and Medicaid-paid amount by billing NPI, servicing NPI, HCPCS code and month, January 2018 to December 2024 (cells below 12 claim lines or 12 patients omitted) | 01, 17 |
| `medicaid-provider-spending-ndc.csv` | Medicaid provider spending, NDC (pharmacy) file | 01, 17 |
| `medicaid-provider-enrollment-segments.csv` | Medicaid provider enrollment segments (status, provider type, state) | 01, 17 |
| `medicare-revoked-providers-and-suppliers.csv` | Medicare revoked providers and suppliers (revocation dates) | 01, 17 |
| `NPI-*.zip` (or the unpacked NPPES files in `nppes/`) | NPPES registry snapshot (February 2026): full file and deactivated NPIs | 04 |
| `npi_to_zip5_cleaned_v7_duckdb.csv` | NPI to ZIP code table (cross-check of the NPPES address) | 04 |
| `npi_county_bridge_hud_v1_duckdb.csv` | NPI to county bridge built from the HUD ZIP-to-county crosswalk | 03, 07 |
| `county_static_v2.csv` | Static county table (Area Deprivation Index, CDC Social Vulnerability Index) | 07 |
| `pi-dataset-october-2026-release.csv` | CMS Medicaid and CHIP enrollment indicators (state-month) | 06 |
| `ManagedCare-montly-102025.csv` | CMS managed-care enrollment (state-month) | 06 |
| `dq_county_month_v1.parquet` | T-MSIS data-quality flags (county-month) | 06 |
| `HRSA-*.zip` | HRSA shortage-area files (`BCD_HPSA_FCT_DET_PC/DH/MH.csv`, `MUA_DET.csv`) | 08 |
| `FQHC-*.zip` | HRSA health-center sites (`Health_Center_Service_Delivery_and_LookAlike_Sites.csv`) | 08 |
| `CRE-*.zip` | Census Community Resilience Estimates (tract file) | 08 |

Notes: `npi_to_zip5_cleaned_v7_duckdb.csv`, `npi_county_bridge_hud_v1_duckdb.csv`, `county_static_v2.csv` and `dq_county_month_v1.parquet` are derived tables prepared outside this repository; they must be supplied as they are. Notebooks 04 and 08 unpack the NPPES, HRSA, FQHC and CRE archives themselves (into `data/raw/`); the four CSV files of notebook 01 must already be unzipped.

## 4. Running the analysis

Notebooks are numbered 01-38 in the order of the analysis (data preparation, features and models, evaluation and analyses of the stored scores). Run them from Jupyter (top to bottom; the first code cell holds the parameters, e.g. `SAMPLE_PCT`) or from the command line:

```
python run_all.py --pct 5 --steps 01 03 04 05 06 07 08 09
```

`--pct` overwrites `SAMPLE_PCT`; `--steps` takes notebook ids and runs them in the given order. Results are written by the notebooks themselves. Notebooks 11, 12, 34, 36 and 37 run all their internal steps by default; single steps can be rerun with the environment variable named in their first cell (named after the output prefix: `NB18_STEPS` for 11, `NB20_STEPS` for 12, `NB48_STEPS` for 34, `NB49_STEPS` for 36, `NB51_STEPS` for 37), e.g. `NB18_STEPS=3 python run_all.py --pct 5 --steps 11`.

| Stage | Notebook | Output prefix | Content | Sample | Needs |
|---|---|---|---|---|---|
| Data preparation | `01_build_panel` | `01_` | Parquet versions of the raw files, clinician-month activity, gap-free panel, target, eligibility, gate, chronological split, model tables | 5 and 20 | raw data |
| | `02_descriptives_spending` | `06_` | Descriptive analysis of the spending data | 20 | 01 at 20 |
| Features and models | `03` `04` `05` `06` `07` `08` `09` | `11_` `05_` `08_` `07_` `12_` `16_` `09_` | Feature families: history / billing group / HCPCS code / price (03), provider registry (04), peer trends (05), state-month context (06), county (07), health-resource context (08), billing-group composition (09) | 5 | 01 (05 needs 04, 08 needs 07) |
| | `10_baseline_logistic` | `02_` | Naive rules and L2 logistic regression; stores the logistic scores (`02_pred_B_hist_group_code_p5`), read by 11 as its logistic reference row | 5 | 01, 03 |
| | `11_models_levels_1_2` | `18_` | Naive rule, logistic regression, XGBoost, tuning (levels 1–2); stores scores | 5 | 01, 03, 10 |
| | `12_models_levels_3_6` | `20_` | Weighting, undersampling, SMOTENC, focal and hybrid loss, voting, stacking, thresholds | 5 | 11 |
| | `13_seed_robustness`, `14_external_ablation` | `22_`, `33_` | Seed noise; external data by family | 5 | 11, 04–08 |
| | `15_final_run` | `23_` | Tuned XGBoost with external features, voting, thresholds; stores scores | 5 | 11, 04–08 |
| | `16_covid_adjust`, `17_panel_covid`, `18_covid_compare`, `19_covid_windows` | `24_`, `01_` (tag `_p5c`), `25_`, `27_` | Market-level adjustment, rebuilt tables (`_p5c`), comparison, training-window variants | 5 | 01, 11 (17 needs 16, 18 needs 17) |
| Evaluation and analyses of the stored scores | `20_event_study_revocations`, `21_target_timing`, `22_context_checks` | `26_`, `28_`, `52_` | Event study and revocations; timing, overlap and evaluation units; descriptive context checks | 5 | 01, 04, 11, 17 |
| | `23_sample_composition`, `24_evaluation`, `25_first_origin_evaluation` | `32_`, `30_`, `29_` | Sample composition; headline and paired evaluation, volume capture; first-origin evaluation | 5 | 04, 07, 11, 15 |
| | `26_reporting_audit` to `31_billing_only_check` | `34_`, `35_`, `36_`, `37_`, `40_`, `53_` | Reporting audit, outcome categories, scenarios, descriptives, code level, billing-only cells | 5 | 01, 11 (28, 29, 30 need 27) |
| | `32_operational_evaluation`, `33_drop_thresholds`, `34_continued_activity_model` | `44_`, `46_`, `48_` | Operational evaluation at a monthly budget; outcome categories and event studies by drop threshold; exploratory continued-activity model | 5 | 32 needs 27 and 11; 34 needs 11 |
| | `run_large.py`, then `35_large_evaluation`, `36_outcome_decomposition`, `37_prediction_checks` | `45_`, `49_`, `51_` | 50% sample: build, fit with frozen settings, evaluation; decomposition of stored scores and checks at 5% and 50% | 5 and 50 | 11, 15, 27, 33, 34 and the `run_large.py` run |
| | `38_thesis_figures` | `50_` | All thesis figures (one file per panel) | 5 and 50 | all of the above |

Result files keep the prefix in the column "Output prefix" (for example `reports/summaries/18_*.md` and `data/processed/18_scores/` are written by notebook 11). The feature map (`Feature_Map` file) is attached to the thesis and is not rebuilt by this code.

Command for the 50% sample (about one night; keep the machine awake, e.g. `caffeinate -i` on macOS): `python run_large.py --build-ladder 50 --model-ladder 50`.

## 5. Where results appear

| Location | Content |
|---|---|
| `reports/summaries/NN_*.md` | Result tables; NN = output prefix of the notebook (section 4); `_p5` = 5% sample |
| `reports/tables/NN_*.csv` | The same and further tables as CSV (NN = output prefix) |
| `reports/figures/NN_*.png` | Exploratory figures (NN = output prefix) |
| `reports/figures_thesis/` | Thesis figures, PNG and PDF, one file per panel; `manifest.csv` lists them |
| `reports/imbalance_ablation/B_hist_group_code_p5/` | Models of notebooks 11 and 12 (`results.csv`, `threshold_metrics.csv`, tuning and treatment tables) |
| `reports/feature_sets/` | Notebooks 13 and 14 (seed check, external ablation) |
| `reports/final_run/` | Notebook 15 |
| `reports/label48/` | Notebook 34 |
| `reports/large_run/p50/` | `run_large.py` (fits, scores summary); logs in `runs/large_<timestamp>/` |
| `data/processed/*_scores/` | Stored test, validation and training scores of every fitted model (used by the evaluation notebooks, nothing is refitted there) |

## 6. Thesis items and the notebooks that produce them

| Thesis item | Notebook(s) |
|---|---|
| Figure: monthly activity | 38 (data from 01) |
| Figure: declines by baseline volume and cell size | 26 → 38 |
| Figure: code breadth | 30 → 38 |
| Figure: event study | 20 → 38 |
| Figure: timeline | 21 → 38 |
| Figures: reporting categories, suppression scenarios | 27, 28 → 38 |
| Figure: COVID-19 adjustment | 16 → 38 |
| Figures: outcome profiles | 33 → 38 |
| Figures: headline ranking (50%) | 35 → 38 |
| Figures: composition, lift and recall, cross-evaluation | 36 → 38 |
| Figure: operational screening | 32 → 38 |
| Table: outcome categories | 33 |
| Table: imbalance treatments | 11, 12 |
| Table: model comparison | 11 (5%), 35 (50%) |
| Table: supporting metrics | 11, 12 (5%), 35 (50%) |
| Table: COVID-19 sensitivity | 18, 19 |
| Table: external data by family | 14 |
| Table: outcome-category decomposition | 36, 37 |
| Table: suppression scenarios | 28 |
| Table: identifier audit | 26 |
| Table: operational screening | 32 (5%), 37 (50%) |
| Feature map (separate file) | attached to the thesis; not rebuilt by this code |

<!-- USER: after the final run, pin the package versions of the environment that produced the results (pip freeze) and note them here or in requirements.txt. -->
