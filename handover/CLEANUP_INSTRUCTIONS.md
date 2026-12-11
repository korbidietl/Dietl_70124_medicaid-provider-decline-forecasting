# Cleanup instructions for the handover copy

Purpose: turn a **copy** of the thesis project into a clean analytical working file that is handed over together with the thesis. It contains only what is needed to reproduce the thesis findings, no pre-run notebooks, no data, no results, and notebooks and result files that contain no interpretation.

## 0. Rules for whoever applies this file

1. Work only in the copy. Run `pwd` first and confirm it is the copy, not the original project. Never touch the original.
2. Static edits only. Do **not** run notebooks, `run_all.py`, `run_large.py` or any analysis code, and do not read data files. Allowed shell commands: `ls`, `find`, `rm`, `mv`, `cp`, `mkdir`, `grep`, `wc`, `jq`, `sed`/`perl` for text edits, `python3 -I handover/check_clean.py`.
3. No edit may change what a notebook or module computes. Only delete prose, outputs, comments that narrate the project history, and files that are not needed. If an edit is not clearly safe, leave it and list it in the final report.
4. Read notebooks only as code: `jq -r '.cells[]|select(.cell_type=="code")|.source|if type=="array" then join("") else . end' <nb>`. Edit notebooks with the notebook-editing tool (or with a small script that rewrites the JSON), never by hand-editing raw JSON text.
5. Order: sections 3-6 (cleanup, original ids) → 7a (verify) → 7b (renumber 01-40) → 7c (verify again) → 8 (report).

## 1. Recommended way to make the copy (avoids copying 86 GB of data)

From the folder that contains the original:

```
rsync -a --exclude 'data/' --exclude 'runs/' --exclude '.git/' --exclude '.claude/' --exclude 'context/' \
      --exclude 'thesis_tex/' --exclude 'graphify-out/' --exclude '__pycache__/' --exclude '.idea/' \
      --exclude '._*' --exclude '.DS_Store' "<original>/" "<copy>/"
```

If the copy was made another way, the commands in section 3 remove the same things (they are safe to repeat).

## 2. Target state

```
README.md  LICENSE  requirements.txt  .gitignore
run_all.py  run_large.py
notebooks/   40 notebooks, numbered 01-40 in workflow order (section 4), outputs cleared
src/         39 modules (list in section 5)
data/raw/.gitkeep  data/interim/.gitkeep  data/processed/.gitkeep
reports/summaries/.gitkeep  reports/tables/.gitkeep  reports/figures/.gitkeep  reports/figures_thesis/.gitkeep
handover/    (removed in the last step)
```

Nothing else. Defaults for the three open decisions (change only if the user says so): `data/schemas/` and `data/samples/` are deleted (the README documents the inputs), `.git` is deleted (history contains the development process), `LICENSE` stays.

## 3. Delete everything that is not needed (run in the copy root)

```
rm -rf .claude .idea .git graphify-out context docs runs thesis_tex
rm -f CLAUDE.md workbook.ipynb
rm -rf data/samples data/schemas data/raw data/interim data/processed
rm -rf reports
find . -name '._*' -delete
find . -name '.DS_Store' -delete
find . -name '__pycache__' -type d -prune -exec rm -rf {} +
find . -name '.ipynb_checkpoints' -type d -prune -exec rm -rf {} +
```

Then create the skeleton (README documents that the notebooks fill it):

```
mkdir -p data/raw data/interim data/processed reports/summaries reports/tables reports/figures reports/figures_thesis
touch data/raw/.gitkeep data/interim/.gitkeep data/processed/.gitkeep reports/summaries/.gitkeep reports/tables/.gitkeep reports/figures/.gitkeep reports/figures_thesis/.gitkeep
```

Also delete any helper scripts in the copy root other than `run_all.py` and `run_large.py` (for example `run_NN.sh`, `log_*.sh`, `copy_thesis_content.sh`; they live in the worktree, not in the main checkout, so normally none exist).

## 4. Notebooks: keep 40, delete 15

The original folder holds 55 notebooks (00-53 plus 24b). 15 are deleted, 40 are kept. **Sections 3-7 refer to the original ids** (the numbers in the current file names). The kept notebooks are renumbered 01-40 only in step 7b, after the cleanup has been verified.

Delete (not needed for any thesis result, or superseded by a kept notebook):

| Notebook | Reason |
|---|---|
| `00_data_sampling` | creates small CSV samples of the raw data; not part of the analysis (`src/sampling.py` goes with it) |
| `03_trees` | early tree baseline; the thesis tree models are produced inside the pipeline of 18 and 20 |
| `04_target_grid`, `10_eda_baseline_floor` | target-definition exploration; the thesis uses the fixed definition built in 01 |
| `13_kff_preview`, `15_unpack_preview` | previews of sources that are not used (KFF, BDC) |
| `19_balanced_accuracy` | superseded by `threshold_metrics.csv` of 20 (same values, checked: naive rule balanced accuracy 0.5355 [0.5294, 0.5424]) |
| `21_feature_set_screening` | superseded by 33 (external ablation) and 22 (seed robustness) |
| `31_pred_event_study`, `38_servicing_missing`, `39_alternative_label` | not used in the thesis (the servicing-NPI statement comes from 53) |
| `41_pause_label`, `42_pause_model`, `43_consistency_check` | first-pause model; not in the thesis (`src/pause_label.py` stays: `src/strengths.py` imports it) |
| `47_label_checks` | threshold exploration; the thesis table uses 46 |

Keep the 40 notebooks below. The table lists them in **workflow order**, which is also the new numbering.

The order follows the pipeline in thesis section 5.1 ("Reproducible preparation pipeline") and the three rows of the pipeline figure (`05_pipeline_flow` in `src/thesis_figs.py`):
1. **Data preparation.** Convert the sources, aggregate to clinician-month, build the gap-free panel, compute features at origin $t$, then apply eligibility, the gate and the chronological split (all in old 01). The descriptives follow.
2. **Features and models.** Feature families are joined only after the common model table exists. The reference families come first, then the external families in the order of thesis 5.2 (registry, peer, state context, county, health resources), then the two families used only in the feature map. After that come the models: the baseline notebook (naive rules and L2 logistic regression; its stored scores are the logistic reference row of the imbalance pipeline), imbalance levels 1-2 and 3-6, robustness checks, the final run, and the COVID-19 variants (thesis 5.3).
3. **Evaluation and analyses of the stored scores** (nothing is refitted). Each block follows the order of thesis sections 4-5:
   - timing and split (4.1.5, 4.2)
   - matched rows (5.2), then metrics (5.4)
   - suppression (5.6)
   - operational evaluation (5.7)
   - outcome categories and decomposition (5.8)
   - exploratory model (5.9)
   - the 50% confirmation
   - figures, last

Every notebook comes after all the notebooks whose outputs it reads. The dependencies were checked in the code: 08→05, 16→12, 02→01+11, 18→01+11+02, 20/22/23/25/27/33/48→18, 25→24b→24, 29→28, 30→18+23, 36/37/40/44→35, 49→18+23+46+48+run_large, 50→all. All ids in this list are the original ids.

During the cleanup (sections 3-7a), the title in the first cell becomes the text in the "New title" column (rule N2), already carrying the new id. The file is renamed in step 7b.

| New id | Old id | New file name (step 7b) | New title (single markdown line) | Thesis item |
|---|---|---|---|---|
| **1 Data preparation** | | | | |
| 01 | 01 | `01_build_panel.ipynb` | `# 01 Build the clinician-month panel, target and model tables` | all |
| 02 | 06 | `02_descriptives_spending.ipynb` | `# 02 Descriptive analysis of the spending data` | Data section, monthly figure |
| **2 Features and models** | | | | |
| 03 | 11 | `03_features_history_group_code.ipynb` | `# 03 Feature families: history, billing group, HCPCS code, price` | 68 reference features |
| 04 | 05 | `04_features_nppes.ipynb` | `# 04 Feature family: provider registry (NPPES)` | features |
| 05 | 08 | `05_features_peer.ipynb` | `# 05 Feature family: peer trends (specialty and state)` | features |
| 06 | 07 | `06_features_state_context.ipynb` | `# 06 Feature family: state-month enrollment context` | features |
| 07 | 12 | `07_features_county.ipynb` | `# 07 Feature family: county context` | features |
| 08 | 16 | `08_features_health_resources.ipynb` | `# 08 Feature family: health-resource context (HRSA, FQHC, CRE)` | features |
| 09 | 09 | `09_features_group_composition.ipynb` | `# 09 Feature family: billing-group composition` | feature map |
| 10 | 14 | `10_features_clinician_age.ipynb` | `# 10 Feature family: clinician age (CMS DAC file)` | feature map (discarded feature) |
| 11 | 17 | `11_feature_map.ipynb` | `# 11 Feature map: every candidate feature under one evaluation protocol` | Feature_Map file |
| 12 | 02 | `12_baseline_logistic.ipynb` | `# 12 Baseline models: naive rules and L2 logistic regression` | logistic row of the model table (`REF logistic L2 (notebook 02)` in `18_scores/`) |
| 13 | 18 | `13_models_levels_1_2.ipynb` | `# 13 Imbalance pipeline, levels 1-2: baselines, XGBoost, tuning` | model table (5%), imbalance table |
| 14 | 20 | `14_models_levels_3_6.ipynb` | `# 14 Imbalance pipeline, levels 3-6` | imbalance table, supporting metrics |
| 15 | 22 | `15_seed_robustness.ipynb` | `# 15 Seed robustness of the feature-set comparison` | seed-noise statement |
| 16 | 33 | `16_external_ablation.ipynb` | `# 16 External-data ablation by family` | external table |
| 17 | 23 | `17_final_run.ipynb` | `# 17 Final run: tuned XGBoost with external features` | scores used by 26 and 38 |
| 18 | 24 | `18_covid_adjust.ipynb` | `# 18 Market-level COVID-19 adjustment of monthly activity` | COVID figure |
| 19 | 24b | `19_panel_covid.ipynb` | `# 19 Panel build on the adjusted activity table (notebook 01 with tag _p5c)` | COVID table |
| 20 | 25 | `20_covid_compare.ipynb` | `# 20 Original versus market-adjusted training data` | COVID table |
| 21 | 27 | `21_covid_windows.ipynb` | `# 21 COVID-19 window variants in training` | COVID table |
| **3 Evaluation and analyses of the stored scores** | | | | |
| 22 | 26 | `22_event_study_revocations.ipynb` | `# 22 Event study around decline onset and revocation descriptives` | event-study figure |
| 23 | 28 | `23_target_timing.ipynb` | `# 23 Target timing, overlapping windows and evaluation units` | timeline figure |
| 24 | 52 | `24_context_checks.ipynb` | `# 24 Descriptive context checks` | split table |
| 25 | 32 | `25_sample_composition.ipynb` | `# 25 Sample composition: NPPES and county availability` | matched-rows statement |
| 26 | 30 | `26_evaluation.ipynb` | `# 26 Headline evaluation, paired comparisons and volume capture` | evaluation |
| 27 | 29 | `27_first_origin_evaluation.ipynb` | `# 27 Evaluation on first-origin onsets` | lift and recall |
| 28 | 34 | `28_reporting_audit.ipynb` | `# 28 Reporting audit of disappearing declines` | audit figure, identifier table |
| 29 | 35 | `29_outcome_categories.ipynb` | `# 29 Suppression-aware outcome categories` | categories figure |
| 30 | 36 | `30_suppression_scenarios.ipynb` | `# 30 Suppression scenarios: sensitivity of the evaluation` | scenario figure and table |
| 31 | 37 | `31_category_descriptives.ipynb` | `# 31 Descriptives and composition of the outcome categories` | pause statistics |
| 32 | 40 | `32_code_level.ipynb` | `# 32 Code-level analysis of suppression` | code-level figure |
| 33 | 53 | `33_billing_only_check.ipynb` | `# 33 Billing-only cell check` | servicing-NPI statement |
| 34 | 44 | `34_operational_evaluation.ipynb` | `# 34 Operational evaluation under a monthly screening budget` | operational figure and table |
| 35 | 46 | `35_drop_thresholds.ipynb` | `# 35 Outcome categories and event studies by drop threshold` | categories table |
| 36 | 48 | `36_continued_activity_model.ipynb` | `# 36 Exploratory continued-activity model` | exploratory model |
| 37 | 45 | `37_large_evaluation.ipynb` | `# 37 Evaluation of the 50% sample run` | headline figure, 50% tables |
| 38 | 49 | `38_outcome_decomposition.ipynb` | `# 38 Outcome-category decomposition of the stored scores` | decomposition figures and table |
| 39 | 51 | `39_prediction_checks.ipynb` | `# 39 Prediction checks on the stored scores` | decomposition checks, 50% operational table |
| 40 | 50 | `40_thesis_figures.ipynb` | `# 40 Thesis figures` | all figures |

`run_large.py` (50% build and fit) runs between 36 and 37. It needs 13 and 17 (frozen settings), and 37-39 read its scores.

If a title above does not describe what the notebook computes (check the code), correct the title to the code, not the other way round. The new id in the title stays.

## 5. `src/`: keep 39 files, delete 6

Delete: `alt_label.py`, `consistency.py`, `label_check.py`, `pause_model.py`, `pred_event_study.py`, `sampling.py` (each is imported only by a deleted notebook; verified by an import-closure check).

Keep: `__init__`, `ablation_groups`, `billing_only_check`, `code_level`, `context_checks`, `covid_adjust`, `covid_windows`, `decomp_checks`, `decomposition`, `descriptives`, `eval_report`, `event_study`, `event_study_alt`, `feature_catalog`, `feature_map`, `featuresets`, `final_run`, `imbalance`, `imbalance_ext`, `imbalance_pipeline`, `label48`, `large_eval`, `large_model`, `modeling`, `nb_step` (called as `python -m src.nb_step` by `run_large.py`, so it is not visible as an import), `outcome_categories`, `outcome_sensitivity`, `paths`, `pause_label`, `reporting_audit`, `resmon`, `sample_composition`, `sector_eda`, `strengths`, `summarize`, `target_eda`, `thesis_figs`, `thesis_style`, `timing_checks`.

## 6. Content rules (the "only data results" request)

The notebooks must read like an analytical working file: code that computes, nothing that interprets. Apply to all 40 notebooks and to every kept module that writes result text.

**Notebooks**

- N1. Clear all outputs and execution counts of every code cell (`jupyter nbconvert --clear-output --inplace` is acceptable: it does not run code; or rewrite the JSON: `outputs: []`, `execution_count: null`). Currently 01, 05, 06, 08 and 24b contain 99 executed outputs.
- N2. Markdown: keep exactly one markdown cell per notebook, the first, containing only the title line from section 4. Delete all other markdown cells (105 in total, about 77,000 characters of explanation, method notes and project history).
- N3. Code comments: keep short technical comments (what a block does, units, parameters). Delete comments that narrate the project (supervisor / advisor / feedback, decision codes such as `D-005`, "new target", "previously", "we found", references to removed notebooks or to `docs/`).
- N4. `print` statements: keep prints of tables, numbers and file paths. Delete or shorten prints that contain explanatory sentences.
- N5. `save_summary(name, df=..., text=...)`: the summary files must contain only tables and neutral captions (for example `**by split**`, `**test, all rows**`). Remove from `text=` every sentence that explains, interprets, recommends or states a finding, and every header line that describes method or purpose in prose. Keep the tables and the parameter values that belong to the table (sample, split dates, number of bootstrap draws).
- N6. Parameters: the first code cell keeps its parameters. The default `SAMPLE_PCT` must equal the sample in the README stage table. Currently 01, 05, 07, 08, 09, 11, 12, 14 and 16 default to 20 and must be set to 5 (the development sample on which the thesis models are fitted); 06 stays 20 (the thesis descriptives use the 20% sample, built by `01` with `--pct 20`); all other notebooks already default to 5 (45 uses `PCT = 50`; 49, 50, 51, 53 have no sample parameter). Do not change any other parameter value.
- N7. Notebook-specific:
  - 01 and 24b: 24b differs from 01 only in `SAMPLE_PCT` and `TAG = f"_p{SAMPLE_PCT}c"`; keep both. Make the 24b title say so (section 4).
  - 05: the cross-check against `npi_to_zip5_cleaned_v7_duckdb.csv` stays (the file is listed in the README).
  - 07: the AII preview block (the cells that unzip `AII-*.zip` into `data/raw/aii`, list `aii/*.csv` and the `*caa*.csv` file and write `07_aii_preview`) is not used by any thesis result. Remove that block and the `AII_DIR` creation, after confirming that no later cell uses the variables it defines. Keep the part that reads `ManagedCare-montly-102025.csv`, `pi-dataset*.csv` and `dq_county_month_v1.parquet`.
  - 17: the `notes` list (sheet `protocol` and similar) holds method prose and decision codes (`D-002`, `D-004`, `D-005`). Replace by a plain key/value list of the parameters (sample, seed, split dates, N_PERM, N_BOOT, C_GRID) and remove the prose.
  - 50: no changes beyond N1-N4.

**Modules (`src/`)**

- M1. `summarize.py`: the docstring says the summaries are made for Claude to read; replace by a neutral description ("Write compact result tables to reports/summaries"). No behaviour change.
- M2. `imbalance_pipeline.py` (`protocol.md`, lines around 55-72), `imbalance_ext.py` (`protocol_levels_3_6.md`), `feature_map.py` (notes), `feature_catalog.py`, `label48.py`, `outcome_sensitivity.py`, `descriptives.py`, `strengths.py`, `eval_report.py`, `decomposition.py`, `decomp_checks.py`, `sample_composition.py`, `reporting_audit.py`, `outcome_categories.py`, `timing_checks.py`, `context_checks.py`, `ablation_groups.py`: these contain words from the forbidden list (supervisor / advisor / feedback / decision codes / `docs/` / removed notebooks). For each hit (use the `grep` in section 7): rewrite the docstring or comment to say what the code does, without history. Where text is **written into a result file** (for example `protocol.md`), reduce it to a parameter listing (what was run: sample, seed, split, bootstrap draws, feature set) without justification or advice. Do not change code logic, column names or file names.
- M3. References to removed notebooks ("notebook 02", "notebook 03", "notebook 21" and similar) in `imbalance.py`, `imbalance_pipeline.py`, `imbalance_ext.py`, `featuresets.py`, `label48.py`, `outcome_sensitivity.py`, `pause_label.py`, `feature_map.py`: rephrase to neutral wording. In `imbalance_pipeline.py` the optional read of `02_pred_*.parquet` (guarded by `exists()`) can stay, since it is harmless; describe it in one neutral line.
- M4. Figure text: titles and annotations inside figures must be neutral labels (axis names, group names), not statements of findings. `thesis_figs.py` and `thesis_style.py` already follow this; check the other plotting code (`grep -n "set_title\|suptitle\|annotate\|\.text(" src/*.py`) and neutralise any sentence-like title.
- M5 (optional, only if time allows). Functions that are no longer called anywhere after the deletions (for example `screening` in `featuresets.py`, which only notebook 21 used) can be removed. Remove a function only if `grep -rn "<name>" notebooks src run_*.py` finds no use. When in doubt, keep it.

**Root scripts**

- R1. Replace `run_all.py` by `handover/replacement_files/run_all.py` (the old one is tied to the deleted notebooks 02/03 and to macOS-only calls; `src/nb_step.py` needs only `NB_DIR`, `NOTEBOOKS` and `set_param`, which the new file provides).
- R2. `run_large.py`: keep. Rename the informal "Morning report" to "Run report" (file `MORNING_REPORT.md` → `RUN_REPORT.md`, three places: docstring line 12, the heading around line 257, the write at line 270, and the final print at line 320). Keep the technical description in the docstring and add one usage line: `python run_large.py --build-ladder 50 --model-ladder 50`. The macOS `caffeinate` call is not in this file, so nothing else changes. In the README (section 5) the run logs are described as `runs/large_<timestamp>/`; no change needed.
- R3. Replace `requirements.txt` by `handover/replacement_files/requirements.txt` (the old list lacked `lightgbm`, `optuna`, `imbalanced-learn`, `scipy`, `psutil` and listed unused packages). Replace `.gitignore` by `handover/replacement_files/gitignore.txt` (rename to `.gitignore`).
- R4. Copy `handover/README_draft.md` to `README.md`. Check each statement against the code of the copy (data file names in section 3, the stage table, the thesis-item table) and fix any discrepancy; keep the structure. Remove the HTML comment at the end only after the user has pinned the package versions. The draft uses the original ids; it is renumbered in step 7b (item 6).

## 7a. Verify (static, still with the original ids)

1. `python3 -I handover/check_clean.py` from the copy root. It must end with `0 FAIL`; review every `WARN` (long text literals may be code strings such as SQL or docstrings; real prose in result text must be removed).
2. Search for leftovers (each command must print nothing for the kept files):
   ```
   grep -rniE "claude|supervisor|advisor|qiwei|feedback|D-0[0-9][0-9]|research_log|topic_derivation|docs/|graphify" notebooks src run_all.py run_large.py README.md
   grep -rnE "notebooks? (00|03|04|10|13|15|19|21|31|38|39|41|42|43|47)\b" notebooks src run_all.py run_large.py README.md
   grep -rnE "from src( import .*|\.)(alt_label|consistency|label_check|pause_model|pred_event_study|sampling)" notebooks src
   ```
3. Every notebook id in `README.md` exists in `notebooks/`, and every file name in the README data table is spelled as in the notebooks (`grep -n "RAW /" notebooks/*.ipynb src/*.py` shows the names the code expects).
4. Do not run the notebooks. Tell the user which smoke test to run (section 8).

Save the checker output of 7a for the report.

## 7b. Renumber the notebooks 01-40 (workflow order, section 4)

Do this only after 7a ends with `0 FAIL` and the greps print nothing. The removed-notebook checks of 7a cannot run afterwards, because the new ids reuse old numbers such as 02, 03 and 10.

**Principle: only notebook file names, titles and text that names a notebook change. Output names do not change.** Every file a notebook writes or reads keeps its original id prefix, because the prefixes link the notebooks to each other:
- summaries, tables and figures, e.g. `18_imbalance_ablation_*`, `35_outcome_categories_*`, `05_pipeline_flow`
- folders and files in `data/processed`, e.g. `18_scores/`, `23_scores/`, `46_outcomes_p5.parquet`, `48_scores/`, `45_large/`, `01_panel_target_p5`
- `run_large` step folders

Renaming them would change what the code reads and writes (rule 0.3). After 7b, the original id is just the output prefix of a notebook, and the README lists it next to the new id (item 6).

1. **Rename the files** with `mv`, from the old name to the new file name in section 4. There are 40 moves. Do them through temporary names (`mv 18_x.ipynb tmp_13_models_levels_1_2.ipynb` for all of them, then strip `tmp_`), so that no new name overwrites an old file that has not been moved yet (for example, new 13 and old 13).
2. **Titles:** the first markdown cell already holds the new title (N2). Check that each title starts with the new id of its file.
3. **Text that names a notebook**, in notebook code cells (comments and prints) and in `src/*.py` (docstrings and comments): replace `notebook NN` / `notebooks NN and MM` / `(notebook NN)` with the new ids using the old→new map in section 4. Examples:
   - `src/decomp_checks.py`: "Notebook 51" → "Notebook 39", "notebook 18 scores" → "notebook 13 scores", "notebook 45" → "notebook 37"
   - `src/eval_report.py`: "notebooks 18 and 23" → "notebooks 13 and 17"
   - `src/thesis_figs.py`: "notebook 24" → "notebook 18"

   Do **not** touch the model name `'REF logistic L2 (notebook 02)'`: it is the stem of a score file in `18_scores/` and a row label in results (rule 0.3). Do **not** touch string literals that are file or folder names (`'18_scores'`, `f'46_outcomes{TAG}'`, `"45_large"`, `save_summary('30_…')`). Find the candidates with `grep -nE "[Nn]otebooks? [0-9]{2}b?" src/*.py` and the `jq` code dump of each notebook, then map them one by one. Do not use a blind global replacement: `notebook 12` (old county) and `notebook 12` (new baseline) must not be confused, so map from the old ids in a single pass, e.g. one `perl` call per file with a lookup hash.
4. **`src/feature_catalog.py`:** the `LOC_*` strings (`NB01`, `LOC_H`, `LOC_G`, `LOC_C`, `LOC_N`, `LOC_P`, `LOC_CP`, `LOC_E` and any other `notebooks/…ipynb` path) are written into the feature map. Change them as follows:
   - Replace the file names with the new ones (`11_features_group_code_hist.ipynb` → `03_features_history_group_code.ipynb`, `05_features_nppes.ipynb` → `04_features_nppes.ipynb`, `08_features_peer.ipynb` → `05_features_peer.ipynb`, `09_features_comp.ipynb` → `09_features_group_composition.ipynb`, `07_features_context.ipynb` → `06_features_state_context.ipynb`, and so on).
   - Recount the `cell N` numbers in the cleaned notebook: 1-based over all cells, with the title cell as cell 1. The old numbers are wrong once the markdown cells are gone.
   - Leave the `{MOD}:NN` line references unchanged unless the module lines moved during the cleanup; if they moved, recount them too.
   - `LOC_OLD` (it mentions `D-004` and `research_log`) is handled by M2. Reduce it to a neutral "earlier version of notebook 09 (not in this repository)".
5. **`run_large.py`:** map the build step ids. These are keys only, and the order stays the same, so the build runs exactly as before:
   - `BUILD_STEPS = ["01", "04", "06", "05", "07", "08", "03"]`, with the comment `# dependency order (05 needs 04, 08 needs 07)`
   - `STEP_FAMS = {"04": ["nppes"], "06": ["context"], "05": ["peer"], "07": ["county"], "08": ["ctx"], "03": ["hist", "group", "code"]}`
   - `if step == "01":` stays.
   - Docstring line 6: `(run_all notebooks 01 04 06 05 07 08 03, one process per step)`.
   - `src/nb_step.py` takes its step ids from the file names through `run_all.NOTEBOOKS`, so it needs no change.
6. **`run_all.py`:** map the usage examples in the docstring: `--steps 01 03 04 05 06 07 08 09 10` (panel and feature tables), `--steps 12 13 14` (baseline and models), `--steps 40` (thesis figures), `--steps 11 --set N_BOOT=50`. In line 8, replace `(01, 24b, ...)` with `(01, 02, ... 40)`.
7. **`README.md`:** renumber every notebook id in sections 1, 3 (column "Read by"), 4 and 6 with the map, and reorder the rows of the stage table in section 4 into the new order. Use the stage names of section 4 (Data preparation; Features and models; Evaluation and analyses of the stored scores). Then:
   - Add one column, **"Output prefix"**, to the stage table, giving the original id (e.g. new 13 → `18_`).
   - Add one sentence under the table: "Result files keep the prefix in the column 'Output prefix' (for example `reports/summaries/18_*.md` and `data/processed/18_scores/` are written by notebook 13)."
   - In section 5, replace "Result tables of notebook NN" with "Result tables; NN = output prefix of the notebook (section 4)", and map the notebook ids in the right-hand column (e.g. "Models of notebooks 13 and 14").
   - Update the example command to `python run_all.py --pct 5 --steps 01 03 04 05 06 07 08 09 10`.
   - In the dependency column, write the dependencies with new ids: 05 needs 04, 08 needs 07, 12 needs 01 and 03, 13 needs 01, 03 and 12, 19 needs 18, 20 needs 19 and 13, 27 needs 23, 26 needs 13 and 17, 30/31/32/34 need 29, 38 needs 13, 17, 35, 36 and the `run_large.py` run.
8. **`handover/check_clean.py`:** set `KEEP_NB` to the new ids `01 02 … 40` (no `24b`). Set `CUT_NB = []` and skip the `CUT_REF` check (guard the two `CUT_REF.search` blocks with `if CUT_NB:`), because the old removed ids are valid new ids now. In the `run_*.py` check (line 143), drop the regex `\b(03|04|10|13|15)_\w+\.ipynb`, for the same reason. This edits only the checker, which is deleted at the end.

## 7c. Verify again (new ids)

1. `python3 -I handover/check_clean.py` must end with `0 FAIL`. Its "README does not mention notebook NN" WARN lines must be gone for 01-40.
2. `ls notebooks` shows exactly `01_…` to `40_…`, with no gaps and no `24b` or `tmp_` names. Each first cell starts with `# NN ` and the same `NN` as the file name: `for f in notebooks/*.ipynb; do jq -r '.cells[0].source|if type=="array" then join("") else . end' "$f"; done`.
3. `grep -rnE "[Nn]otebooks? [0-9]{2}b?" src notebooks run_all.py run_large.py README.md`: every hit names the notebook by its **new** id. Check each hit against section 4. A hit with an old id that was missed is a FAIL of this step.
4. `grep -rn "notebooks/[0-9]" src`: every path exists in `notebooks/`.
5. `grep -n "BUILD_STEPS\|STEP_FAMS" run_large.py`: the ids are 01 03 04 05 06 07 08.

## 8. Final steps and report

1. Delete the `handover/` folder (it contains this file, the checker and the replacement files): `rm -rf handover`. Do this last, after the checker passed.
2. Report to the user:
   - the number of notebooks (expected 40) and modules (expected 39) left
   - the output of the checker before and after renumbering (7a and 7c; expected `0 FAIL` both times), from before it was deleted
   - the old→new id map (section 4)
   - every place where a rule could not be applied or an edit was skipped because it was not clearly safe
   - the list of modules where result text was changed
3. Tell the user what only they can do:
   - Run a smoke test on the copy with the data: `python run_all.py --pct 1 --steps 01 03 04` (1% sample: panel, reference features, NPPES), then `--steps 12 13` (baseline, models levels 1-2), to confirm that nothing broke.
   - The thesis files written outside this repository (e.g. `Feature_Map.pdf`, which shows notebook locations) still use the original ids. If they are handed over too, regenerate them with notebook 11 or note the map.
   - Pin the package versions of the environment that produced the thesis results (`pip freeze`), put them in `requirements.txt` and delete the placeholder comment in the README.
   - Confirm the descriptions in README section 3 for the four derived input files (`npi_to_zip5_cleaned_v7_duckdb.csv`, `npi_county_bridge_hud_v1_duckdb.csv`, `county_static_v2.csv`, `dq_county_month_v1.parquet`), which were prepared outside this repository.
   - Decide whether to hand over a git history (the copy has none).
