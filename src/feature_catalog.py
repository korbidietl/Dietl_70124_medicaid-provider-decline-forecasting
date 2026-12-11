"""Hand-curated catalog of every feature built in this project (used, on hold or discarded): definition, source, time basis and
leakage status. Read by the leakage audit (src/timing_checks.py) and the availability table (src/ablation_groups.py). The feature
map built from it is attached to the thesis. Nothing numeric in this file is used as a result except quotes of earlier runs in `insights`,
each with its source (summary file).

Unit = servicing NPI x origin month t. Target y = mean claim lines t+1..t+6 <= 30% of mean t-11..t AND last 3 horizon
months also <= 30%; onset table: only origins with trend_3_12 >= 0.8; floor cl_mean_12 >= 50.
"""

NB01 = "notebooks/01_build_panel.ipynb"
NB01_ACT = f"{NB01} cell 5 (activity_unit SQL)"
NB01_ENR = f"{NB01} cell 7 (enrollment_month SQL)"
NB01_PAN = f"{NB01} cell 8 (panel SQL)"
MOD = "src/modeling.py"

# data sources (short names used in the map)
SP = "Medicaid provider spending (HCPCS)"
NDC = "Medicaid provider spending (NDC)"
ENRL = "Medicaid provider enrollment segments"
REV = "Medicare revoked providers"
NPPES = "NPPES full file (Feb 2026 snapshot)"
NPPES_D = "NPPES deactivation report"
HUD = "HUD ZIP->county bridge (npi_county_bridge_hud_v1)"
CSTAT = "county_static_v2 (ADI block groups -> county aggregates; CDC SVI county; vintages per source file)"
PI = "CMS Medicaid/CHIP performance indicators (pi-dataset, Oct 2026 release)"
MC = "CMS managed-care enrollment (ManagedCare-montly-102025, AII)"
DQ = "T-MSIS data-quality flags (dq_county_month_v1)"
HPSA = "HRSA HPSA designations (PC/DH/MH)"
MUA = "HRSA MUA/P designations"
FQHC = "HRSA health-center (FQHC) sites"
CRE = "Census Community Resilience Estimates (tract)"
DAC = "CMS Doctors & Clinicians (DAC) national file"

# ---- leakage labels ----
OK = "OK: only data up to t"
OK_LAG = "OK: state-month value lagged 2 months (publication lag)"
SNAP = "Snapshot (post-t): one static value per unit from a file published after the data period; mild survivorship risk"

# Families that make up the reference model (B + hist + group + code; XGB test lift@10% 3.12)
BEST_FAMILIES = {"A", "B", "hist", "group", "code"}

CATALOG = []


def F(name, family, group, description, calculation, sources, defined_in, status, status_reason="", insights="", leakage=OK,
      dtype="num"):
    CATALOG.append(dict(feature_name=name, family=family, feature_group=group, description=description, calculation=calculation,
                        data_sources="; ".join(sources) if isinstance(sources, (list, tuple)) else sources, defined_in=defined_in,
                        status=status, status_reason=status_reason, insights=insights, leakage_check=leakage, dtype=dtype))


KP = "Keep (provisional)"      # features of the reference model
BEST_REASON = "in reference model (B+hist+group+code)"

# =====================================================================================================================
# Feature set A (src/modeling.py:9) - notebook 01
# =====================================================================================================================
LOC_A = f"{NB01_PAN}; {MOD}:9"
F("cl_total", "A", "historical activity (level)", "Claim lines of the clinician in the origin month t (HCPCS lines as servicing NPI + NDC lines as prescriber)",
  "sum(claim_lines) in month t, HCPCS + NDC", [SP, NDC], f"{NB01_ACT}; {LOC_A}", KP, BEST_REASON,
  "Top permutation feature in every tree run (XGB PR-AUC drop 0.058 on val, B+hist+group+code p5). Largely a size effect: "
  "small units decline more often (billing-unit EDA: decline rate 8.4% in the smallest size decile vs 2.0% in the largest).")
F("cl_mean_3", "A", "historical activity (level)", "Mean monthly claim lines over the last 3 months", "mean(cl_total) over t-2..t", [SP, NDC], LOC_A, KP, BEST_REASON)
F("cl_mean_12", "A", "historical activity (level)", "Mean monthly claim lines over the last 12 months (baseline level of the target)",
  "mean(cl_total) over t-11..t", [SP, NDC], LOC_A, KP, BEST_REASON,
  "Eligibility floor >= 50. Size bands: >1000 lines/month = 11% of test rows, 5% of declines but 47% of lost volume (earlier XGBoost run, B + hist + group + code, p5).")
F("cl_std_12", "A", "volatility", "Standard deviation of monthly claim lines over 12 months", "stddev_pop(cl_total) over t-11..t", [SP, NDC], LOC_A, KP, BEST_REASON)
F("active_12", "A", "historical activity (level)", "Number of months with any activity in the last 12", "count(cl_total > 0) over t-11..t",
  [SP, NDC], LOC_A, KP, BEST_REASON, "Eligibility requires >= 9, so the feature only takes values 9-12 in the model table.")
F("paid_mean_12", "A", "historical activity (level)", "Mean monthly Medicaid paid amount over 12 months (HCPCS + NDC)", "mean(paid_total) over t-11..t",
  [SP, NDC], LOC_A, KP, BEST_REASON, "Not capped: HCPCS '20' holds 485 absurd paid values up to 7.5e12 and 16% of rows have paid = 0 (06_eda_1_overview_p20).")
F("n_hcpcs_mean_12", "A", "service mix", "Mean number of distinct HCPCS codes billed per month", "mean(count distinct hcpcs per month) over t-11..t", [SP], LOC_A, KP, BEST_REASON)
F("n_billing_mean_12", "A", "billing structure", "Mean number of distinct billing NPIs the clinician works through per month",
  "mean(count distinct billing_npi per month) over t-11..t", [SP], LOC_A, KP, BEST_REASON,
  "Was n_servicing_mean_12 at the billing-NPI unit (renamed with the unit change to the servicing NPI).")
F("enrolled_months_12", "A", "enrollment / administrative", "Months in the last 12 with at least one Medicaid/CHIP enrollment segment",
  "count(n_states_enrolled > 0) over t-11..t", [ENRL], f"{NB01_ENR}; {LOC_A}", KP, BEST_REASON)
F("tenure_months", "A", "provider characteristics", "Months since the clinician's first activity in the data (left-censored at Jan 2018)",
  "row number of month t in the gap-free grid from first active month", [SP, NDC], LOC_A, KP, BEST_REASON,
  "Permutation drop 0.0075 (XGB) / 0.0054 (RF), val, B+hist+group+code p5. Left-censoring: everyone active in Jan 2018 starts at 1.")
F("trend_3_12", "A", "trend", "Recent level vs. 12-month level", "cl_mean_3 / cl_mean_12", [SP, NDC], LOC_A, KP, BEST_REASON,
  "Onset gate: the main model table keeps only trend_3_12 >= 0.8, so the range is truncated; 50% of all declines were already underway at t "
  "and are outside the onset target (01_panel_target_p5). As a naive score it reaches only lift@10% 1.54 on test.")
F("cv_12", "A", "volatility", "Coefficient of variation of monthly claim lines", "cl_std_12 / cl_mean_12", [SP, NDC], LOC_A, KP, BEST_REASON,
  "Declining units are more volatile before the origin (billing-unit EDA: median baseline CV 0.49 for positives vs 0.30, 06_eda_8_target_p20).")
F("yoy_ratio", "A", "trend", "Claim lines in t vs. the same month a year earlier", "cl_total(t) / cl_total(t-12)", [SP, NDC], LOC_A, KP, BEST_REASON,
  "Most important feature in the 1%/20% billing-unit runs; still 3rd in permutation importance at the servicing unit (XGB 0.0097, RF 0.0116).")
F("paid_per_claim_12", "A", "price / reimbursement", "Average paid per claim line", "paid_mean_12 / cl_mean_12", [SP, NDC], LOC_A, KP, BEST_REASON,
  "Inherits the uncapped paid outliers (see paid_mean_12).")
F("ndc_share_12", "A", "service mix", "Share of claim lines that are pharmacy (NDC) lines", "sum(cl_ndc) / sum(cl_total) over t-11..t", [SP, NDC], LOC_A, KP,
  BEST_REASON, "Mean 1.25% (01_panel_target_p5): almost always ~0.")
F("n_states_enrolled", "A", "enrollment / administrative", "Number of states with an active enrollment segment in month t", "count distinct state of segments covering t",
  [ENRL], f"{NB01_ENR}; {LOC_A}", KP, BEST_REASON)
F("enrl_medicaid", "A", "enrollment / administrative", "Enrolled in a Medicaid plan in month t", "max(plan_desc ILIKE '%MEDICAID%') over segments covering t",
  [ENRL], f"{NB01_ENR}; {MOD}:18", KP, BEST_REASON, "88% of model rows = 1 (01_panel_target_p5).", dtype="bin")
F("enrl_chip", "A", "enrollment / administrative", "Enrolled in a CHIP plan in month t", "max(plan_desc ILIKE '%CHIP%') over segments covering t",
  [ENRL], f"{NB01_ENR}; {MOD}:18", KP, BEST_REASON, dtype="bin")
F("revoked_by_t", "A", "enrollment / administrative", "Medicare revocation effective on or before t", "first revocation_date <= t",
  [REV], f"{NB01_PAN}; {MOD}:18", KP, BEST_REASON,
  "Practically constant 0 in model rows. Revocation is a lagging event: activity falls ~6 months before the effective date (06_eda_7_revocations_p20).",
  leakage="OK (revocation list is a later snapshot; lifted revocations may be missing)", dtype="bin")
F("prvdr_type", "A", "provider characteristics", "Enrollment provider type (individual vs. organisation code) in month t", "max(prvdr_type) of segments covering t",
  [ENRL], f"{NB01_ENR}; {MOD}:19", KP, BEST_REASON, "Missing for 3.5% of model rows (01_panel_target_p5).", dtype="cat")
F("enrl_status_cd", "A", "enrollment / administrative", "Enrollment status code in month t", "min(status_cd) of segments covering t",
  [ENRL], f"{NB01_ENR}; {MOD}:19", KP, BEST_REASON, "",
  leakage="CHECK: status is recorded per segment in a later extract; if a segment's status reflects its end state it could carry post-t information", dtype="cat")
F("state", "A", "state / county context", "Enrollment state in month t", "min(state) of segments covering t (arbitrary for multi-state units)",
  [ENRL], f"{NB01_ENR}; {MOD}:19", KP, BEST_REASON,
  "Decline rate by state 2.6% (SD) to 9.5% (UT) at the billing unit (06_eda_6_states_p20). 16% of billing NPIs are enrolled in 4+ states and carry 45% of volume, "
  "for them MIN(state) is a poor location.", dtype="cat")
F("month_of_year", "A", "seasonality", "Calendar month of the origin", "month(t); one-hot for logistic, numeric (month_num) for trees",
  ["calendar"], f"{NB01_PAN}; {MOD}:19", KP, BEST_REASON,
  "Seasonality in origins: Feb/Nov/Jan up, May-Jul down (logistic coefficients, 1% billing sample). Tree permutation drop 0.005 (XGB).", dtype="cat")

# =====================================================================================================================
# Feature set B extras (src/modeling.py:13) - notebook 01
# =====================================================================================================================
LOC_B = f"{NB01_PAN}; {MOD}:13"
for lag in (1, 2, 3):
    F(f"cl_lag_{lag}", "B", "historical activity (level)", f"Claim lines {lag} month(s) before t", f"cl_total(t-{lag})", [SP, NDC], LOC_B, KP, BEST_REASON,
      "Permutation drop 0.0079 (XGB, val, B+hist+group+code p5)." if lag == 2 else "")
F("cl_min_12", "B", "volatility", "Lowest monthly claim lines in the last 12 months", "min(cl_total) over t-11..t", [SP, NDC], LOC_B, KP, BEST_REASON)
F("cl_max_12", "B", "volatility", "Highest monthly claim lines in the last 12 months", "max(cl_total) over t-11..t", [SP, NDC], LOC_B, KP, BEST_REASON)
F("slope_rel_12", "B", "trend", "Linear trend over the last 12 months relative to the level", "OLS slope(cl_total ~ month) over t-11..t / cl_mean_12",
  [SP, NDC], LOC_B, KP, BEST_REASON)
F("drawdown_12", "B", "trend", "Current level vs. the peak of the last year", "cl_mean_3 / cl_max_12", [SP, NDC], LOC_B, KP, BEST_REASON,
  "Permutation drop 0.008 (XGB, val, B+hist+group+code p5); top-5 in the billing-unit B runs.")
F("min_to_mean_12", "B", "volatility", "Deepest month relative to the 12-month mean", "cl_min_12 / cl_mean_12", [SP, NDC], LOC_B, KP, BEST_REASON,
  "Permutation drop 0.0088 (XGB, val, B+hist+group+code p5); 2nd in the 1% billing-unit B run.")
F("months_since_zero", "B", "historical activity (level)", "Months since the last month without any activity", "t - last month with cl_total = 0 (tenure if none)",
  [SP, NDC], LOC_B, KP, BEST_REASON, "2nd in permutation importance (XGB 0.0106, val, B+hist+group+code p5); RF does not use it (-0.0002).")
F("patients_mean_12", "B", "historical activity (level)", "Mean monthly patients (HCPCS patients + NDC beneficiaries)",
  "mean(patients_total) over t-11..t; summed over HCPCS cells, so a patient seen for 2 codes counts twice", [SP, NDC], LOC_B, KP, BEST_REASON)
F("patients_trend_3_12", "B", "trend", "Recent vs. 12-month patient level", "mean(patients, t-2..t) / patients_mean_12", [SP, NDC], LOC_B, KP, BEST_REASON)
F("paid_trend_3_12", "B", "trend", "Recent vs. 12-month paid level", "mean(paid, t-2..t) / paid_mean_12", [SP, NDC], LOC_B, KP, BEST_REASON)
F("n_hcpcs_trend_3_12", "B", "service mix", "Recent vs. 12-month number of HCPCS codes", "mean(n_hcpcs, t-2..t) / n_hcpcs_mean_12", [SP], LOC_B, KP, BEST_REASON)
F("paid_per_patient_12", "B", "price / reimbursement", "Paid per patient over 12 months", "paid_mean_12 / patients_mean_12", [SP, NDC], LOC_B, KP, BEST_REASON)
F("claims_per_patient_12", "B", "service mix", "Claim lines per patient over 12 months (service intensity)", "cl_mean_12 / patients_mean_12",
  [SP, NDC], LOC_B, KP, BEST_REASON, "Permutation drop 0.0091 (XGB, val, B+hist+group+code p5). Median 1.07 claims per patient at the billing unit (06_eda_5).")
F("top_hcpcs_share", "B", "service mix", "Share of month-t claim lines in the clinician's top HCPCS code", "max_h(cl_h) / sum_h(cl_h) in month t",
  [SP], f"{NB01_ACT}; {LOC_B}", KP, BEST_REASON, "Permutation drop 0.0068 (XGB, val, B+hist+group+code p5).")
F("hhi_hcpcs", "B", "service mix", "HHI concentration of HCPCS codes in month t", "sum_h(share_h^2) in month t", [SP], f"{NB01_ACT}; {LOC_B}", KP, BEST_REASON)
F("entropy_hcpcs", "B", "service mix", "Shannon entropy of HCPCS codes in month t", "-sum_h(share_h * ln share_h) in month t", [SP], f"{NB01_ACT}; {LOC_B}", KP, BEST_REASON)
F("top_billing_share", "B", "billing structure", "Share of month-t claim lines through the clinician's main billing NPI", "max_b(cl_b) / sum_b(cl_b) in month t",
  [SP], f"{NB01_ACT}; {LOC_B}", KP, BEST_REASON, "Was top_servicing_share at the billing-NPI unit (renamed with the unit change to the servicing NPI).")
F("hhi_hcpcs_12", "B", "service mix", "12-month mean of the monthly HCPCS HHI", "mean(hhi_hcpcs) over t-11..t", [SP], LOC_B, KP, BEST_REASON)
F("entropy_hcpcs_12", "B", "service mix", "12-month mean of the monthly HCPCS entropy", "mean(entropy_hcpcs) over t-11..t", [SP], LOC_B, KP, BEST_REASON)
F("top_billing_share_12", "B", "billing structure", "12-month mean of the main-billing-NPI share", "mean(top_billing_share) over t-11..t", [SP], LOC_B, KP, BEST_REASON,
  "Was top_servicing_share_12 at the billing-NPI unit.")
F("market_trend_3_12", "B", "peer / market context", "Median recent trend of all units in the sample in month t", "median(trend_3_12 | cl_mean_12 >= 50) by month",
  [SP, NDC], LOC_B, KP, BEST_REASON, "Permutation drop 0.0047 (XGB) but -0.0024 (RF): acts as a time indicator (one value per month).")
F("state_trend_3_12", "B", "peer / market context", "Median recent trend of units in the same state in month t", "median(trend_3_12 | cl_mean_12 >= 50) by state (MIN state) x month",
  [SP, NDC, ENRL], LOC_B, KP, BEST_REASON)
F("trend_vs_state", "B", "peer / market context", "Own recent trend minus the state median", "trend_3_12 - state_trend_3_12", [SP, NDC, ENRL], LOC_B, KP, BEST_REASON,
  "Top-5 importance in the 1% billing-unit B run.")

# =====================================================================================================================
# hist (src/modeling.py:48) - notebook 03 cell 3
# =====================================================================================================================
LOC_H = f"notebooks/03_features_history_group_code.ipynb cell 3; {MOD}:48"
F("cl_mean_24", "hist", "historical activity (level)", "Mean monthly claim lines over 24 months", "mean(cl_total) over t-23..t (NULL if < 24 months)", [SP, NDC], LOC_H, KP, BEST_REASON,
  "Coverage 75% (24 months of history needed).")
F("level_12_vs_prev12", "hist", "trend", "Last 12 months vs. the 12 months before", "cl_mean_12 / mean(cl_total, t-23..t-12)", [SP, NDC], LOC_H, KP, BEST_REASON)
F("yoy_3", "hist", "trend", "Last 3 months vs. the same 3 months a year earlier", "cl_mean_3 / mean(cl_total, t-14..t-12)", [SP, NDC], LOC_H, KP, BEST_REASON)
F("trend_lag12", "hist", "seasonality", "trend_3_12 one year earlier (own seasonal pattern)", "trend_3_12(t-12)", [SP, NDC], LOC_H, KP, BEST_REASON)
F("trend_adj", "hist", "trend", "Season-adjusted recent trend", "trend_3_12 / trend_3_12(t-12)", [SP, NDC], LOC_H, KP, BEST_REASON)
F("peak_gap_24", "hist", "trend", "Recent 3-month level vs. the highest 3-month level in 24 months", "cl_mean_3 / max(cl_mean_3 over t-23..t)",
  [SP, NDC], LOC_H, KP, BEST_REASON,
  "Clearest univariate gradient of all added features: decline rate 4.6% in the lowest quintile -> 1.8% in the highest (train, Spearman -0.055; 11_features_group_code_hist_p5).")

# =====================================================================================================================
# group (src/modeling.py:50) - notebook 03 cells 4-5 (all servicing NPIs of the group, full data)
# =====================================================================================================================
LOC_G = f"notebooks/03_features_history_group_code.ipynb cells 4-5; {MOD}:50"
F("g_cl_mean_12", "group", "billing structure", "Mean monthly claim lines of the clinician's current billing group (all its clinicians)",
  "group = billing NPI with most lines in the clinician's latest active month <= t; sum of group lines over t-11..t / 12", [SP], LOC_G, KP, BEST_REASON)
F("g_trend", "group", "billing structure", "Recent trend of the whole billing group", "group lines t-2..t / 3 over group lines t-11..t / 12", [SP], LOC_G, KP, BEST_REASON)
F("g_trend_excl", "group", "billing structure", "Recent trend of the group without the clinician", "as g_trend, clinician's own lines removed", [SP], LOC_G, KP, BEST_REASON,
  "Coverage 68%: NULL for single-clinician groups.")
F("trend_vs_group", "group", "billing structure", "Own recent trend minus the trend of the rest of the group", "trend_3_12 - g_trend_excl", [SP], LOC_G, KP, BEST_REASON,
  "Coverage 68%.")
F("g_unit_share", "group", "billing structure", "Clinician's share of the group's lines over 12 months", "own lines in group / group lines, t-11..t", [SP], LOC_G, KP, BEST_REASON)
F("g_n12", "group", "billing structure", "Number of clinicians active in the group in the last 12 months", "count servicing NPIs with a claim in t-11..t", [SP], LOC_G, KP, BEST_REASON,
  "Permutation drop 0.0052 (XGB), -0.0006 (RF).")
F("g_left_share", "group", "billing structure", "Share of the group's clinicians who were active before but not in the last 3 months (churn out)",
  "(n active t-11..t - n active t-2..t) / n active t-11..t", [SP], LOC_G, KP, BEST_REASON,
  "Highest-ranked group feature: permutation drop 0.006 (XGB) / 0.0017 (RF); Spearman +0.03 (train).")
F("g_new_share", "group", "billing structure", "Share of the group's clinicians that are new (active only in the last 3 months)",
  "(n active t-11..t - n active t-11..t-3) / n active t-11..t", [SP], LOC_G, KP, BEST_REASON, "Spearman +0.03 (train).")
F("g_changed_6m", "group", "billing structure", "Clinician's main billing group changed in the last 6 months", "group(t) != group(t-6)", [SP], LOC_G, KP, BEST_REASON)

# =====================================================================================================================
# code (src/modeling.py:53) - notebook 03 cell 6 (national claim lines per HCPCS code, full data)
# =====================================================================================================================
LOC_C = f"notebooks/03_features_history_group_code.ipynb cell 6; {MOD}:53"
F("code_trend_w", "code", "peer / market context", "National trend of the clinician's HCPCS codes, weighted by the clinician's own volume",
  "sum_h w_h * (national lines t-2..t / 3) / (national lines t-11..t / 12) / sum_h w_h; codes with >= 1000 national lines/12m", [SP], LOC_C, KP, BEST_REASON)
F("code_trend_top", "code", "peer / market context", "National trend of the clinician's main HCPCS code", "national trend of argmax_h w_h", [SP], LOC_C, KP, BEST_REASON)
F("code_shrink_share", "code", "peer / market context", "Share of the clinician's volume in codes that shrink nationally", "sum w_h [trend_h < 0.85] / sum w_h",
  [SP], LOC_C, KP, BEST_REASON, "Coverage 27%: NULL also when no code shrinks (SQL FILTER over empty set = NULL, should be 0); trees see it via the missing indicator.")
F("code_cover", "code", "data quality", "Share of the clinician's volume in codes with enough national volume for a trend", "sum w_h [trend defined] / sum w_h", [SP], LOC_C, KP, BEST_REASON)
F("trend_vs_code", "code", "peer / market context", "Own recent trend minus the national trend of the own codes", "trend_3_12 - code_trend_w", [SP], LOC_C, KP, BEST_REASON,
  "Spearman -0.03 (train).")

# =====================================================================================================================
# nppes (src/modeling.py:31) - notebook 04 cell 5; npi_age_months derived in src/modeling.py
# =====================================================================================================================
LOC_N = f"notebooks/04_features_nppes.ipynb cells 4, 5; {MOD}:31"
R_NPPES = ("No gain: 20% billing-unit run, test PR-AUC logit/RF/XGB 0.231/0.251/0.244 without vs 0.229/0.249/0.243 with NPPES, val worse "
           ". Not re-tested at the servicing unit before the feature map.")
SN = f"{SNAP}; blank records (= NPIs deactivated by 2026) leak the future -> those rows are dropped when the family is used (nppes_ok)"
F("npi_age_months", "nppes", "provider characteristics", "Months since NPI enumeration", "date_diff(month, enumeration date, t)", [NPPES], LOC_N, "Discarded", R_NPPES,
  "Weak: decline rate nearly flat across NPI-age quintiles (05_features_nppes_p20).", SN)
F("n_taxonomies", "nppes", "provider characteristics", "Number of taxonomy codes on the NPI record", "count non-empty taxonomy slots 1-15", [NPPES], LOC_N, "Discarded", R_NPPES,
  "Weak (05_features_nppes_p20).", SN)
F("is_org", "nppes", "provider characteristics", "NPI is an organisation (entity type 2)", "entity_type = 2", [NPPES], LOC_N, "Discarded", R_NPPES,
  "Univariate: individuals 7.3% vs organisations 3.9% decline rate (billing unit, 20%); mostly size in disguise.", SN)
F("is_sole_prop", "nppes", "provider characteristics", "Sole proprietor flag", "sole_prop = 'Y'", [NPPES], LOC_N, "Discarded", R_NPPES, "", SN)
F("is_org_subpart", "nppes", "provider characteristics", "Organisation subpart flag", "org_subpart = 'Y'", [NPPES], LOC_N, "Discarded", R_NPPES, "", SN)
F("taxonomy_4", "nppes", "provider characteristics", "Primary taxonomy family (first 4 characters; families < 0.1% of units = 'other')", "substr(primary taxonomy, 1, 4)",
  [NPPES], LOC_N, "Discarded", R_NPPES,
  "Univariate: 363L nurse practitioners 9.2%, 3336 pharmacies 6.6% vs 282N hospitals 1.8% decline rate; importance 0.0025 only (20%, billing unit).", SN, dtype="cat")
F("gender", "nppes", "provider characteristics", "Sex code (individuals only)", "Provider Sex Code if entity type 1", [NPPES], LOC_N, "Discarded", R_NPPES,
  "Female 8.6% decline rate vs base 5.0% (billing unit, 20%).", SN, dtype="cat")

# =====================================================================================================================
# peer (src/modeling.py:35) - notebook 05 cell 4
# =====================================================================================================================
LOC_P = f"notebooks/05_features_peer.ipynb cells 3, 4; {MOD}:35"
R_PEER = ("No gain: C (= B + peer) vs B at the servicing unit, p5 test lift@10% 2.92/3.04/2.94 for both; billing-unit gain +0.005-0.009 PR-AUC "
          "within noise. Still formally listed as feature set C (src/modeling.py:81).")
LP = "OK (peer values from month t; taxonomy from the NPPES snapshot, state = main_state computed over the full period 2018-2024)"
F("peer_trend_tax", "peer", "peer / market context", "Median recent trend of peers with the same specialty (taxonomy 4) in month t", "median(trend_3_12) by tax4 x month, >= 20 peers",
  [SP, NDC, NPPES], LOC_P, "Discarded", R_PEER, "", LP)
F("peer_trend_tax_state", "peer", "peer / market context", "Median recent trend of same-specialty peers in the same state", "median(trend_3_12) by tax4 x state x month, >= 20 peers",
  [SP, NDC, NPPES, ENRL], LOC_P, "Discarded", R_PEER, "Coverage 55%: only 10% of specialty x state x month cells have >= 20 peers in the 5% sample.", LP)
F("peer_decline_share_tax", "peer", "peer / market context", "Share of same-specialty peers already shrinking (trend < 0.7)", "mean(trend_3_12 < 0.7) by tax4 x month",
  [SP, NDC, NPPES], LOC_P, "Discarded", R_PEER, "", LP)
F("peer_decline_share_tax_state", "peer", "peer / market context", "Share of shrinking same-specialty peers in the same state", "mean(trend_3_12 < 0.7) by tax4 x state x month",
  [SP, NDC, NPPES, ENRL], LOC_P, "Discarded", R_PEER, "", LP)
F("trend_vs_peer_tax", "peer", "peer / market context", "Own recent trend minus the peer median (state peers, else national specialty peers)",
  "trend_3_12 - coalesce(peer_trend_tax_state, peer_trend_tax)", [SP, NDC, NPPES, ENRL], LOC_P, "Discarded", R_PEER,
  "Best new feature at the billing unit (XGB importance 0.018, 4th, 20%) but Spearman only -0.027; adds nothing beyond trend_3_12 at the servicing unit.", LP)
F("state_decline_share", "peer", "state / county context", "Share of units in the state already shrinking in month t", "mean(trend_3_12 < 0.7) by state x month",
  [SP, NDC, ENRL], LOC_P, "Discarded", R_PEER, "", LP)
F("state_yoy_median", "peer", "state / county context", "Median year-over-year ratio in the state in month t", "median(yoy_ratio) by state x month",
  [SP, NDC, ENRL], LOC_P, "Discarded", R_PEER, "", LP)

# =====================================================================================================================
# comp (src/modeling.py:43) - notebook 09 cells 3-4 (billing-NPI composition of each clinician)
# =====================================================================================================================
LOC_CP = f"notebooks/09_features_group_composition.ipynb cells 3-4; {MOD}:43"
R_COMP = ("Built at the servicing unit but never evaluated in a model there (the earlier runs B + comp and C + comp predate the unit change). "
          "The billing-unit predecessor (srv_* rows) gave no gain.")
NULL0 = "NULL when the filtered set is empty (should be 0); the 09 summary lists no coverage because it filters on the old srv_ prefixes."
F("n_bill_3", "comp", "billing structure", "Billing NPIs used in the last 3 months", "count billing NPIs with lines in t-2..t", [SP], LOC_CP, "TBD", R_COMP)
F("n_bill_9", "comp", "billing structure", "Billing NPIs used in the 9 months before", "count billing NPIs with lines in t-11..t-3", [SP], LOC_CP, "TBD", R_COMP)
F("bill_ratio", "comp", "billing structure", "Billing NPIs recent vs. before", "n_bill_3 / n_bill_9", [SP], LOC_CP, "TBD", R_COMP)
F("bill_new_share", "comp", "billing structure", "Share of recent billing NPIs that are new", "#(lines t-2..t, none t-11..t-3) / n_bill_3", [SP], LOC_CP, "TBD", R_COMP)
F("bill_left_share", "comp", "billing structure", "Share of earlier billing NPIs no longer used", "#(lines t-11..t-3, none t-2..t) / n_bill_9", [SP], LOC_CP, "TBD", R_COMP)
F("bill_vol_left", "comp", "billing structure", "Share of earlier volume in billing NPIs that went silent", "sum c9 [c3 = 0] / sum c9", [SP], LOC_CP, "TBD", R_COMP, NULL0)
F("bill_vol_new", "comp", "billing structure", "Share of recent volume in new billing NPIs", "sum c3 [c9 = 0] / sum c3", [SP], LOC_CP, "TBD", R_COMP, NULL0)
F("bill_vol_shrinking", "comp", "billing structure", "Share of earlier volume in billing NPIs that shrink (recent rate < 0.7 x earlier rate)",
  "sum c9 [c3/3 < 0.7 c9/9] / sum c9", [SP], LOC_CP, "TBD", R_COMP, NULL0)
F("bill_top_trend", "comp", "billing structure", "Trend of the clinician's main billing NPI", "(c3/3) / (c9/9) of the billing NPI with most lines", [SP], LOC_CP, "TBD", R_COMP)
F("top_bill_silent", "comp", "billing structure", "Main earlier billing NPI has no lines in the last 3 months", "c3 of argmax c9 = 0", [SP], LOC_CP, "TBD", R_COMP,
  "Within the own-trend band 0.8-0.95, decline rate 7.2% if the top billing NPI went silent vs 5.0% overall (train, 09_features_comp_p5).")

# billing-unit predecessors (unit = billing NPI; replaced by the bill_* versions)
LOC_OLD = "earlier version of notebook 09 (not in this repository)"
R_OLD = ("Superseded by the unit change. At the billing unit: B+comp 0.104/0.106/0.099 vs B 0.105/0.106/0.104 test PR-AUC (p5), "
         "|Spearman| <= 0.06, three features 12-24% coverage.")
for name, desc in [("n_srv_3", "Servicing NPIs of a billing NPI active in the last 3 months"), ("n_srv_9", "Servicing NPIs active in t-11..t-3"),
                   ("srv_ratio", "n_srv_3 / n_srv_9"), ("srv_new_share", "Share of recent servicing NPIs that are new"),
                   ("srv_left_share", "Share of earlier servicing NPIs no longer active"), ("srv_vol_left", "Share of earlier volume from servicing NPIs that went silent"),
                   ("srv_vol_new", "Share of recent volume from new servicing NPIs"), ("srv_vol_shrinking", "Share of earlier volume from shrinking servicing NPIs"),
                   ("srv_top_trend", "Trend of the biggest servicing NPI"), ("top_srv_silent", "Biggest servicing NPI silent in the last 3 months")]:
    F(name, "comp_billing_unit", "billing structure", desc + " (billing-NPI unit)", "mirror of the bill_* definition with billing and servicing swapped",
      [SP], LOC_OLD, "Discarded", R_OLD)

# =====================================================================================================================
# context: state-month enrollment (src/modeling.py:72) - notebook 06 cells 5, 6
# =====================================================================================================================
LOC_E = f"notebooks/06_features_state_context.ipynb cells 5, 6; {MOD}:72"
R_ENR = ("No gain, slightly worse: C+context vs C test PR-AUC 0.093/0.104/0.098 vs 0.103/0.108/0.106 (p5, billing unit). "
         "One value per state-month, cannot rank clinicians within a state.")
LE = OK_LAG + "; uses final/updated report rows (revisions published later)"
F("enr_chg_3m", "context", "state context (enrollment / policy)", "Log change of total Medicaid+CHIP enrollment over 3 months (state)", "ln(total(t-2) / total(t-5))",
  [PI], LOC_E, "Discarded", R_ENR, "Captures the 2023-24 unwinding; test-period values are outside the training range.", LE)
F("enr_chg_12m", "context", "state context (enrollment / policy)", "Log change of total enrollment over 12 months (state)", "ln(total(t-2) / total(t-14))", [PI], LOC_E, "Discarded", R_ENR, "", LE)
F("child_chg_12m", "context", "state context (enrollment / policy)", "Log change of child enrollment over 12 months (state)", "ln(child(t-2) / child(t-14))", [PI], LOC_E, "Discarded", R_ENR, "", LE)
F("enr_vs_max12", "context", "state context (enrollment / policy)", "Enrollment vs. its 12-month maximum (unwinding drawdown)", "total(t-2) / max(total, t-13..t-2)",
  [PI], LOC_E, "Discarded", R_ENR, "", LE)
F("apps_ratio_3_12", "context", "state context (enrollment / policy)", "New applications, last 3 vs. 12 months (state)", "mean(apps, 3m) / mean(apps, 12m), lagged 2m",
  [PI], LOC_E, "Discarded", R_ENR, "", LE)

LOC_MC = "notebooks/06_features_state_context.ipynb cells 3, 6 (columns of context_state_month.parquet, removed from the registry)"
R_MC = "Empty in the test period: all AII monthly managed-care files end 2022-12."
F("mc_comp_enrolled", "context_removed", "state context (enrollment / policy)", "Comprehensive managed-care enrollment (state)", "CountEnrolled, comprehensive MC, lagged 2m",
  [MC], LOC_MC, "Discarded", R_MC, "", OK_LAG)
F("mc_comp_chg_3m", "context_removed", "state context (enrollment / policy)", "3-month log change of comprehensive MC enrollment", "ln((comp+1)/(comp(t-3)+1)), lagged 2m",
  [MC], LOC_MC, "Discarded", R_MC, "", OK_LAG)
F("mc_comp_chg_12m", "context_removed", "state context (enrollment / policy)", "12-month log change of comprehensive MC enrollment", "ln((comp+1)/(comp(t-12)+1)), lagged 2m",
  [MC], LOC_MC, "Discarded", R_MC, "", OK_LAG)
F("mc_pccm_chg_3m", "context_removed", "state context (enrollment / policy)", "3-month log change of PCCM enrollment", "ln((pccm+1)/(pccm(t-3)+1)), lagged 2m",
  [MC], LOC_MC, "Discarded", R_MC, "", OK_LAG)
F("mc_mltss_chg_3m", "context_removed", "state context (enrollment / policy)", "3-month log change of MLTSS enrollment", "ln((mltss+1)/(mltss(t-3)+1)), lagged 2m",
  [MC], LOC_MC, "Discarded", R_MC, "", OK_LAG)
F("mc_dq_comp", "context_removed", "data quality", "CMS data-usability flag of the comprehensive MC count", "dunusable flag, lagged 2m",
  [MC], LOC_MC, "Discarded", R_MC, "", OK_LAG, dtype="cat")
LOC_DQ = "notebooks/06_features_state_context.ipynb cells 4, 6 (columns of context_state_month.parquet, removed from the registry)"
R_DQ = "No univariate signal (decline rate 5.0% vs 4.7%)."
LDQ = OK_LAG + "; flag construction of the source file unknown (z-scores may be normalised over the full period = look-ahead)"
F("dq_share_flag", "context_removed", "data quality", "Share of the state's counties with any T-MSIS data-quality flag", "mean(dq_flag > 0) over counties, lagged 2m",
  [DQ], LOC_DQ, "Discarded", R_DQ,
  "Useful as a label-noise diagnostic instead: origins whose horizon has 10-25% flagged counties decline at 9.0% vs 4.5% (only 2% of rows).", LDQ)
F("dq_share_claims_jump", "context_removed", "data quality", "Share of counties with a claims-jump flag", "mean(dq_claims_jump), lagged 2m", [DQ], LOC_DQ, "Discarded", R_DQ, "", LDQ)
F("dq_share_paid_jump", "context_removed", "data quality", "Share of counties with a paid-jump flag", "mean(dq_paid_jump), lagged 2m", [DQ], LOC_DQ, "Discarded", R_DQ, "", LDQ)

# =====================================================================================================================
# county (src/modeling.py:56) - notebook 07 cells 3, 4
# =====================================================================================================================
LOC_CO = f"notebooks/07_features_county.ipynb cells 3, 4; {MOD}:56"
R_CO = ("No signal: |Spearman| <= 0.014 (train); B+county vs B~county (same rows) test lift@10% 2.99/3.05/2.98 vs 2.95/3.07/2.95, "
        "PR-AUC XGB 0.1000 vs 0.1015 (p5).")
LCO = f"{SNAP} (2026 address); no county = mostly NPIs deactivated by 2026 -> rows dropped (county_ok)"
F("county_weight", "county", "data quality", "HUD ZIP->county weight of the assigned county (address certainty)", "weight of the top (practice-address) bridge row",
  [HUD, NPPES], LOC_CO, "Discarded", R_CO, "", LCO)
F("adi_natrank_median", "county", "state / county context", "Median national ADI rank of the county's block groups", "county_static_v2.adi_natrank_median",
  [CSTAT, HUD], LOC_CO, "Discarded", R_CO, "", LCO)
F("adi_iqr", "county", "state / county context", "Within-county spread of ADI ranks", "adi_natrank_p75 - adi_natrank_p25", [CSTAT, HUD], LOC_CO, "Discarded", R_CO, "", LCO)
F("svi_overall", "county", "state / county context", "CDC SVI overall percentile of the county", "RPL_THEMES", [CSTAT, HUD], LOC_CO, "Discarded", R_CO, "", LCO)
F("svi_t1", "county", "state / county context", "SVI theme 1 (socioeconomic status)", "RPL_THEME1", [CSTAT, HUD], LOC_CO, "Discarded", R_CO, "", LCO)
F("svi_t2", "county", "state / county context", "SVI theme 2 (household characteristics)", "RPL_THEME2", [CSTAT, HUD], LOC_CO, "Discarded", R_CO, "", LCO)
F("svi_t3", "county", "state / county context", "SVI theme 3 (minority status / language)", "RPL_THEME3", [CSTAT, HUD], LOC_CO, "Discarded", R_CO, "", LCO)
F("svi_t4", "county", "state / county context", "SVI theme 4 (housing / transportation)", "RPL_THEME4", [CSTAT, HUD], LOC_CO, "Discarded", R_CO, "", LCO)
F("county_npis", "county", "state / county context", "Number of NPIs located in the county (provider density proxy)", "count distinct NPI per county in the bridge",
  [HUD, NPPES], LOC_CO, "Discarded", R_CO, "", LCO)

# =====================================================================================================================
# dac (src/modeling.py:59) - feature-map family, not built in this repository
# =====================================================================================================================
F("age_est", "dac", "provider characteristics", "Estimated clinician age at t from the medical-school graduation year",
  "year(t) + (month(t)-1)/12 - grd_yr + 27.5", [DAC], f"feature map only (not in this repository); {MOD}:59", "Discarded",
  "No gain on the same rows: B+dac vs B~dac test PR-AUC XGB 0.081 vs 0.084, RF 0.082 vs 0.081, logit 0.087 vs 0.088 (p5); only 45-49% of rows matched "
  "(15% in the >1000 band).",
  "U-shaped: < 35 years highest (4.2-4.5%), 45-60 lowest (1.6-1.9%), 70+ ~2%; full-exit rate flat ~0.2-0.3% for 55-75, so retirement is not a "
  "visible driver (14_features_dac_p5).",
  f"{SNAP}; unmatched clinicians decline more (4.0% vs 2.2% train) = survivorship -> unmatched rows dropped (dac_ok)")

# =====================================================================================================================
# ctx: HRSA / FQHC / CRE county-month (src/modeling.py:63) - notebook 08
# =====================================================================================================================
LOC_X = f"notebooks/08_features_health_resources.ipynb cells 3, 4; {MOD}:63"
R_X = ("No gain: B+ctx vs B~county (same rows) test lift@10% 2.95/3.01/2.99 vs 2.96/3.07/2.95; |Spearman| <= 0.005 for HPSA/MUA/FQHC, ~0.01 for CRE (p5). "
       "First run invalid (all-zero columns from a CSV parsing bug), replaced.")
LX = ("Partly snapshot: designation/withdrawal dates are used as of t, but the HPSA score is today's score and designations withdrawn "
      "before the file date may be missing; county from the 2026 address")
F("hpsa_pc_score", "ctx", "safety net / shortage", "Highest primary-care HPSA score in the county at t", "max(score) of designations active at t", [HPSA, HUD], LOC_X, "Discarded", R_X,
  "Mean ~17.", LX)
F("hpsa_pc_n", "ctx", "safety net / shortage", "Number of active primary-care HPSA designations in the county", "count designations with d0 <= t < withdrawn", [HPSA, HUD], LOC_X,
  "Discarded", R_X, "Yearly mean jumps 80 -> 122 (2023) -> 98 (2024): designation data quality questionable.", LX)
F("hpsa_dh_score", "ctx", "safety net / shortage", "Highest dental HPSA score in the county", "max(score), dental", [HPSA, HUD], LOC_X, "Discarded", R_X, "", LX)
F("hpsa_dh_n", "ctx", "safety net / shortage", "Active dental HPSA designations in the county", "count, dental", [HPSA, HUD], LOC_X, "Discarded", R_X, "", LX)
F("hpsa_mh_score", "ctx", "safety net / shortage", "Highest mental-health HPSA score in the county", "max(score), mental health", [HPSA, HUD], LOC_X, "Discarded", R_X, "", LX)
F("hpsa_mh_n", "ctx", "safety net / shortage", "Active mental-health HPSA designations in the county", "count, mental health", [HPSA, HUD], LOC_X, "Discarded", R_X, "", LX)
F("mua_n", "ctx", "safety net / shortage", "Active MUA/P designations in the county", "count designations with d0 <= t < withdrawal", [MUA, HUD], LOC_X, "Discarded", R_X, "", LX)
F("mua_imu_min", "ctx", "safety net / shortage", "Lowest (= most underserved) IMU score in the county", "min(IMU score) of active MUA/P", [MUA, HUD], LOC_X, "Discarded", R_X, "", LX)
F("fqhc_sites", "ctx", "safety net / shortage", "FQHC / look-alike sites in scope in the county at t", "count sites with added-to-scope date <= t", [FQHC, HUD], LOC_X, "Discarded", R_X,
  "", LX + "; closed sites are not in the current site list")
F("fqhc_npi", "ctx", "safety net / shortage", "Clinician NPI is itself an FQHC site NPI", "provider_id in current FQHC site NPI list", [FQHC], LOC_X, "Discarded", R_X, "",
  SNAP, dtype="bin")
F("cre_pred3", "ctx", "state / county context", "Share of county population with 3+ community-resilience risk factors", "sum(PRED3_E) / sum(POPUNI) over tracts",
  [CRE, HUD], LOC_X, "Discarded", R_X, "", SNAP + " (single CRE vintage)")
F("cre_pred0", "ctx", "state / county context", "Share of county population with 0 risk factors", "sum(PRED0_E) / sum(POPUNI) over tracts", [CRE, HUD], LOC_X, "Discarded", R_X, "",
  SNAP + " (single CRE vintage)")

# =====================================================================================================================
# price / sprice (src/modeling.py:67, :70) - notebook 03 cells 7, 8
# =====================================================================================================================
LOC_PR = f"notebooks/03_features_history_group_code.ipynb cell 7; {MOD}:67"
R_PR = "No gain: B+price test lift@10% 2.86/2.97/2.98 vs B 2.92/3.04/2.94; |Spearman| <= 0.02 (p5)."
F("price_trend_w", "price", "price / reimbursement", "National paid per claim line of the own codes, last 3 vs 12 months (volume-weighted)",
  "sum_h wp_h * clip(p3_h / p12_h, 0.2, 5) / sum wp_h; paid rows >= 5e7 excluded", [SP], LOC_PR, "Discarded", R_PR)
F("price_yoy_w", "price", "price / reimbursement", "National price of the own codes vs. the same 3 months a year earlier", "sum wp_h * clip(p3_h / p3_h(t-12)) / sum wp_h",
  [SP], LOC_PR, "Discarded", R_PR)
F("price_trend_top", "price", "price / reimbursement", "National price trend of the main code (by paid)", "price trend of argmax_h wp_h", [SP], LOC_PR, "Discarded", R_PR)
F("price_fall_share", "price", "price / reimbursement", "Share of own paid volume in codes whose national price falls (< 0.95)", "sum wp_h [trend < 0.95] / sum wp_h",
  [SP], LOC_PR, "Discarded", R_PR, "Coverage 40%: " + NULL0.split(";")[0])
F("price_cover", "price", "data quality", "Share of own paid volume in codes with a national price trend", "sum wp_h [defined] / sum wp_h", [SP], LOC_PR, "Discarded", R_PR)
LOC_SP = f"notebooks/03_features_history_group_code.ipynb cell 8; {MOD}:70"
R_SP = "No gain: B+sprice test lift@10% 2.91/3.02/2.97 vs B 2.92/3.04/2.94; |Spearman| <= 0.013 (p5)."
LSP = "OK (prices up to t); state from the HUD bridge (2026) or main_state (full-period)"
F("sprice_trend_w", "sprice", "price / reimbursement", "As price_trend_w with state x code prices (national fallback if < 300 lines)", "see price_trend_w, state-level",
  [SP, HUD, ENRL], LOC_SP, "Discarded", R_SP, "", LSP)
F("sprice_yoy_w", "sprice", "price / reimbursement", "As price_yoy_w with state prices", "see price_yoy_w, state-level", [SP, HUD, ENRL], LOC_SP, "Discarded", R_SP, "", LSP)
F("sprice_trend_top", "sprice", "price / reimbursement", "State price trend of the main code", "see price_trend_top, state-level", [SP, HUD, ENRL], LOC_SP, "Discarded", R_SP, "", LSP)
F("sprice_fall_share", "sprice", "price / reimbursement", "Share of paid volume in codes whose state price falls", "see price_fall_share, state-level", [SP, HUD, ENRL], LOC_SP,
  "Discarded", R_SP, "Coverage 55%: " + NULL0.split(";")[0], LSP)
F("sprice_cover", "sprice", "data quality", "Share of paid volume with a (state or national) price trend", "see price_cover", [SP, HUD, ENRL], LOC_SP, "Discarded", R_SP, "", LSP)
F("sprice_state_share", "sprice", "data quality", "Share of priced volume that uses a state (not national) price", "sum wp_h [state cell >= 300 lines] / sum wp_h [defined]",
  [SP, HUD, ENRL], LOC_SP, "Discarded", R_SP, "", LSP)

# =====================================================================================================================
# Leakage diagnostics: built, deliberately never model inputs
# =====================================================================================================================
R_LEAK = "Never a model input: uses information after t (leakage). Kept only as a diagnostic."
F("revoked_in_horizon", "diagnostic", "leakage diagnostics", "Revocation effective in t+1..t+6", "t < first revocation <= t+6", [REV], NB01_PAN, "Discarded", R_LEAK,
  "Decline rate 33.5% when true, but only 194 rows / 0.05% of positives (06_eda_7_revocations_p20).", "LEAK: future window", dtype="bin")
F("covid_window", "diagnostic", "leakage diagnostics", "Origin whose t-11..t+6 window touches Mar-Jun 2020", "t between 2019-09 and 2021-05", ["calendar"], NB01_PAN, "Discarded",
  "Diagnostic only: constant False in val/test, so it cannot help out of sample; defined through the horizon.",
  "Feb-2020 origins: 12% decline rate; COVID-window origins ~1.1x over-represented among declines.", "Calendar flag defined through the horizon", dtype="bin")
F("nppes_ok", "diagnostic", "leakage diagnostics", "NPPES record has traits (not blank)", "entity_type IS NOT NULL", [NPPES], "notebooks/04_features_nppes.ipynb cell 5",
  "Discarded", R_LEAK + " Used only as a row filter.", "Blank records decline at 12.3% vs 5.0% (lift 2.5; 1.3% of train rows, 20% billing unit).",
  "LEAK: blank = NPI deactivated before Feb 2026", dtype="bin")
F("deact_in_horizon", "diagnostic", "leakage diagnostics", "NPI deactivated in t+1..t+6", "t < deact_date <= t+6", [NPPES_D], "notebooks/04_features_nppes.ipynb cell 6",
  "Discarded", R_LEAK, "Explains only 0.4% of positives (05_features_nppes_p20).", "LEAK: future window", dtype="bin")
F("county_ok", "diagnostic", "leakage diagnostics", "Clinician has a county in the HUD bridge", "county_fips IS NOT NULL", [HUD], "notebooks/07_features_county.ipynb cell 4",
  "Discarded", R_LEAK + " Used only as a row filter.", "No county: decline rate 4.2% vs 3.2% (train), 5.5% vs 2.9% (val); not in test.",
  "LEAK: missing county = deactivated by 2026", dtype="bin")
F("dac_ok", "diagnostic", "leakage diagnostics", "Clinician matched to DAC with a plausible graduation year", "1940 <= grd_yr <= 2024", [DAC],
  "feature map only (not in this repository)", "Discarded", R_LEAK + " Used only as a row filter.", "Unmatched: 4.0% vs 2.2% (train), 4.0% vs 3.0% (test).",
  "LEAK: survivorship of the 2026 DAC file", dtype="bin")
F("fut_dq_flag", "diagnostic", "leakage diagnostics", "Worst state share of flagged counties in t+1..t+6", "max(dq_share_flag) over t+1..t+6", [DQ],
  "notebooks/06_features_state_context.ipynb cell 7", "Discarded", R_LEAK + " Label-noise diagnostic.", "10-25% flagged: 9.0% vs 4.5% decline rate (train, 2% of rows).",
  "LEAK: future window")
F("fut_dq_claims_jump", "diagnostic", "leakage diagnostics", "Worst state share of claims-jump counties in t+1..t+6", "max(dq_share_claims_jump) over t+1..t+6", [DQ],
  "notebooks/06_features_state_context.ipynb cell 7", "Discarded", R_LEAK + " Label-noise diagnostic.", "", "LEAK: future window")


# =====================================================================================================================
# Non-feature columns (inventory completeness): intermediates, keys, targets, renamed columns
# =====================================================================================================================
OTHER_COLUMNS = [
    # name, where, role
    ("cl_hcpcs, cl_ndc, paid_total, patients_hcpcs, benef_ndc, patients_total, n_hcpcs, n_billing, n_ndc", NB01_ACT, "monthly inputs of the window features"),
    ("cl_sum_12, cl_ndc_12, cl_lag_12, cl_slope_12, patients_mean_3, paid_mean_3, n_hcpcs_mean_3, last_zero_month", NB01_PAN, "intermediates of ratio features"),
    ("fut_mean, fut_end_mean, fut_n, ratio_fut_base, ratio_end_base", NB01_PAN, "target construction (future); ratio_fut_base only feeds vol_recall"),
    ("y, y_exit", NB01_PAN, "target / exit sub-target"),
    ("eligible, split, first_revocation", NB01_PAN, "row eligibility, chronological split, revocation date"),
    ("main_state", f"{NB01} cell 8 (ms CTE)", "join key (state with most enrolled days 2018-2024; uses the full period)"),
    ("nppes_found, deact_in_file, deactivated_by_2026, taxonomy_code_full, enum_date, zip5, practice_state", "notebooks/04_features_nppes.ipynb cells 5, 6",
     "NPPES keys / diagnostics (zip5 feeds nothing, county comes from the HUD bridge)"),
    ("county_fips", "notebooks/07_features_county.ipynb cell 4", "join key for notebook 08"),
    ("grd_yr, in_dac", "feature map only (not in this repository)", "input of age_est / diagnostic"),
    ("n_servicing_mean_12, top_servicing_share, top_servicing_share_12", "notebook 01 before the unit change", "renamed to n_billing_mean_12 / top_billing_share(_12)"),
    ("s_naive_recent, p_logistic (scores)", "notebook 10", "model scores, not features"),
]

# Sources reviewed, no feature built
SOURCES_NOT_BUILT = [
    ("KFF (expansion, spending, duals)", "preview only (not in the repository)", "Only undated state snapshots (expansion enrollment Mar 2025, FY2024 spending, duals 2020-23): no time-varying feature; static state flag redundant with `state`."),
    ("FCC BDC / Form 477 broadband", "preview only (not in the repository)", "Semiannual from 2022 (no training-period history); series break to Form 477: set aside."),
    ("HRSA AHRF (county workforce)", "preview only (not in the repository)", "Needs column selection; not built."),
    ("ADI block-group files (raw)", "-", "Used only via county_static_v2 aggregates (adi_natrank_median, adi_iqr)."),
    ("Medicaid provider spending NDC (drug-level)", NB01_ACT, "Used only as claim-line counts in cl_total / ndc_share_12; no drug-level features."),
]
