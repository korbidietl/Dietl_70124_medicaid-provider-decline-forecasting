"""Feature sets, external feature families and metrics shared by the model notebooks."""
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

TOP_K = [0.01, 0.05, 0.10, 0.20]    # share of providers we would flag

# Feature set A (original). Everything is known at origin month t.
NUM_A = ["cl_total", "cl_mean_3", "cl_mean_12", "cl_std_12", "active_12", "paid_mean_12", "n_hcpcs_mean_12",
         "n_billing_mean_12", "enrolled_months_12", "tenure_months", "trend_3_12", "cv_12", "yoy_ratio",
         "paid_per_claim_12", "ndc_share_12", "n_states_enrolled"]
# Feature set B = A + these extras (built in notebook 01)
NUM_B = ["cl_lag_1", "cl_lag_2", "cl_lag_3", "cl_min_12", "cl_max_12", "slope_rel_12", "drawdown_12", "min_to_mean_12",
         "months_since_zero", "patients_mean_12", "patients_trend_3_12", "paid_trend_3_12", "n_hcpcs_trend_3_12",
         "paid_per_patient_12", "claims_per_patient_12", "top_hcpcs_share", "hhi_hcpcs", "entropy_hcpcs",
         "top_billing_share", "hhi_hcpcs_12", "entropy_hcpcs_12", "top_billing_share_12",
         "market_trend_3_12", "state_trend_3_12", "trend_vs_state"]
BIN = ["enrl_medicaid", "enrl_chip", "revoked_by_t"]
CAT = ["prvdr_type", "enrl_status_cd", "state", "month_of_year"]


# External feature families. Each is built by its own notebook as a parquet file in data/processed and joined onto the model table here.
# Everything is known at origin month t. Keys of a spec:
#   num / cat   feature columns;  derived = columns computed from the model table's month and a stored column ({f} = table alias)
#   file        file stem (default features_<name>); suffix = False if the file does not depend on the sample (state-month tables)
#   on          join condition (default: provider_id); {f} = table alias, m = model table
#   ok          boolean column that is False when the family has no real values for a provider; such rows are dropped whenever the family
#               is used (EXTERNAL) or listed in RESTRICT. NPPES: a blank record means the NPI was deactivated by Feb 2026 = future information
#   needs       families whose row filter also applies when this family is used (peer features use the NPPES taxonomy)
EXTERNAL = {
    "nppes": {"num": ["npi_age_months", "n_taxonomies", "is_org", "is_sole_prop", "is_org_subpart"],
              "cat": ["taxonomy_4", "gender"],
              "derived": {"npi_age_months": "date_diff('month', {f}.enum_date, m.month)"},
              "ok": "nppes_ok"},
    "peer": {"num": ["peer_trend_tax", "peer_trend_tax_state", "peer_decline_share_tax", "peer_decline_share_tax_state",
                     "trend_vs_peer_tax", "state_decline_share", "state_yoy_median"],
             "cat": [],
             "on": "m.provider_id = {f}.provider_id AND m.month = {f}.month",
             "needs": ["nppes"]},
    # state-month enrollment / applications from the CMS performance-indicator file (2017-2026). The file also holds mc_* (managed care, ends 2022-12)
    # and dq_* (data-quality flags, no signal) columns: they are NOT used.
    # billing-NPI composition of each servicing NPI (notebook 09): churn, lost volume, shrinking billing NPIs; no NPPES needed
    "comp": {"num": ["n_bill_3", "n_bill_9", "bill_ratio", "bill_new_share", "bill_left_share", "bill_vol_left", "bill_vol_new",
                     "bill_vol_shrinking", "bill_top_trend", "top_bill_silent"],
             "cat": [],
             "on": "m.provider_id = {f}.provider_id AND m.month = {f}.month"},
    # notebook 03: longer own history (24 months, same season last year), the clinician's current billing group, national trend of the clinician's HCPCS codes
    "hist": {"num": ["cl_mean_24", "level_12_vs_prev12", "yoy_3", "trend_lag12", "trend_adj", "peak_gap_24"], "cat": [],
             "on": "m.provider_id = {f}.provider_id AND m.month = {f}.month"},
    "group": {"num": ["g_cl_mean_12", "g_trend", "g_trend_excl", "trend_vs_group", "g_unit_share", "g_n12", "g_left_share", "g_new_share",
                      "g_changed_6m"], "cat": [],
              "on": "m.provider_id = {f}.provider_id AND m.month = {f}.month"},
    "code": {"num": ["code_trend_w", "code_trend_top", "code_shrink_share", "code_cover", "trend_vs_code"], "cat": [],
             "on": "m.provider_id = {f}.provider_id AND m.month = {f}.month"},
    # notebook 07: county of the clinician (HUD bridge) with ADI / SVI and provider density. Static per clinician. No county = mostly NPIs deactivated by 2026 -> rows dropped (ok)
    "county": {"num": ["county_weight", "adi_natrank_median", "adi_iqr", "svi_overall", "svi_t1", "svi_t2", "svi_t3", "svi_t4", "county_npis"],
               "cat": [], "ok": "county_ok"},
    # feature-map family (table not built in this repository; not used by the models): clinician age from the CMS DAC graduation year (+27.5 = assumed age at graduation); no plausible year = dropped (survivorship: retired clinicians may be missing from the 2026 snapshot)
    "dac": {"num": ["age_est"], "cat": [],
            "derived": {"age_est": "year(m.month) + (month(m.month) - 1) / 12.0 - {f}.grd_yr + 27.5"},
            "ok": "dac_ok"},
    # notebook 08: county-month context (HRSA shortage areas, MUA/P, FQHC sites, CRE); the county row filter of family "county" applies (needs)
    "ctx": {"num": ["hpsa_pc_score", "hpsa_pc_n", "hpsa_dh_score", "hpsa_dh_n", "hpsa_mh_score", "hpsa_mh_n", "mua_n", "mua_imu_min",
                    "fqhc_sites", "fqhc_npi", "cre_pred3", "cre_pred0"], "cat": [],
            "on": "m.provider_id = {f}.provider_id AND m.month = {f}.month", "needs": ["county"]},
    # notebook 03: national paid per claim line of the clinician's HCPCS codes over time (price pattern)
    "price": {"num": ["price_trend_w", "price_yoy_w", "price_trend_top", "price_fall_share", "price_cover"], "cat": [],
              "on": "m.provider_id = {f}.provider_id AND m.month = {f}.month"},
    # same with state-specific prices (state x code x month, national fallback)
    "sprice": {"num": ["sprice_trend_w", "sprice_yoy_w", "sprice_trend_top", "sprice_fall_share", "sprice_cover", "sprice_state_share"], "cat": [],
               "on": "m.provider_id = {f}.provider_id AND m.month = {f}.month"},
    "context": {"num": ["enr_chg_3m", "enr_chg_12m", "child_chg_12m", "enr_vs_max12", "apps_ratio_3_12"],
                "cat": [],
                "file": "context_state_month", "suffix": False,
                "on": "COALESCE(m.main_state, m.state) = {f}.state AND m.month = {f}.month"},
}
BASE_COLS = ("provider_id", "month", "split", "y", "ratio_fut_base")      # ratio_fut_base only feeds the volume-weighted metrics


# Feature sets: A = basic, B = A + own-history extras, C = B + the external blocks that raised PR-AUC (currently: peer trends).
SET_EXTERNAL = {"C": ["peer"]}


def resolve_external(feature_set, external=()):
    """External families implied by the feature set plus the explicitly requested ones."""
    return list(dict.fromkeys([*SET_EXTERNAL.get(feature_set, []), *external]))


def feature_lists(feature_set, external=()):
    """Return NUM, BIN, CAT, FEATURES for feature set "A", "B" or "C", plus optional external families."""
    num = NUM_A + (NUM_B if feature_set in ("B", "C") else [])
    cat = list(CAT)
    for name in resolve_external(feature_set, external):
        num = num + EXTERNAL[name]["num"]
        cat = cat + EXTERNAL[name]["cat"]
    return num, BIN, cat, num + BIN + cat


def fs_tag(feature_set, external=(), restrict=()):
    """Name used in output files: 'A', 'B', 'C', 'A_nppes' (features used), 'A_rnppes' (same rows as A_nppes, features not used)."""
    ext = [e for e in external if e not in SET_EXTERNAL.get(feature_set, [])]
    return "_".join([feature_set, *ext, *[f"r{r}" for r in restrict if r not in ext]])


def read_model_table(model_path, features, suffix, external=(), restrict=(), base=BASE_COLS):
    """Read base columns + features from the model table; external columns are joined on their keys.
    Rows without real values in an external family (its "ok" column is False) are dropped for every family in external + restrict (+ needs)."""
    from src.paths import PROCESSED
    import duckdb
    fams = list(dict.fromkeys([*external, *restrict, *[n for e in external for n in EXTERNAL[e].get("needs", [])]]))
    model_cols = set(duckdb.sql(f"DESCRIBE SELECT * FROM read_parquet('{model_path}')").df().column_name)
    alias, derived, joins, where = {}, {}, [], []      # column -> table alias, column -> SQL expression
    for i, name in enumerate(fams):
        spec, a = EXTERNAL[name], f"f{i}"
        if name in external:
            alias.update({c: a for c in spec["num"] + spec["cat"]})
            derived.update({c: e.replace("{f}", a) for c, e in spec.get("derived", {}).items()})
        sfx = suffix if spec.get("suffix", True) else ""
        path = PROCESSED / f"{spec.get('file', 'features_' + name)}{sfx}.parquet"
        on = spec.get("on", "m.provider_id = {f}.provider_id").replace("{f}", a)
        if "main_state" not in model_cols:                 # model table from before the main_state fix in notebook 01
            on = on.replace("COALESCE(m.main_state, m.state)", "m.state")
        joins.append(f"LEFT JOIN read_parquet('{path}') {a} ON {on}")
        if spec.get("ok"):
            where.append(f"COALESCE({a}.{spec['ok']}, FALSE)")
    sel = [f"m.{c}" for c in base]
    for c in features:
        if c in derived:
            sel.append(f"{derived[c]} AS {c}")
        elif c in alias:
            sel.append(f"{alias[c]}.{c}")
        else:
            sel.append(f"m.{c}")
    sql = f"SELECT {', '.join(sel)} FROM read_parquet('{model_path}') m {' '.join(joins)}"
    if where:
        sql += " WHERE " + " AND ".join(where)
    return duckdb.sql(sql).df()


def lost_volume(d):
    """Claim lines per month lost between baseline and horizon (0 if no loss). Needs cl_mean_12 and ratio_fut_base."""
    return (d["cl_mean_12"] * (1 - d["ratio_fut_base"])).clip(lower=0).fillna(0).values


def evaluate(d, score, name, split):
    """One row of metrics for a risk score (higher = riskier).
    vol_recall@k = share of the *lost claim volume* of all declines that sits in the flagged top k (large providers weigh more)."""
    y = d["y"].values
    order = np.argsort(-score)                   # riskiest first
    row = {"model": name, "split": split, "n": len(y), "prevalence": y.mean(),
           "PR_AUC": average_precision_score(y, score), "ROC_AUC": roc_auc_score(y, score)}
    w = lost_volume(d) * y if {"cl_mean_12", "ratio_fut_base"} <= set(d.columns) else None
    for k in TOP_K:
        top = y[order][: int(len(y) * k)]
        row[f"recall@{k:.0%}"] = top.sum() / y.sum()
        row[f"precision@{k:.0%}"] = top.mean()
        if w is not None:
            row[f"vol_recall@{k:.0%}"] = w[order][: int(len(y) * k)].sum() / w.sum()
    row["lift@10%"] = row["precision@10%"] / row["prevalence"]
    return row


SIZE_BANDS = [0, 50, 200, 1000, np.inf]            # baseline claim lines per month
SIZE_LABELS = ["<50", "50-200", "200-1000", ">1000"]


def by_size_band(d, scores):
    """Within-band ranking quality: a large provider is only compared with other large providers.
    scores = {model name: score array aligned with d}. Columns: share of rows / of lost volume / of declines, prevalence, PR-AUC, recall@10% inside the band."""
    band = pd.cut(d["cl_mean_12"].values, SIZE_BANDS, labels=SIZE_LABELS, right=False)
    lost = lost_volume(d) * d["y"].values
    rows = []
    for b in SIZE_LABELS:
        m = np.asarray(band == b)
        if m.sum() < 50 or d["y"].values[m].sum() < 5:
            continue
        for name, s in scores.items():
            s = np.asarray(s)[m]
            yb = d["y"].values[m]
            top = yb[np.argsort(-s)][: int(m.sum() * 0.10)]
            rows.append({"band (claim lines/month)": b, "model": name, "share_rows": m.mean(), "share_declines": yb.sum() / d["y"].sum(),
                         "share_lost_volume": lost[m].sum() / lost.sum(), "prevalence": yb.mean(),
                         "PR_AUC": average_precision_score(yb, s), "recall@10%_in_band": top.sum() / yb.sum()})
    return pd.DataFrame(rows)
