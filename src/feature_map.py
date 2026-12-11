"""Shared data loading and design matrices of the tree and logistic models: all catalogued feature families joined to the model table
(load_table), feature lists per family (family_features, run_features), one-hot design matrix with train levels (Design), chronological
split (splits). "Analysis rows" = rows with a valid NPPES record and a county (nppes_ok AND county_ok).
"""
import duckdb
import numpy as np
import pandas as pd

from src.modeling import BIN, CAT, EXTERNAL, NUM_A, NUM_B
from src.paths import PROCESSED

ANALYSIS_FILTER = ["nppes_ok", "county_ok"]
CONTEXT_REMOVED = ["mc_comp_enrolled", "mc_comp_chg_3m", "mc_comp_chg_12m", "mc_pccm_chg_3m", "mc_mltss_chg_3m", "mc_dq_comp",
                   "dq_share_flag", "dq_share_claims_jump", "dq_share_paid_jump"]
DIAG_FROM_MODEL = ["revoked_in_horizon", "covid_window"]


# ---------------------------------------------------------------------------------------------------------------------
# feature lists
# ---------------------------------------------------------------------------------------------------------------------
def family_features():
    """family -> (num, cat). A holds NUM_A + BIN (numeric) and CAT; B holds NUM_B."""
    fam = {"A": (NUM_A + BIN, list(CAT)), "B": (list(NUM_B), [])}
    for name, spec in EXTERNAL.items():
        fam[name] = (list(spec["num"]), list(spec["cat"]))
    return fam


def run_features(families):
    num, cat = [], []
    fam = family_features()
    for f in families:
        num += fam[f][0]
        cat += fam[f][1]
    return num, cat


# ---------------------------------------------------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------------------------------------------------
def load_table(model_path, suffix, log=print):
    """All catalogued feature columns + ok flags, unfiltered (left joins), train/val/test rows only."""
    con = duckdb.connect()
    model_cols = set(con.execute(f"DESCRIBE SELECT * FROM read_parquet('{model_path}')").df().column_name)
    sel = ["m.provider_id", "m.month", "m.split", "m.y", "m.ratio_fut_base"]
    sel += [f"m.{c}" for c in NUM_A + NUM_B + BIN + CAT]
    sel += [f"m.{c}" for c in DIAG_FROM_MODEL if c in model_cols]
    joins, missing_families = [], []
    for i, (name, spec) in enumerate(EXTERNAL.items()):
        a = f"f{i}"
        sfx = suffix if spec.get("suffix", True) else ""
        path = PROCESSED / f"{spec.get('file', 'features_' + name)}{sfx}.parquet"
        if not path.exists():
            missing_families.append(name)
            log(f"WARNING: {path.name} missing -> family '{name}' gets n/a")
            continue
        fcols = set(con.execute(f"DESCRIBE SELECT * FROM read_parquet('{path}')").df().column_name)
        on = spec.get("on", "m.provider_id = {f}.provider_id").replace("{f}", a)
        if "main_state" not in model_cols:
            on = on.replace("COALESCE(m.main_state, m.state)", "m.state")
        joins.append(f"LEFT JOIN read_parquet('{path}') {a} ON {on}")
        derived = {c: e.replace("{f}", a) for c, e in spec.get("derived", {}).items()}
        for c in spec["num"] + spec["cat"]:
            sel.append(f"{derived[c]} AS {c}" if c in derived else (f"{a}.{c}" if c in fcols else f"NULL AS {c}"))
        if spec.get("ok"):
            sel.append(f"COALESCE({a}.{spec['ok']}, FALSE) AS {spec['ok']}")
        if name == "context":
            sel += [f"{a}.{c}" if c in fcols else f"NULL AS {c}" for c in CONTEXT_REMOVED]
    sql = f"SELECT {', '.join(sel)} FROM read_parquet('{model_path}') m {' '.join(joins)} WHERE m.split IN ('train', 'val', 'test')"
    df = con.execute(sql).df()
    for ok in ["nppes_ok", "county_ok", "dac_ok"]:
        if ok not in df:
            df[ok] = False
    fam = family_features()
    cats = [c for f in fam.values() for c in f[1]] + ["mc_dq_comp"]
    for c in df.columns:
        if df[c].dtype == bool:
            df[c] = df[c].astype("int8")
    nums = [c for f in fam.values() for c in f[0]] + [c for c in CONTEXT_REMOVED if c != "mc_dq_comp"] + DIAG_FROM_MODEL
    for c in nums:
        if c in df:
            df[c] = pd.to_numeric(df[c], errors="coerce").astype("float32")      # DuckDB HUGEINT / DECIMAL / NULL columns -> float
    cats = [c for c in cats if c in df]
    raw_missing = pd.DataFrame({c + "__raw_missing": df[c].isna() for c in cats}, index=df.index)
    df = pd.concat([df, raw_missing], axis=1)          # one concat instead of many inserts (avoids pandas fragmentation warnings)
    for c in cats:
        df[c] = df[c].astype("string").fillna("missing").astype(str)
    df["analysis"] = df[ANALYSIS_FILTER].all(axis=1)
    return df, missing_families


def splits(frame):
    return tuple(frame[frame.split == s] for s in ("train", "val", "test"))


# ---------------------------------------------------------------------------------------------------------------------
# design matrices
# ---------------------------------------------------------------------------------------------------------------------
class Design:
    """Numeric columns as is (NaN kept for XGBoost), categories one-hot with train levels. idx: feature -> matrix columns."""

    def __init__(self, train, num, cat):
        self.num, self.cat = num, cat
        self.levels = {c: sorted(train[c].unique()) for c in cat}
        self.idx, j = {}, 0
        for c in num:
            self.idx[c] = [j]
            j += 1
        for c in cat:
            self.idx[c] = list(range(j, j + len(self.levels[c])))
            j += len(self.levels[c])
        self.width = j

    def transform(self, d):
        X = np.zeros((len(d), self.width), dtype=np.float32)
        X[:, :len(self.num)] = d[self.num].to_numpy(dtype=np.float32, na_value=np.nan)
        for c in self.cat:
            codes = pd.Categorical(d[c], categories=self.levels[c]).codes.astype(np.int64)   # codes are int8 for < 128 levels -> offset overflows
            rows = np.flatnonzero(codes >= 0)
            X[rows, self.idx[c][0] + codes[rows]] = 1.0
        return X

    def cols(self, features):
        return [j for f in features for j in self.idx[f]]


def tree_frame(d):
    """month_of_year numeric for trees."""
    return d.assign(month_num=pd.to_numeric(d["month_of_year"], errors="coerce"))


def tree_lists(num, cat):
    return num + (["month_num"] if "month_of_year" in cat else []), [c for c in cat if c != "month_of_year"]


def signed_log(x):
    return np.sign(x) * np.log1p(np.abs(x))
