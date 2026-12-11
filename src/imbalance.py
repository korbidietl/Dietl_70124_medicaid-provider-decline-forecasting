"""Extreme-imbalance pipeline (notebook 11), following the cumulative framework of Villanueva-Garcia, Moral-Arce & Garcia Villalba
("A cumulative, pipeline-oriented framework for extreme imbalanced classification").

Steps: 0 protocol | 1 baselines (naive rule, elastic-net logistic) | 2 imbalance comparison (no weighting, class weights,
undersampling; isotonic calibration) | 3 Optuna tuning of the winner | 4 stacking (not run without approval) | 5 final evaluation.

Rules: one shared metric function for every model; selection only on validation (2022); test is never used for a choice.
Scores of every model are stored (data/processed/18_scores...) so that later steps / plots never need a refit.
Existing code (src/modeling.py, src/feature_map.py) is only imported, never changed.
"""
import json
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss, matthews_corrcoef, precision_recall_curve,
                             roc_auc_score)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from src.feature_map import Design, signed_log, tree_frame, tree_lists
from src.modeling import feature_lists, lost_volume, read_model_table

TOP_KS = (0.05, 0.10)
XGB_DEFAULT = dict(n_estimators=1000, learning_rate=0.05, max_depth=4, min_child_weight=5, subsample=0.8, colsample_bytree=0.8)  # default hyperparameters
LGB_DEFAULT = dict(n_estimators=1000, learning_rate=0.05, num_leaves=31, min_child_samples=100, subsample=0.8, subsample_freq=1,
                   colsample_bytree=0.8, reg_lambda=1.0)
EARLY_STOP = 50


# ---------------------------------------------------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------------------------------------------------
def load_data(model_path, suffix, feature_set, external):
    """Model table rows (train/val/test) with the chosen features. Numeric -> float32, categories -> text ('missing' = own level)."""
    num, bin_, cat, feats = feature_lists(feature_set, external)
    df = read_model_table(model_path, feats, suffix, list(external))
    df = df[df.split.isin(["train", "val", "test"])].reset_index(drop=True)
    num = num + bin_
    for c in num:
        df[c] = pd.to_numeric(df[c], errors="coerce").astype("float32")
    for c in cat:
        df[c] = df[c].astype("string").fillna("missing").astype(str)
    df["y"] = df["y"].astype(int)
    return df, num, cat


class TreeMatrices:
    """One design matrix for all tree models (NaN kept, categories one-hot, month_of_year numeric)."""

    def __init__(self, df, num, cat):
        t = tree_frame(df)
        tnum, tcat = tree_lists(num, cat)
        self.design = Design(t[t.split == "train"], tnum, tcat)
        self.features = tnum + tcat
        self.X = {s: self.design.transform(t[t.split == s]) for s in ("train", "val", "test")}
        self.y = {s: df.loc[df.split == s, "y"].values for s in ("train", "val", "test")}


# ---------------------------------------------------------------------------------------------------------------------
# metrics (ONE function for every model)
# ---------------------------------------------------------------------------------------------------------------------
def _top(y, p, k):
    order = np.lexsort((np.random.default_rng(0).random(len(y)), -p))       # random tie-break, fixed
    top = y[order[:int(len(y) * k)]]
    prec = top.mean()
    return prec, top.sum() / y.sum(), prec / y.mean()


def metrics(d, p, threshold=None, is_prob=True):
    """d: rows of one split (needs y, cl_mean_12, ratio_fut_base); p: score (higher = riskier)."""
    y, p = d["y"].values, np.asarray(p, dtype=float)
    out = {"n": len(y), "positives": int(y.sum()), "prevalence": y.mean(), "PR_AUC": average_precision_score(y, p),
           "ROC_AUC": roc_auc_score(y, p), "Brier": brier_score_loss(y, np.clip(p, 0, 1)) if is_prob else np.nan}
    for k in TOP_KS:
        prec, rec, lift = _top(y, p, k)
        out.update({f"precision@{k:.0%}": prec, f"recall@{k:.0%}": rec, f"lift@{k:.0%}": lift})
    w = lost_volume(d) * y
    order = np.argsort(-p)
    out["vol_recall@10%"] = w[order][:int(len(y) * 0.10)].sum() / w.sum()
    if threshold is not None:
        pred = (p >= threshold).astype(int)
        tp = (pred & y).sum()
        prec_t = tp / max(pred.sum(), 1)
        rec_t = tp / y.sum()
        out.update({"threshold": threshold, "flagged_share": pred.mean(), "precision@thr": prec_t, "recall@thr": rec_t,
                    "F1@thr": 2 * prec_t * rec_t / (prec_t + rec_t) if prec_t + rec_t > 0 else 0.0,
                    "MCC@thr": matthews_corrcoef(y, pred)})
    return out


def f1_threshold(y, p):
    """Threshold that maximises F1 on the given (validation) data."""
    prec, rec, thr = precision_recall_curve(y, p)
    f1 = 2 * prec[:-1] * rec[:-1] / np.clip(prec[:-1] + rec[:-1], 1e-12, None)
    return float(thr[int(np.nanargmax(f1))])


def topk_cutoff(p, k=0.10):
    return float(np.quantile(p, 1 - k))


class Bootstrap:
    """Clinician-cluster bootstrap (resample NPIs with all their months). Same resamples for every model -> paired differences."""

    def __init__(self, d, n_boot, seed):
        groups = pd.Series(np.arange(len(d))).groupby(d["provider_id"].values).indices
        rng = np.random.default_rng(seed)
        arrs = list(groups.values())
        self.idx = [np.concatenate([arrs[i] for i in rng.integers(0, len(arrs), len(arrs))]).astype(np.int32) for _ in range(n_boot)]
        self.y = d["y"].values

    def stats(self, p):
        p = np.asarray(p, dtype=float)
        ap = np.array([average_precision_score(self.y[i], p[i]) for i in self.idx])
        lift = np.array([_top(self.y[i], p[i], 0.10)[2] for i in self.idx])
        return ap, lift

    @staticmethod
    def ci(v):
        lo, hi = np.percentile(v, [2.5, 97.5])
        return float(lo), float(hi)


# ---------------------------------------------------------------------------------------------------------------------
# models
# ---------------------------------------------------------------------------------------------------------------------
def fit_tree(family, params, Xtr, ytr, Xva, yva, spw, seed):
    """XGBoost (hist) or LightGBM with early stopping on validation PR-AUC."""
    if family == "xgboost":
        from xgboost import XGBClassifier
        m = XGBClassifier(**{**XGB_DEFAULT, **params}, scale_pos_weight=spw, eval_metric="aucpr", early_stopping_rounds=EARLY_STOP,
                          tree_method="hist", n_jobs=-1, random_state=seed)
        m.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False)
        m.n_used_ = m.best_iteration + 1
    elif family == "lightgbm":
        import lightgbm as lgb
        m = lgb.LGBMClassifier(**{**LGB_DEFAULT, **params}, scale_pos_weight=spw, metric="average_precision", random_state=seed,
                               n_jobs=-1, verbose=-1)
        m.fit(Xtr, ytr, eval_set=[(Xva, yva)], callbacks=[lgb.early_stopping(EARLY_STOP, first_metric_only=True, verbose=False)])
        m.n_used_ = m.best_iteration_
    else:
        raise ValueError(family)
    return m


def predict(m, X):
    return m.predict_proba(X)[:, 1]


def undersample(y, ratio, seed):
    """Row indices: all positives + random negatives at ratio negatives per positive (training data only)."""
    rng = np.random.default_rng(seed)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    keep = rng.choice(neg, min(len(neg), int(ratio * len(pos))), replace=False)
    return np.sort(np.concatenate([pos, keep]))


def enet_prep(num, cat):
    """Logistic preprocessing (signed log, median imputation + indicator, standardisation; one-hot categories)."""
    return ColumnTransformer([
        ("num", make_pipeline(FunctionTransformer(signed_log, feature_names_out="one-to-one"),
                              SimpleImputer(strategy="median", add_indicator=True), StandardScaler()), num),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat)])


def fit_enet(Xtr, ytr, C, l1_ratio, max_iter, seed):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=ConvergenceWarning)
        warnings.simplefilter("ignore", category=FutureWarning)      # sklearn >= 1.8 deprecates `penalty`; behaviour unchanged
        m = LogisticRegression(penalty="elasticnet", solver="saga", C=C, l1_ratio=l1_ratio, max_iter=max_iter, tol=1e-3,
                               random_state=seed)
        m.fit(Xtr, ytr)
    return m


# ---------------------------------------------------------------------------------------------------------------------
# bookkeeping: scores + results table (persisted so steps can run separately)
# ---------------------------------------------------------------------------------------------------------------------
class Store:
    def __init__(self, out_dir, score_dir, df):
        self.out_dir, self.score_dir = out_dir, score_dir
        out_dir.mkdir(parents=True, exist_ok=True)
        score_dir.mkdir(parents=True, exist_ok=True)
        self.df = df
        self.path = out_dir / "results.csv"

    def save_scores(self, name, p_val, p_test):
        d = pd.concat([self.df.loc[self.df.split == "val", ["provider_id", "month", "split"]].assign(score=p_val),
                       self.df.loc[self.df.split == "test", ["provider_id", "month", "split"]].assign(score=p_test)])
        d.to_parquet(self.score_dir / f"{name}.parquet", index=False)

    def load_scores(self, name):
        s = pd.read_parquet(self.score_dir / f"{name}.parquet")
        out = {}
        for split in ("val", "test"):
            key = self.df.loc[self.df.split == split, ["provider_id", "month"]]
            out[split] = key.merge(s[s.split == split], on=["provider_id", "month"], how="left")["score"].values
        return out

    def has_scores(self, name):
        return (self.score_dir / f"{name}.parquet").exists()

    def results(self):
        return pd.read_csv(self.path) if self.path.exists() else pd.DataFrame()

    def write_rows(self, rows):
        new = pd.DataFrame(rows)
        old = self.results()
        if len(old):
            old = old[~old.model.isin(new.model.unique())]          # rerun of a model replaces its rows
        res = pd.concat([old, new], ignore_index=True).sort_values(["step", "model", "split"])
        res.to_csv(self.path, index=False)
        with pd.ExcelWriter(self.out_dir / "results.xlsx", engine="openpyxl") as xw:
            res.to_excel(xw, sheet_name="results", index=False)
        return res


def evaluate_model(store, boots, name, step, p_val, p_test, *, is_prob=True, threshold=None, info=None):
    """Metrics + bootstrap CIs on val and test for one model; threshold tuned on val (max F1) unless given."""
    df = store.df
    dv, dt = df[df.split == "val"], df[df.split == "test"]
    thr = f1_threshold(dv["y"].values, p_val) if threshold is None else threshold
    rows = []
    for split, d, p in (("val", dv, p_val), ("test", dt, p_test)):
        r = {"step": step, "model": name, "split": split, **metrics(d, p, thr, is_prob), "cutoff_top10_val": topk_cutoff(p_val)}
        ap, lift = boots[split].stats(p)
        r["PR_AUC_ci_low"], r["PR_AUC_ci_high"] = Bootstrap.ci(ap)
        r["lift@10%_ci_low"], r["lift@10%_ci_high"] = Bootstrap.ci(lift)
        r.update(info or {})
        rows.append(r)
    store.save_scores(name, p_val, p_test)
    return rows


def paired_gain(boot, p_new, p_ref):
    """Bootstrap 95% CI of PR-AUC and lift@10% differences (new - reference) on the same resamples."""
    a1, l1 = boot.stats(p_new)
    a0, l0 = boot.stats(p_ref)
    return Bootstrap.ci(a1 - a0), Bootstrap.ci(l1 - l0)


def reliability(y, p, n_bins=10):
    frac, mean_pred = calibration_curve(y, np.clip(p, 0, 1), n_bins=n_bins, strategy="quantile")
    return mean_pred, frac


class Timer:
    def __init__(self):
        self.t0 = time.time()

    def lap(self):
        t, self.t0 = time.time() - self.t0, time.time()
        return t

    def __call__(self, msg):
        print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def dumps(d):
    return json.dumps({k: (float(v) if isinstance(v, (np.floating, float)) else v) for k, v in d.items()})
