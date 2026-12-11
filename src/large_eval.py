"""Evaluation of the large-sample run from the stored scores (notebook 35); nothing is refitted.

Models (test rows, scores of src/large_model.py): naive rule (-trend_3_12), elastic-net logistic regression, original XGBoost, tuned XGBoost and tuned XGBoost + external
families (both as the mean score of the available seeds; every single seed is reported in the seed table).
Evaluation sets: all test rows and first-origin rows (previous consecutive ELIGIBLE origin of the clinician is not positive; computed from model_table_any; evaluation-only,
uses the label of t-1; same definition as notebook 25).
Metrics: PR-AUC (point estimate = sklearn average precision; PR-AUC / prevalence), lift@10%, recall@10%, share of lost claim volume in the top 10%, F1 and balanced accuracy at
the thresholds that are optimal on the FULL validation set (applied unchanged to test), flagged share.
Uncertainty: clinician-cluster bootstrap, B resamples, identical resamples for every model (paired differences). Implemented with per-clinician multiplicity weights on the
once-sorted scores (no re-sorting, no index arrays), so 1.4 million test rows x 200 resamples stay cheap. Ties in the scores are ignored in the weighted AP of the bootstrap
(negligible); the point estimate uses sklearn.
Also: by baseline size band (lift@10%), validation vs test, per seed, and `tree_curve`: validation PR-AUC by number of trees (does the tuned model still improve at the cap of 3,000
trees?).
"""
import time

import duckdb
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from src.eval_report import thresholds
from src.large_model import load_scores
from src.paths import INTERIM, PROCESSED

BANDS = ["50-100", "100-500", "500-1000", "> 1000"]
SEEDS = (42, 43, 44)
NAIVE = "naive rule (-trend_3_12)"
LOGIT = "elastic-net logistic regression"
ORIG = "original XGBoost"
TUNED = "tuned XGBoost (mean of seeds)"
EXT = "tuned XGBoost + external (mean of seeds)"
MODELS = [NAIVE, LOGIT, ORIG, TUNED, EXT]
METRICS = ["PR-AUC", "lift@10%", "recall@10%", "lost volume in top 10%", "F1", "balanced accuracy", "flagged share (F1 thr)", "flagged share (BA thr)"]


def side_info(pct, df):
    """trend_3_12 (for the naive rule) and `prev_pos` (previous consecutive eligible origin positive) from model_table_any."""
    path = PROCESSED / f"model_table_any_p{pct}.parquet"
    con = duckdb.connect()
    con.execute(f"SET temp_directory='{INTERIM / 'duckdb_tmp'}'")
    con.execute("SET memory_limit='6GB'")
    con.execute("SET threads=4")
    keys = df[["provider_id", "month"]].copy()
    con.register("k", keys)
    q = (f"WITH a AS (SELECT provider_id, month, trend_3_12, LAG(y) OVER w AS y_prev, LAG(month) OVER w AS m_prev FROM read_parquet('{path}') "
         f"WINDOW w AS (PARTITION BY provider_id ORDER BY month)) "
         f"SELECT k.provider_id, k.month, a.trend_3_12 AS trend, COALESCE(a.y_prev = 1 AND date_diff('month', a.m_prev, k.month) = 1, FALSE) AS prev_pos "
         f"FROM k LEFT JOIN a ON a.provider_id = k.provider_id AND a.month = k.month")
    res = con.execute(q).df()
    con.close()
    out = df.merge(res, on=["provider_id", "month"], how="left")
    if len(out) != len(df):
        raise RuntimeError("side-info join changed the number of rows")
    return out


def assemble(pct):
    sc = load_scores(pct)
    out = {}
    for split, df in sc.items():
        df = side_info(pct, df)
        for name, key in ((TUNED, "tuned_ref"), (EXT, "tuned_ext")):
            cols = [f"{key}__s{s}" for s in SEEDS if f"{key}__s{s}" in df]
            df[name] = df[cols].mean(axis=1)
        df[LOGIT], df[ORIG] = df["enet_ref__s42"], df["orig_ref__s42"]
        df[NAIVE] = np.nan_to_num(-df.trend.values.astype(float), nan=0.0)
        df["lost"] = (df.cl_mean_12.astype(float) * (1 - df.ratio_fut_base.astype(float))).clip(lower=0).fillna(0).values * df.y.values
        out[split] = df
    return out


def wstats(ws, ys, lvs, pf1, pba):
    cw = np.cumsum(ws, dtype=np.float64)
    W = cw[-1]
    ctp = np.cumsum(ws * ys, dtype=np.float64)
    P = ctp[-1]
    ap = float((ctp / cw * ws * ys).sum() / P)
    k = min(int(np.searchsorted(cw, 0.10 * W)), len(cw) - 1)
    lift, rec = (ctp[k] / cw[k]) / (P / W), ctp[k] / P
    lv_tot = float((ws * lvs).sum())
    vol = float(np.cumsum(ws * lvs)[k] / lv_tot) if lv_tot > 0 else np.nan
    res = [ap, float(lift), float(rec), vol]
    ba_f1 = []
    for pred in (pf1, pba):
        tp, fn = (ws * ys * pred).sum(), (ws * ys * (1 - pred)).sum()
        fp, tn = (ws * (1 - ys) * pred).sum(), (ws * (1 - ys) * (1 - pred)).sum()
        ba_f1.append((2 * tp / max(2 * tp + fp + fn, 1e-12), 0.5 * (tp / max(tp + fn, 1e-12) + tn / max(tn + fp, 1e-12)), (tp + fp) / W))
    res += [float(ba_f1[0][0]), float(ba_f1[1][1]), float(ba_f1[0][2]), float(ba_f1[1][2])]
    return np.array(res)


class Resamples:
    def __init__(self, n_clin, B, seed):
        rng = np.random.default_rng(seed)
        self.counts = [np.bincount(rng.integers(0, n_clin, n_clin), minlength=n_clin).astype(np.float64) for _ in range(B)]


def evaluate(df, score_cols, thr, rs, codes, label, log=print):
    """Point estimates and bootstrap draws for every model on the rows of df. Returns (table, draws {model: array(B, 8)})."""
    y = df.y.values.astype(np.float64)
    lv = df.lost.values.astype(np.float64)
    rows, draws = [], {}
    prev = y.mean()
    for m in score_cols:
        t0 = time.time()
        s = df[m].values.astype(np.float64)
        order = np.argsort(-s, kind="mergesort")
        ys, lvs, cs = y[order], lv[order], codes[order]
        pf1, pba = (s >= thr[m][0])[order].astype(np.float64), (s >= thr[m][1])[order].astype(np.float64)
        point = wstats(np.ones(len(ys)), ys, lvs, pf1, pba)
        point[0] = average_precision_score(y, s)
        D = np.array([wstats(c[cs], ys, lvs, pf1, pba) for c in rs.counts])
        draws[m] = D
        lo, hi = np.nanpercentile(D, 2.5, axis=0), np.nanpercentile(D, 97.5, axis=0)
        r = {"model": m, "rows": len(y), "positives": int(y.sum()), "prevalence": prev}
        for j, name in enumerate(METRICS):
            r[name], r[name + " lo"], r[name + " hi"] = point[j], lo[j], hi[j]
        r["PR-AUC / prevalence"] = point[0] / prev
        rows.append(r)
        log(f"{label} | {m}: PR-AUC {point[0]:.4f} lift {point[1]:.2f} ({time.time() - t0:.0f}s)")
    return pd.DataFrame(rows).set_index("model"), draws


def paired(draws, table, pairs, metrics=("PR-AUC", "lift@10%", "F1", "balanced accuracy", "lost volume in top 10%")):
    rows = []
    for a, b in pairs:
        for met in metrics:
            j = METRICS.index(met)
            d = draws[a][:, j] - draws[b][:, j]
            lo, hi = np.nanpercentile(d, [2.5, 97.5])
            rows.append({"A": a, "B": b, "metric": met, "A - B": table.loc[a, met] - table.loc[b, met], "lo": lo, "hi": hi, "interval": "excludes 0" if (lo > 0 or hi < 0) else "includes 0"})
    return pd.DataFrame(rows)


def run_eval(pct, n_boot=200, seed=42, log=print):
    data = assemble(pct)
    val, test = data["val"], data["test"]
    log(f"val {len(val):,} rows / test {len(test):,} rows; clinicians in test: {test.provider_id.nunique():,}")
    thr = {m: thresholds(val.y.values.astype(int), val[m].values.astype(float)) for m in MODELS}
    codes_all = pd.factorize(test.provider_id)[0]
    rs = Resamples(int(codes_all.max()) + 1, n_boot, seed)
    out = {}
    pairs = [(TUNED, LOGIT), (TUNED, ORIG), (EXT, TUNED), (EXT, ORIG), (TUNED, NAIVE), (ORIG, LOGIT)]
    for name, mask in (("all test rows", np.ones(len(test), bool)), ("first-origin rows", ~test.prev_pos.values.astype(bool))):
        t = test[mask].reset_index(drop=True)
        table, draws = evaluate(t, MODELS, thr, rs, codes_all[mask], name, log)
        out[f"headline: {name}"] = table
        out[f"paired: {name}"] = paired(draws, table, pairs)
    # by size band (all test rows), three models
    band = pd.cut(test.cl_mean_12.astype(float), [50, 100, 500, 1000, np.inf], labels=BANDS, right=False).astype(str)
    rows = []
    for b in BANDS:
        mask = (band == b).values
        t = test[mask].reset_index(drop=True)
        table, _ = evaluate(t, [NAIVE, TUNED, EXT], thr, rs, codes_all[mask], f"size {b}", lambda *_: None)
        for m in table.index:
            rows.append({"band": b, "model": m, "rows": int(table.loc[m, "rows"]), "positives": int(table.loc[m, "positives"]), "prevalence": table.loc[m, "prevalence"],
                         "PR-AUC / prevalence": table.loc[m, "PR-AUC / prevalence"], "lift@10%": table.loc[m, "lift@10%"], "lift lo": table.loc[m, "lift@10% lo"], "lift hi": table.loc[m, "lift@10% hi"]})
    out["by size band (test)"] = pd.DataFrame(rows)
    # validation vs test, point estimates (no intervals)
    vt = []
    for split, d in (("validation", val), ("test", test)):
        y = d.y.values.astype(int)
        for m in MODELS:
            s = d[m].values.astype(float)
            k = int(len(y) * 0.10)
            vt.append({"split": split, "model": m, "prevalence": y.mean(), "PR-AUC": average_precision_score(y, s), "PR-AUC / prevalence": average_precision_score(y, s) / y.mean(),
                       "lift@10%": y[np.argsort(-s, kind="mergesort")[:k]].mean() / y.mean()})
    out["validation vs test"] = pd.DataFrame(vt)
    # every seed (point estimates)
    sd = []
    for key in ("tuned_ref", "tuned_ext"):
        for s_ in SEEDS:
            c = f"{key}__s{s_}"
            if c in test:
                for split, d in (("validation", val), ("test", test)):
                    y, s = d.y.values.astype(int), d[c].values.astype(float)
                    sd.append({"model": key, "seed": s_, "split": split, "PR-AUC": average_precision_score(y, s),
                               "lift@10%": y[np.argsort(-s, kind="mergesort")[:int(len(y) * 0.10)]].mean() / y.mean()})
    out["per seed"] = pd.DataFrame(sd)
    out["thresholds (validation)"] = pd.DataFrame({m: {"F1-optimal threshold": thr[m][0], "BA-optimal threshold": thr[m][1]} for m in MODELS}).T
    return out


def tree_curve(pct, built=None, models=("tuned_ref", "tuned_ext"), seed=42, grid=(250, 500, 1000, 1500, 2000, 2500, 3000), n_rows=400_000, duck_mem="4GB", log=print):
    """Validation PR-AUC / lift@10% by number of trees on a random subset of the validation rows (the tuned models used up to the cap of 3,000 trees)."""
    import xgboost as xgb

    from src import feature_map as fmap
    from src import featuresets as fs
    from src.large_model import Source, get_levels, make_design
    built = built or pct
    fams_all = fs.REF + fs.EXT5
    num_all, cat_all = fmap.run_features(["A", "B"] + fams_all)
    tnum, tcat = fmap.tree_lists(num_all, cat_all)
    src = Source(built, fams_all, duck_mem, num_all, cat_all)
    D = make_design(get_levels(src, pct, tcat, 400_000), tnum, tcat)
    n_ref, c_ref = fmap.tree_lists(*fmap.run_features(["A", "B"] + fs.REF))
    J_ref = D.cols(n_ref + c_ref)
    cache = PROCESSED / "45_large" / f"p{pct}"
    meta = pd.read_parquet(cache / "meta_val.parquet")
    X = np.load(cache / "X_val.npy", mmap_mode="r")
    rng = np.random.default_rng(0)
    idx = np.sort(rng.choice(len(meta), min(n_rows, len(meta)), replace=False))
    Xs, ys = np.asarray(X[idx]), meta.y.values[idx].astype(int)
    rows = []
    for m in models:
        bst = xgb.Booster()
        bst.load_model(str(cache / "models" / f"{m}__s{seed}.json"))
        total = bst.num_boosted_rounds()
        dm = xgb.DMatrix(Xs if m.endswith("ext") else Xs[:, J_ref])
        for k in [g for g in grid if g < total] + [total]:
            p = bst.predict(dm, iteration_range=(0, k))
            top = ys[np.argsort(-p, kind="mergesort")[:int(len(ys) * 0.10)]]
            rows.append({"model": m, "seed": seed, "trees": k, "trees trained": total, "val PR-AUC (subset)": average_precision_score(ys, p), "val lift@10% (subset)": top.mean() / ys.mean()})
            log(f"{m} s{seed}: {k} of {total} trees: PR-AUC {rows[-1]['val PR-AUC (subset)']:.4f}")
    return pd.DataFrame(rows)
