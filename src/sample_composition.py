"""Kept vs excluded rows when an NPPES record and a county are required (notebook 32).

The external feature families need an NPPES record (nppes_ok) and a county (county_ok); notebooks 22, 23 and 33 use only clinician-months where both exist
('kept'); the rest is 'excluded'.
This module compares kept and excluded rows: size of the exclusion, why rows drop out, decline rate, size of the clinicians, sector, state, and how a model that does NOT use
external features (tuned XGBoost of notebook 18) ranks the two groups. Also a check that the hash bucket of a clinician can be recomputed.
"""
import duckdb
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.metrics import average_precision_score

from src.eval_report import Boot
from src.sector_eda import sector_case

WANT = ["provider_id", "month", "split", "y", "y_exit", "cl_mean_12", "prvdr_type", "main_state"]


def load(model_path, nppes_path, county_path):
    cols = [c for c in WANT if c in pq.ParquetFile(model_path).schema.names]
    mt = pd.read_parquet(model_path, columns=cols)
    mt["month"] = pd.to_datetime(mt.month)
    mt = mt[mt.split.isin(["train", "val", "test"])]
    npp = pd.read_parquet(nppes_path, columns=["provider_id", "nppes_ok", "taxonomy_code_full"])
    cty = pd.read_parquet(county_path, columns=["provider_id", "county_ok"])
    d = mt.merge(npp, on="provider_id", how="left").merge(cty, on="provider_id", how="left")
    for c in ("nppes_ok", "county_ok"):
        d[c] = d[c].fillna(0).astype(bool)
    d["kept"] = d.nppes_ok & d.county_ok
    con = duckdb.connect()
    con.register("t", npp[["provider_id", "taxonomy_code_full"]])
    sec = con.execute(f"SELECT provider_id, {sector_case('taxonomy_code_full')} AS sector FROM t").df()
    d = d.merge(sec, on="provider_id", how="left")
    d["sector"] = d.sector.fillna("Unknown (no NPPES taxonomy)")
    d["y"] = d.y.astype(int)
    return d


def by_split(d):
    rows = []
    for sp in ("train", "val", "test"):
        n_sp = (d.split == sp).sum()
        for k, lab in ((True, "kept"), (False, "excluded")):
            x = d[(d.split == sp) & (d.kept == k)]
            rows.append({"split": sp, "group": lab, "rows": len(x), "share of split rows": len(x) / n_sp, "clinicians": x.provider_id.nunique(), "decline rate": x.y.mean(),
                         "full-stop rate (y_exit)": x.y_exit.mean() if "y_exit" in d else np.nan, "median baseline claim lines / month": x.cl_mean_12.median(),
                         "share with baseline > 1000": (x.cl_mean_12 > 1000).mean()})
    return pd.DataFrame(rows)


def reasons(d):
    ex = d[~d.kept]
    r = ex.assign(reason=np.select([~ex.nppes_ok & ~ex.county_ok, ~ex.nppes_ok, ~ex.county_ok], ["NPPES blank and no county", "NPPES blank only", "no county only"], default="other"))
    t = r.groupby(["split", "reason"]).size().unstack(fill_value=0)
    return t.div(t.sum(axis=1), axis=0).round(3).assign(rows=t.sum(axis=1))


def mix(d, col, split="test", top=None):
    x = d[d.split == split]
    t = pd.DataFrame({"kept": x[x.kept][col].value_counts(normalize=True), "excluded": x[~x.kept][col].value_counts(normalize=True)}).fillna(0)
    t["difference (excluded - kept)"] = t.excluded - t.kept
    t = t.sort_values("kept", ascending=False)
    return t.head(top) if top else t


def tv_distance(t):
    return float(0.5 * (t.kept - t.excluded).abs().sum())


def perf_kept_excluded(d, score_file, n_boot=200, seed=42):
    sc = pd.read_parquet(score_file, columns=["provider_id", "month", "score"])
    sc["month"] = pd.to_datetime(sc.month)
    x = d[d.split == "test"].merge(sc, on=["provider_id", "month"], how="inner")
    rows = []
    for lab, m in (("all test rows", np.ones(len(x), bool)), ("kept (NPPES and county)", x.kept.values), ("excluded", ~x.kept.values)):
        g = x[m].reset_index(drop=True)
        y, p = g.y.values, g.score.values.astype(float)
        boot = Boot(g.provider_id.values, n_boot, seed)

        def st(yy, pp):
            k = max(int(len(yy) * 0.10), 1)
            return average_precision_score(yy, pp), yy[np.argsort(-pp, kind="mergesort")[:k]].mean() / yy.mean()
        pt = st(y, p)
        bs = np.array([st(y[i], p[i]) for i in boot.idx])
        lo, hi = np.percentile(bs, [2.5, 97.5], axis=0)
        rows.append({"test rows": lab, "rows": len(g), "positives": int(y.sum()), "prevalence": y.mean(), "PR-AUC": pt[0], "PR-AUC lo": lo[0], "PR-AUC hi": hi[0],
                     "lift@10%": pt[1], "lift lo": lo[1], "lift hi": hi[1]})
    return pd.DataFrame(rows)


def bucket_check(model_path):
    """The development samples are nested hash buckets (hash(provider_id) % 100 < pct). Recompute the bucket from the model table: for the 5% sample it must be < 5 for every clinician."""
    q = duckdb.connect().execute(f"""SELECT COUNT(DISTINCT provider_id) AS clinicians, MIN(hash(provider_id) % 100) AS min_bucket, MAX(hash(provider_id) % 100) AS max_bucket,
                                            COUNT(DISTINCT provider_id) FILTER (WHERE hash(provider_id) % 100 >= 5) AS outside_5pct
                                     FROM read_parquet('{model_path}')""").df()
    return q.iloc[0].to_dict()
