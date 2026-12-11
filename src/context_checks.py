"""Notebook 22: descriptive context checks on the model table (nothing is modelled, nothing is refitted).

Tables:
  1. prevalence of the primary label by origin month
  2. concentration of the positives in state-months
  3. clinicians per split (5% sample)
  4. rows of organisations (NPPES entity type) and NDC share of the activity measure
Model table = healthy-at-t eligible origins (columns used: provider_id, month, split, y, state, ndc_share_12); NPPES features = static file features_nppes_p<pct>.parquet (is_org).
"""
import duckdb
import pandas as pd


def _q(sql):
    err = None
    for threads in (4, 1, 1):          # DuckDB 2.0 sometimes fails once with an internal error: retry
        try:
            con = duckdb.connect()
            con.execute(f"PRAGMA threads={threads}")
            return con.execute(sql).df()
        except Exception as e:  # noqa: BLE001
            err = e
    raise err


def prevalence_by_month(model):
    d = _q(f"SELECT split, month, COUNT(*) AS rows, SUM(CAST(y AS INTEGER)) AS positives, AVG(CAST(y AS DOUBLE)) AS prevalence "
           f"FROM read_parquet('{model}') GROUP BY split, month ORDER BY month")
    d["month"] = pd.to_datetime(d["month"]).dt.strftime("%Y-%m")
    return d


def state_month(model):
    d = _q(f"SELECT split, state, month, COUNT(*) AS rows, SUM(CAST(y AS INTEGER)) AS positives FROM read_parquet('{model}') GROUP BY split, state, month")
    d["month"] = pd.to_datetime(d["month"]).dt.strftime("%Y-%m")
    return d


def concentration(sm, split=None):
    """share of positives (and of rows) in the largest state-months; ratio > 1 = more positives than the size of the cells would suggest."""
    d = sm if split is None else sm[sm.split == split]
    d = d.groupby(["state", "month"], dropna=False, as_index=False)[["rows", "positives"]].sum().sort_values("positives", ascending=False)
    n = len(d)
    out = []
    for label, k in (("largest 10 state-months", 10), ("largest 1% of state-months", max(int(round(n * 0.01)), 1)), ("largest 5% of state-months", max(int(round(n * 0.05)), 1))):
        top = d.head(k)
        out.append({"cells": label, "number of state-months": k, "share of positives": top.positives.sum() / d.positives.sum(), "share of rows": top.rows.sum() / d.rows.sum()})
    ex = d[d.rows >= 100].copy()
    ex["prevalence"] = ex.positives / ex.rows
    mean_prev = d.positives.sum() / d.rows.sum()
    out.append({"cells": "state-months with at least 100 rows and prevalence above 3x the overall prevalence", "number of state-months": int((ex.prevalence > 3 * mean_prev).sum()),
                "share of positives": ex.loc[ex.prevalence > 3 * mean_prev, "positives"].sum() / d.positives.sum(), "share of rows": ex.loc[ex.prevalence > 3 * mean_prev, "rows"].sum() / d.rows.sum()})
    res = pd.DataFrame(out)
    res.insert(0, "split", split or "all")
    res["state-months in total"] = n
    return res, d


def clinicians(model):
    d = _q(f"SELECT split, COUNT(DISTINCT provider_id) AS clinicians, COUNT(*) AS rows, SUM(CAST(y AS INTEGER)) AS positives FROM read_parquet('{model}') GROUP BY split")
    tot = _q(f"SELECT COUNT(DISTINCT provider_id) AS clinicians, COUNT(*) AS rows, SUM(CAST(y AS INTEGER)) AS positives FROM read_parquet('{model}')")
    tot.insert(0, "split", "all splits")
    return pd.concat([d.sort_values("split"), tot], ignore_index=True)


def ndc_share(model):
    return _q(f"SELECT split, AVG(ndc_share_12) AS mean_ndc_share, MEDIAN(ndc_share_12) AS median_ndc_share, AVG(CAST(ndc_share_12 > 0 AS DOUBLE)) AS share_rows_with_ndc, "
              f"AVG(CASE WHEN y THEN CAST(ndc_share_12 > 0 AS DOUBLE) END) AS share_positives_with_ndc FROM read_parquet('{model}') GROUP BY split ORDER BY split")


def entity_type(model, nppes):
    d = _q(f"SELECT m.split, CAST(n.is_org AS INTEGER) AS is_org, COUNT(*) AS rows, SUM(CAST(m.y AS INTEGER)) AS positives "
           f"FROM read_parquet('{model}') m LEFT JOIN (SELECT DISTINCT provider_id, is_org FROM read_parquet('{nppes}')) n USING (provider_id) GROUP BY m.split, is_org")
    d["entity"] = d.is_org.map({0: "individual", 1: "organisation"}).fillna("no NPPES record")
    d["share of split rows"] = d.rows / d.groupby("split").rows.transform("sum")
    d["share of split positives"] = d.positives / d.groupby("split").positives.transform("sum")
    return d.drop(columns="is_org").sort_values(["split", "entity"])
