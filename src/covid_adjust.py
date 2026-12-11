"""COVID market adjustment, quick version (notebooks 16/18).

The market-wide drop of claims in Mar-Jun 2020 is not clinician-specific. Adjustment of the monthly clinician activity table (5% sample):
  national level per month M(m) = sum of cl_total over all sampled clinicians
  expected level for Mar..Jun 2020 = linear path from M(Feb 2020) to M(Jul 2020)
  factor(m) = expected / observed; claims, paid and patients of every clinician in these months are multiplied by factor(m)
-> the shock disappears, every clinician's own deviation from the market stays. Clinicians with 0 claims stay at 0. Counts of distinct codes /
billing NPIs and the mix shares are not changed. The panel, features and target are then rebuilt from the adjusted table (SQL part of notebook 01 run
on a copy with file tag '_p5c'), so the target is also market-adjusted. Validation and test labels do not change (their windows start after 2021-02).
Comparison (notebook 18): B + hist, tuned XGBoost (parameters of notebook 11, negatives undersampled 1:10), original vs adjusted training data,
same validation / test rows. The group and code families (built from the raw spending file) are not part of the quick test.
"""
import shutil

import duckdb
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from src import imbalance as imb
from src.featuresets import TUNED_KEYS, _arrays, _ci, _verdict

FEB, JUL = pd.Timestamp("2020-02-01"), pd.Timestamp("2020-07-01")
COVID_MONTHS = [pd.Timestamp(f"2020-{m:02d}-01") for m in (3, 4, 5, 6)]
SCALE_COLS = ["cl_hcpcs", "cl_ndc", "cl_total", "paid_total", "patients_hcpcs", "benef_ndc"]


def adjust_activity(act_in, act_out, enr_in, enr_out, fig_path):
    """Writes the adjusted activity table (+ a copy of the enrollment table under the new tag) and a before/after figure; returns the factor table."""
    import matplotlib.pyplot as plt
    con = duckdb.connect()
    q = lambda p: con.execute(f"SELECT month, SUM(cl_total) AS cl FROM read_parquet('{p}') GROUP BY month ORDER BY month").df().set_index("month")["cl"].astype(float)
    s = q(act_in)
    expected = {m: s[FEB] + (s[JUL] - s[FEB]) * (i + 1) / 5 for i, m in enumerate(COVID_MONTHS)}
    fac = {m: expected[m] / s[m] for m in COVID_MONTHS}
    case = "CASE " + " ".join(f"WHEN month = DATE '{m:%Y-%m-%d}' THEN {fac[m]:.10f}" for m in COVID_MONTHS) + " ELSE 1.0 END"
    repl = ", ".join(f"{c} * {case} AS {c}" for c in SCALE_COLS)
    con.execute(f"COPY (SELECT * REPLACE ({repl}) FROM read_parquet('{act_in}')) TO '{act_out}' (FORMAT PARQUET, COMPRESSION ZSTD)")
    shutil.copy2(enr_in, enr_out)
    s2 = q(act_out)
    fig, ax = plt.subplots(figsize=(9, 3.5))
    ax.plot(s.index, s.values / 1e6, label="original")
    ax.plot(s2.index, s2.values / 1e6, label="market-adjusted", ls="--")
    ax.axvspan(pd.Timestamp("2020-03-01"), pd.Timestamp("2020-06-30"), color="grey", alpha=0.15)
    ax.set(title="Claim lines per month, 5% clinician sample (million)", ylabel="claim lines")
    ax.legend()
    plt.tight_layout()
    plt.savefig(fig_path, dpi=130)
    plt.close()
    return pd.DataFrame([{"month": f"{m:%Y-%m}", "observed": s[m], "expected (linear Feb->Jul)": expected[m], "factor": fac[m], "adjusted total": s2[m]}
                         for m in COVID_MONTHS])


def build_hist(panel, model_any, out):
    """Family 'hist' (24-month memory, season-adjusted trend) from a panel: same SQL as notebook 03 cell 3, for the adjusted panel."""
    con = duckdb.connect()
    con.execute(f"CREATE OR REPLACE TABLE keys AS SELECT DISTINCT provider_id AS u, month FROM read_parquet('{model_any}')")
    con.execute(f"""COPY (
WITH p AS (
    SELECT provider_id, month, cl_mean_3, cl_mean_12, trend_3_12,
           AVG(cl_total) OVER w24 AS m24, COUNT(*) OVER w24 AS n24,
           AVG(cl_total) OVER wprev AS mprev12, COUNT(*) OVER wprev AS nprev,
           AVG(cl_total) OVER wly3 AS ly3, COUNT(*) OVER wly3 AS nly3,
           LAG(trend_3_12, 12) OVER wp AS trend_ly,
           MAX(cl_mean_3) OVER w24 AS peak3_24
    FROM read_parquet('{panel}')
    WINDOW w24 AS (PARTITION BY provider_id ORDER BY month ROWS BETWEEN 23 PRECEDING AND CURRENT ROW),
           wprev AS (PARTITION BY provider_id ORDER BY month ROWS BETWEEN 23 PRECEDING AND 12 PRECEDING),
           wly3 AS (PARTITION BY provider_id ORDER BY month ROWS BETWEEN 14 PRECEDING AND 12 PRECEDING),
           wp AS (PARTITION BY provider_id ORDER BY month))
SELECT p.provider_id, p.month,
       CASE WHEN n24 = 24 THEN m24 END AS cl_mean_24,
       CASE WHEN nprev = 12 THEN cl_mean_12 / NULLIF(mprev12, 0) END AS level_12_vs_prev12,
       CASE WHEN nly3 = 3 THEN cl_mean_3 / NULLIF(ly3, 0) END AS yoy_3,
       trend_ly AS trend_lag12,
       trend_3_12 / NULLIF(trend_ly, 0) AS trend_adj,
       CASE WHEN n24 = 24 THEN cl_mean_3 / NULLIF(peak3_24, 0) END AS peak_gap_24
FROM p JOIN keys k ON k.u = p.provider_id AND k.month = p.month
) TO '{out}' (FORMAT PARQUET, COMPRESSION ZSTD)""")


def compare(proc, tag_o, tag_c, params_path, seeds, n_boot, seed, log=print):
    """B + hist, tuned XGBoost, original (tag_o) vs adjusted (tag_c) training data; validation and test rows are identical (checked)."""
    import json
    from pathlib import Path
    pj = json.loads(Path(params_path).read_text())
    tp, ratio = {k: pj[k] for k in TUNED_KEYS}, int(pj["tuning_ratio"])
    data = {}
    for tag in (tag_o, tag_c):
        df, num, cat = imb.load_data(proc / f"model_table{tag}.parquet", tag, "B", ["hist"])
        data[tag] = (df, imb.TreeMatrices(df, num, cat))
        log(f"{tag}: {len(df):,} rows, {len(num)} numeric + {len(cat)} categorical features")
    (do, to), (dc, tc) = data[tag_o], data[tag_c]
    key = lambda d: pd.MultiIndex.from_frame(d[["provider_id", "month"]])
    align, checks = {}, []
    for s in ("val", "test"):
        a, b = do[do.split == s].reset_index(drop=True), dc[dc.split == s].reset_index(drop=True)
        idx = key(b).get_indexer(key(a))
        ok = bool((idx >= 0).all() and len(a) == len(b) and (b["y"].values[idx] == a["y"].values).all())
        checks.append(f"{s}: {len(a):,} rows original, {len(b):,} adjusted, identical keys and labels: {ok}")
        assert ok, f"{s} rows or labels differ between the original and the adjusted data"
        align[s] = idx
    years = []
    for name, d in (("original", do), ("market-adjusted", dc)):
        t = d[d.split == "train"].assign(year=lambda x: x.month.dt.year)
        years.append(t.groupby("year").agg(rows=("y", "size"), positives=("y", "sum"), positive_rate=("y", "mean")).add_prefix(name + " ").reset_index())
    years = years[0].merge(years[1], on="year")
    te_o = do[do.split == "test"].reset_index(drop=True)
    boot = imb.Bootstrap(te_o, n_boot, seed)
    S, fits = {}, []
    for tag, label in ((tag_o, "original"), (tag_c, "market-adjusted")):
        df, tm = data[tag]
        ytr, yva = tm.y["train"], tm.y["val"]
        for sd in seeds:
            idx = imb.undersample(ytr, ratio, sd)
            m = imb.fit_tree("xgboost", tp, tm.X["train"][idx], ytr[idx], tm.X["val"], yva, 1.0, sd)
            pv, pt = imb.predict(m, tm.X["val"]), imb.predict(m, tm.X["test"])
            if label != "original":
                pv, pt = pv[align["val"]], pt[align["test"]]
            S[(label, sd)] = (pv, pt)
            met = imb.metrics(te_o, pt)
            fits.append({"training data": label, "seed": sd, "train_rows": len(ytr), "train_positives": int(ytr.sum()), "trees": int(m.n_used_),
                         "val_PR_AUC": average_precision_score(do[do.split == "val"].reset_index(drop=True)["y"].values, pv),
                         "test_PR_AUC": met["PR_AUC"], "lift@10%": met["lift@10%"]})
            log(f"{label} seed {sd}: val {fits[-1]['val_PR_AUC']:.4f} test {met['PR_AUC']:.4f} lift {met['lift@10%']:.2f}, {int(m.n_used_)} trees")
    fits = pd.DataFrame(fits)
    r0, r1 = (fits[fits["training data"] == l].set_index("seed") for l in ("original", "market-adjusted"))
    diffs = []
    for split, col in (("test", "test_PR_AUC"), ("val", "val_PR_AUC")):
        d = (r1[col] - r0[col]).values
        diffs.append({"split": split, "mean diff (adjusted - original)": d.mean(), "sd over seeds": d.std(ddof=1), "seeds with positive diff": f"{int((d > 0).sum())} of {len(d)}"})
    yte = te_o["y"].values
    avg = {l: np.mean([S[(l, sd)][1] for sd in seeds], axis=0) for l in ("original", "market-adjusted")}
    ap, lift, pr = {}, {}, {}
    for l in avg:
        ap[l], lift[l] = _arrays(boot, yte, avg[l])
        pr[l] = average_precision_score(yte, avg[l])
    lo, hi = _ci(ap["market-adjusted"] - ap["original"])
    llo, lhi = _ci(lift["market-adjusted"] - lift["original"])
    avgs = pd.DataFrame([{"test PR-AUC original (seed-averaged)": pr["original"], "test PR-AUC adjusted (seed-averaged)": pr["market-adjusted"],
                          "d_PR_AUC": pr["market-adjusted"] - pr["original"], "d_ci": f"[{lo:.4f}, {hi:.4f}]", "d_lift@10%_ci": f"[{llo:.2f}, {lhi:.2f}]",
                          "verdict": _verdict(lo, hi)}])
    return {"checks": checks, "years": years, "fits": fits, "diffs": pd.DataFrame(diffs), "avg": avgs}
