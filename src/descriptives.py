"""Descriptives and composition of the outcome categories (notebook 29).

A1 reference levels of claim lines per servicing-NPI month | A2 claim lines per HCPCS code and per number of codes | A3 distribution of the size bands |
Q4 pauses between service months of clinicians with intermittent service | Q5 composition of category (c) and recall of the model by part |
Q6 size bands per outcome category.
Data: panel (gap-free monthly grid, unit = servicing NPI, billing NPI if none), spending file (cells), classified rows of notebook 27, stored scores of notebook 11.
"""
import duckdb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.target_eda import C

BANDS = ["50-100", "100-500", "500-1000", "> 1000"]
CATN = {"a": "(a) observed", "b": "(b) potentially reporting-affected", "c": "(c) unresolved"}


def _q(s):
    return pd.Series({"unit-months": len(s), "mean": s.mean(), "median": s.median(), "p10": s.quantile(0.10), "p25": s.quantile(0.25), "p75": s.quantile(0.75), "p90": s.quantile(0.90), "p99": s.quantile(0.99)})


# ---------------------------------------------------------------------------------------------------------------------
def reference_levels(panel_path, model_path):
    act = duckdb.connect().execute(f"SELECT year(month) AS year, cl_total FROM read_parquet('{panel_path}')").df()
    pos = act[act.cl_total > 0]
    t = pd.DataFrame({"active unit-months (claim lines > 0)": _q(pos.cl_total), "all unit-months of the grid (zeros included)": _q(act.cl_total),
                      "baseline year (cl_mean_12) of the model rows": _q(pd.read_parquet(model_path, columns=["cl_mean_12"]).cl_mean_12)}).T
    by_year = pos.groupby("year").cl_total.agg(["size", "mean", "median"]).rename(columns={"size": "active unit-months"})
    return {"levels": t, "by_year": by_year, "active": pos.cl_total.values}


def band_distribution(cat_df):
    t = pd.crosstab(cat_df.split, cat_df.band.astype(str), normalize="index").reindex(columns=BANDS) * 100
    t.loc["all splits"] = cat_df.band.astype(str).value_counts(normalize=True).reindex(BANDS) * 100
    return t.round(1)


def hcpcs_views(sp_path, panel_path):
    con = duckdb.connect()
    code = con.execute(f"SELECT hcpcs, SUM(claim_lines) AS lines, COUNT(*) AS cells FROM read_parquet('{sp_path}') GROUP BY hcpcs").df()
    um = con.execute(f"SELECT n_hcpcs, cl_hcpcs FROM read_parquet('{panel_path}') WHERE cl_hcpcs > 0 AND n_hcpcs > 0").df()
    um["codes"] = pd.cut(um.n_hcpcs, [0, 1, 2, 3, 5, 10, 20, np.inf], labels=["1", "2", "3", "4-5", "6-10", "11-20", "> 20"])
    t = um.groupby("codes", observed=True).cl_hcpcs.agg(**{"unit-months": "size", "mean": "mean", "median": "median", "p10": lambda v: v.quantile(0.1), "p90": lambda v: v.quantile(0.9)})
    cs = code.sort_values("lines", ascending=False).lines.cumsum() / code.lines.sum()
    ct = pd.DataFrame({"codes": [len(code)], "claim lines per code, median": [code.lines.median()], "mean": [code.lines.mean()],
                       "codes carrying 50% of all lines": [int((cs < 0.5).sum() + 1)], "codes carrying 90%": [int((cs < 0.9).sum() + 1)], "codes with < 1,000 lines in 7 years": [int((code.lines < 1000).sum())]})
    return {"per_code": code, "per_unit_month": t, "code_summary": ct}


def pauses(panel_path, model_path):
    con = duckdb.connect()
    runs = con.execute(f"""WITH ids AS (SELECT DISTINCT provider_id FROM read_parquet('{model_path}')),
                                p AS (SELECT provider_id, month, cl_total > 0 AS act FROM read_parquet('{panel_path}')),
                                q AS (SELECT provider_id, act, SUM(act::INT) OVER (PARTITION BY provider_id ORDER BY month ROWS UNBOUNDED PRECEDING) AS grp,
                                             SUM(act::INT) OVER (PARTITION BY provider_id) AS tot
                                      FROM p JOIN ids USING (provider_id))
                          SELECT provider_id, grp, COUNT(*) AS pause_len FROM q WHERE NOT act AND grp < tot GROUP BY provider_id, grp""").df()
    n_units = con.execute(f"SELECT COUNT(DISTINCT provider_id) FROM read_parquet('{model_path}')").fetchone()[0]
    per = runs.groupby("provider_id").pause_len.agg(pauses="size", median_pause="median", max_pause="max")
    L = np.minimum(runs.pause_len, 13)
    dist = pd.DataFrame({"pauses": L.value_counts().sort_index()})
    dist.index = [str(i) if i < 13 else "13+" for i in dist.index]
    dist["share of pauses"] = dist.pauses / dist.pauses.sum()
    dist["cumulative share"] = dist["share of pauses"].cumsum()
    summ = pd.DataFrame({"clinicians in the model table": [n_units], "with at least one pause between service months": [len(per)], "share": [len(per) / n_units],
                         "pauses in total": [len(runs)], "pauses per clinician (median / p90)": [f"{per.pauses.median():.0f} / {per.pauses.quantile(0.9):.0f}"],
                         "median pause length (months)": [runs.pause_len.median()], "share of pauses of 3+ months": [(runs.pause_len >= 3).mean()],
                         "share of clinicians whose longest pause is 3+ months": [(per.max_pause >= 3).mean()]})
    return {"runs": runs, "per": per, "dist": dist, "summary": summ}


# ---------------------------------------------------------------------------------------------------------------------
def composition_c(d, panel_path, models):
    """d: test rows with category flags and stored scores (outcome_sensitivity.load). Returns the decline rows with the global top-10% flag of every model and the timing of the reappearance."""
    d = d.copy()
    for lab in models:
        p = d[f"s_{lab}"].values.astype(float)
        f = np.zeros(len(d), bool)
        f[np.argsort(-p, kind="mergesort")[:int(len(d) * 0.10)]] = True
        d[f"flag_{lab}"] = f
    dec = d[d.y == 1].copy()
    con = duckdb.connect()
    con.register("rows_df", dec[["provider_id", "month"]])
    lead = ", ".join(f"LEAD(cl_total, {k}) OVER w AS b{k}" for k in range(7, 13))
    q = con.execute(f"""WITH p AS (SELECT provider_id, month, cl_mean_12 AS base, {lead} FROM read_parquet('{panel_path}') WINDOW w AS (PARTITION BY provider_id ORDER BY month))
                        SELECT p.* FROM rows_df r JOIN p USING (provider_id, month)""").df()
    q["month"] = pd.to_datetime(q.month)
    dec = dec.merge(q, on=["provider_id", "month"], how="left")
    B = dec[[f"b{k}" for k in range(7, 13)]].values.astype(float)
    dec["first_back"] = np.where((B > 0).any(axis=1), (B > 0).argmax(axis=1) + 1, 0)
    dec["level_back"] = np.nanmean(B, axis=1) / dec.base.replace(0, np.nan)
    return dec


def c_tables(dec, models):
    out = {}
    agg_recall = {f"recall {lab}": (f"flag_{lab}", "mean") for lab in models}
    c = dec[dec.cat == "c"].copy()
    c["part"] = np.select([c.c0_no_cells & ~c.c3_intermittent & ~c.c4_temporary, c.c3_intermittent & c.c4_temporary, c.c3_intermittent, c.c4_temporary],
                          ["C0 only (no HCPCS cells in the baseline)", "C3 + C4 (intermittent baseline and temporary)", "C3 only (intermittent baseline)", "C4 only (temporary disappearance)"],
                          default="C0 together with C3 / C4")
    parts = c.groupby("part").agg(rows=("y", "size"), first_origin_share=("onset", "mean"), median_baseline=("cl_mean_12", "median"), mean_active_months=("active_12", "mean"), **agg_recall)
    parts.insert(1, "share of (c)", parts.rows / parts.rows.sum())
    out["parts_of_c"] = parts.sort_values("rows", ascending=False)
    c3 = c[c.c3_intermittent]
    out["active_months_in_c3"] = c3.active_12.value_counts(normalize=True).sort_index().rename("share of C3 rows").to_frame()
    c4 = dec[dec.c4_temporary]
    t = c4.first_back.value_counts(normalize=True).sort_index().rename("share").to_frame()
    t.index = [f"first published claims {int(i)} month(s) after the horizon" for i in t.index]
    out["reappearance_timing"] = pd.concat([t, pd.DataFrame({"share": [c4.level_back.median()]}, index=["median level in t+7..t+12 relative to the baseline year"])])
    dec = dec.copy()
    dec["baseline year"] = np.where(dec.active_12 < 12, "intermittent baseline (< 12 active months)", "continuous baseline (12 of 12 months active)")
    dec["after the origin"] = np.select([~dec.zero_late, dec.zero_late & (dec.n_later == 6) & (dec.later12 > 0), dec.zero_late & (dec.n_later == 6)],
                                        ["still publishing in t+4..t+6", "disappears, reappears in t+7..t+12", "disappears, nothing in t+7..t+12"], default="disappears, later months not observable")
    for col in ("baseline year", "after the origin"):
        out[f"recall_by_{col.replace(' ', '_')}"] = dec.groupby(col).agg(rows=("y", "size"), **agg_recall)
    return out, dec


def size_by_category(cat_df):
    pos = cat_df[cat_df.y == 1]
    n = pd.crosstab(pos.cat.map(CATN), pos.band.astype(str)).reindex(columns=BANDS).reindex([CATN[c] for c in "abc"])
    sh = n.div(n.sum(axis=1), axis=0) * 100
    sh.loc["all clinician-months (reference)"] = cat_df.band.astype(str).value_counts(normalize=True).reindex(BANDS) * 100
    return sh.round(1), n


# ---------------------------------------------------------------------------------------------------------------------
def plot_reference(ref, bands, path):
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    a = ax[0]
    v = ref["active"]
    a.hist(np.log10(v), bins=70, color=C["blue"])
    for x, lab, col in ((np.median(v), f"median {np.median(v):.0f}", C["orange"]), (v.mean(), f"mean {v.mean():.0f}", C["aqua"])):
        a.axvline(np.log10(x), color=col, lw=2, label=lab)
    for e in (50, 100, 500, 1000):
        a.axvline(np.log10(e), color="#444", ls=":", lw=0.8)
    a.set(title="Claim lines per active servicing-NPI month (5% sample)", xlabel="claim lines in the month (log10; dotted: size band edges 50 / 100 / 500 / 1,000)", ylabel="unit-months")
    a.set_xticks([0, 1, 2, 3, 4, 5], ["1", "10", "100", "1,000", "10,000", "100,000"])
    a.legend()
    a = ax[1]
    b = bands.loc["all splits"]
    a.bar(range(4), b.values, color=C["aqua"])
    for i, x in enumerate(b.values):
        a.text(i, x + 0.5, f"{x:.1f}%", ha="center", fontsize=9)
    a.set(xticks=range(4), xticklabels=BANDS, title="Size bands of the model rows (baseline claim lines per month)", xlabel="baseline claim lines per month", ylabel="% of clinician-months")
    fig.tight_layout()
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def plot_hcpcs(h, path):
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.2))
    c = h["per_code"]
    a = ax[0]
    a.hist(np.log10(c.lines.clip(lower=1)), bins=60, color=C["blue"])
    a.set(title="Claim lines per HCPCS code (all codes, 2018-2024)", xlabel="claim lines of the code over the whole period (log10)", ylabel="HCPCS codes")
    a = ax[1]
    cs = c.sort_values("lines", ascending=False).lines.cumsum().values / c.lines.sum()
    a.plot(np.arange(1, len(cs) + 1), cs * 100, color=C["orange"])
    a.set(xscale="log", title="Concentration of claim lines on HCPCS codes", xlabel="number of codes (largest first, log)", ylabel="cumulative % of all claim lines")
    a = ax[2]
    t = h["per_unit_month"]
    x = np.arange(len(t))
    a.fill_between(x, t.p10, t.p90, color=C["aqua"], alpha=0.25, label="p10 to p90")
    a.plot(x, t["median"], color=C["aqua"], marker="o", label="median")
    a.plot(x, t["mean"], color=C["orange"], marker="s", ls="--", label="mean")
    a.set(yscale="log", xticks=x, xticklabels=t.index, title="Claim lines of a servicing-NPI month by number of HCPCS codes billed", xlabel="distinct HCPCS codes in the month", ylabel="claim lines (log)")
    a.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def plot_pauses(p, path):
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.2))
    d = p["dist"]
    a = ax[0]
    a.bar(range(len(d)), d.pauses, color=C["blue"])
    a.set(yscale="log", xticks=range(len(d)), xticklabels=d.index, title="Pauses between service months (clinicians in the model table)", xlabel="length of the pause (months without published claims)", ylabel="pauses (log)")
    a = ax[1]
    a.step(range(len(d)), d["cumulative share"] * 100, where="mid", color=C["orange"])
    a.axvline(1.5, color="#444", ls=":")
    a.set(xticks=range(len(d)), xticklabels=d.index, title="Cumulative share of pauses", xlabel="length of the pause (months)", ylabel="% of pauses up to this length")
    a = ax[2]
    m = p["per"].max_pause.clip(upper=24)
    a.hist(m, bins=np.arange(0.5, 25.5, 1), color=C["aqua"])
    a.set(title="Longest pause per intermittent clinician", xlabel="longest pause in months (24 = 24 or more)", ylabel="clinicians")
    fig.tight_layout()
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def plot_composition(tabs, size_share, path, main="tuned XGBoost"):
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.6))
    a = ax[0]
    t = tabs["parts_of_c"]
    a.barh(range(len(t)), t["share of (c)"] * 100, color=C["grey"])
    a.plot(t[f"recall {main}"] * 100, range(len(t)), "o", color=C["aqua"], label=f"recall of the top 10% ({main})")
    a.set(yticks=range(len(t)), yticklabels=[s.split(" (")[0] + chr(10) + "(" + s.split(" (", 1)[1] if " (" in s else s for s in t.index], title="Parts of category (c): share and recall", xlabel="% (bars: share of (c); dots: recall of the top 10%)")
    a.invert_yaxis()
    a.tick_params(axis="y", labelsize=7.5)
    a.legend(fontsize=7)
    a = ax[1]
    b = size_share
    bottom = np.zeros(len(b))
    cols = [C["blue"], C["orange"], C["aqua"], C["yellow"]]
    for j, band in enumerate(BANDS):
        a.bar(range(len(b)), b[band], bottom=bottom, color=cols[j], label=band)
        bottom += b[band].values
    a.set(xticks=range(len(b)), xticklabels=[s.replace(" (", chr(10) + "(").replace("potentially ", "potentially" + chr(10)) for s in b.index], title="Size bands within each outcome category", ylabel="% of rows")
    a.tick_params(axis="x", labelsize=7)
    a.legend(fontsize=7, title="baseline claim lines")
    a = ax[2]
    r = tabs["recall_by_after_the_origin"]
    a.barh(range(len(r)), r[f"recall {main}"] * 100, color=C["aqua"])
    for i, n in enumerate(r.rows):
        a.text(0.5, i, f"n={int(n):,}", va="center", fontsize=7)
    a.axvline(10, color="#444", ls=":")
    a.set(yticks=range(len(r)), yticklabels=r.index, title=f"Recall of the top 10% by what happens after the origin ({main})", xlabel="% of decline rows in the top 10% of scores")
    a.invert_yaxis()
    a.tick_params(axis="y", labelsize=7.5)
    fig.tight_layout()
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
