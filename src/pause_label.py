"""Pause label and Poisson floor-artefact probability (size bands BANDS are also used by src/strengths.py).

Population: model-table rows (eligible origins, floor 50 claim lines, complete 6-month horizon) with a continuous baseline year (published claims in all 12 months t-11..t) and
published claims in t. A pause that starts in the horizon is therefore the first one in at least a year.
Label y_pauseL: the horizon t+1..t+6 contains a run of at least L consecutive months WITHOUT published claims that is preceded by a service month (t or later) and followed by a
service month inside t+1..t+6 (a pause that returns inside the horizon, not a stop). The label never looks beyond t+6, so the 6-month embargo of the split stays valid.
Variants L = 1, 2, 3 (primary: 2). lostL = months without claims inside qualifying pauses x baseline claim lines per month (claim lines not published during the pauses).
Suppression sensitivity (explicit, as-of-t): the baseline year of every row is split into cells (billing NPI x HCPCS code); mu_c = published lines of the cell in t-11..t divided by 12.
If every cell fluctuated like a Poisson variable around mu_c, a month would show NO published cell with probability
    p0 = prod over cells P(Poisson(mu_c) < 12)         (all cells below the publication floor in the same month),   p0_6 = 1 - (1 - p0)^6 for the 6 months of the horizon.
p0_6 is the chance of a floor-artefact zero month inside the horizon. Assumptions: independent Poisson cells (real counts are overdispersed, so p0 is if anything too small);
mu_c counts unpublished months as 0 (understates mu of cells near the floor, so p0 is somewhat too large); NDC lines are ignored (clinicians with NDC lines are treated as
more sensitive than they are). Rows without HCPCS cells in the baseline year have no p0.
Also computed: n_cells, mean_cell (mean mu_c), min_cell (smallest mu_c), v24mu (share of baseline lines in cells with mu_c < 24). prev_posL marks rows whose previous
consecutive row (same clinician) is already positive (first-origin evaluation).
"""
import re

import duckdb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import poisson

from src.target_eda import C

DATA_END = "2024-10-01"
HZ = 6
LS = (1, 2, 3)
STRATA = [0, 0.01, 0.05, 0.20, 1.0001]
STRATA_LAB = ["p0_6 < 1%", "1-5%", "5-20%", ">= 20%"]
ROBUST = 0.05
BANDS = ["50-100", "100-500", "500-1000", "> 1000"]


def luts(L):
    n = 2 ** (HZ + 1)
    ok, zeros = np.zeros(n, bool), np.zeros(n, int)
    for code in range(n):
        s = "".join(str((code >> (HZ - j)) & 1) for j in range(HZ + 1))
        tot = sum(len(m.group()) for m in re.finditer(r"(?<=1)0+(?=1)", s) if len(m.group()) >= L)
        ok[code], zeros[code] = tot > 0, tot
    return ok, zeros


def build_pause_table(any_path, panel_path, sp, sample_pct, out_path, tmp_dir=None):
    d = pd.read_parquet(any_path)
    d["month"] = pd.to_datetime(d.month)
    d = d[d.split.isin(["train", "val", "test"]) & (d.active_12 == 12)].sort_values(["provider_id", "month"]).reset_index(drop=True)
    d = d.rename(columns={"y": "y_decline_orig"})
    con = duckdb.connect()
    if tmp_dir:
        con.execute(f"SET temp_directory='{tmp_dir}'")
    con.register("rows_df", d[["provider_id", "month"]])
    sel = ", ".join(f"COALESCE((LEAD(cl_total, {j}) OVER w > 0)::INT, 0) AS a{j}" for j in range(1, HZ + 1))
    q = con.execute(f"""WITH p AS (SELECT provider_id, month, (cl_total > 0)::INT AS a0, {sel} FROM read_parquet('{panel_path}') WINDOW w AS (PARTITION BY provider_id ORDER BY month))
                        SELECT p.* FROM rows_df r JOIN p USING (provider_id, month)""").df()
    q["month"] = pd.to_datetime(q.month)
    d = d.merge(q, on=["provider_id", "month"], how="left")
    d = d[d.a0 == 1].reset_index(drop=True)                                                       # published claims in t (row order is kept: sorted by clinician, month)
    code =sum(d[f"a{j}"].astype(int).values << (HZ - j) for j in range(HZ + 1))
    mi = d.month.dt.year * 12 + d.month.dt.month
    consec = (d.provider_id == d.provider_id.shift()) & (mi - mi.shift() == 1)
    for L in LS:
        ok, z = luts(L)
        d[f"y_pause{L}"] = ok[code].astype(int)
        d[f"zeros{L}"] = z[code]
        d[f"lost{L}"] = d[f"zeros{L}"] * d.cl_mean_12
        d[f"prev_pos{L}"] = (consec & (d[f"y_pause{L}"].shift() == 1)).fillna(False).values
    d["y"] = d.y_pause2
    # suppression sensitivity from the cells of the baseline year
    con.execute(f"""CREATE TABLE c5 AS
        SELECT COALESCE(servicing_npi, billing_npi) AS unit, month, billing_npi AS b, hcpcs, claim_lines AS lines
        FROM read_parquet('{sp}')
        WHERE COALESCE(servicing_npi, billing_npi) IS NOT NULL AND month <= DATE '{DATA_END}' AND hash(COALESCE(servicing_npi, billing_npi)) % 100 < {sample_pct}""")
    con.register("r_df", d[["provider_id", "month"]].assign(rid=np.arange(len(d))))
    con.execute("CREATE TABLE r AS SELECT rid, provider_id AS unit, CAST(month AS DATE) AS t FROM r_df")
    cb = con.execute("""SELECT r.rid, c.b, c.hcpcs, SUM(c.lines) AS s FROM r JOIN c5 c ON c.unit = r.unit AND c.month BETWEEN r.t - INTERVAL 11 MONTH AND r.t
                        GROUP BY r.rid, c.b, c.hcpcs""").df()
    cb["mu"] = cb.s / 12.0
    cb["logp"] = np.log(np.clip(poisson.cdf(HZ * 2 - 1, cb.mu.values), 1e-300, 1.0))
    g = cb.groupby("rid")
    feat = pd.DataFrame({"p0": np.exp(g.logp.sum()), "n_cells": g.size(), "mean_cell": g.mu.mean(), "min_cell": g.mu.min(),
                         "v24mu": cb.s.where(cb.mu < 24, 0).groupby(cb.rid).sum() / g.s.sum()})
    feat["p0_6"] = 1 - (1 - feat.p0) ** HZ
    for L in LS:                                                                                   # chance that suppression alone creates a run of >= L zero months (6-L possible starts)
        feat[f"art{L}"] = 1 - (1 - feat.p0 ** L) ** (HZ - L)
    d = d.assign(rid=np.arange(len(d))).merge(feat, left_on="rid", right_index=True, how="left").drop(columns="rid")
    d["stratum"] = pd.cut(d.p0_6, STRATA, labels=STRATA_LAB, right=False).astype(object).fillna("no HCPCS cells")
    d["band"] = pd.cut(d.cl_mean_12, [50, 100, 500, 1000, np.inf], labels=BANDS, right=False).astype(str)
    d.to_parquet(out_path)
    return d


def summaries(d):
    out = {}
    rows = []
    for L in LS:
        for sp in ("train", "val", "test"):
            x = d[d.split == sp]
            rows.append({"label": f"y_pause{L}", "split": sp, "rows": len(x), "positives": int(x[f"y_pause{L}"].sum()), "prevalence": x[f"y_pause{L}"].mean(),
                         "mean months without claims in a pause (positives)": x.loc[x[f"y_pause{L}"] == 1, f"zeros{L}"].mean(),
                         "share of positive rows with a positive previous row": x.loc[x[f"y_pause{L}"] == 1, f"prev_pos{L}"].mean()})
    out["prevalence"] = pd.DataFrame(rows)
    sp = d[d.split != "none"]
    t = pd.DataFrame({"share of rows": sp.stratum.value_counts(normalize=True)})
    for L in LS:
        t[f"prevalence y_pause{L}"] = sp.groupby("stratum")[f"y_pause{L}"].mean()
    for L in LS:
        t[f"expected artefact share of positives y_pause{L}"] = sp.groupby("stratum")[f"art{L}"].sum() / sp.groupby("stratum")[f"y_pause{L}"].sum()
    t["median baseline claim lines"] = sp.groupby("stratum").cl_mean_12.median()
    t["median mean_cell (lines per cell and month)"] = sp.groupby("stratum").mean_cell.median()
    out["by_stratum"] = t.reindex(STRATA_LAB + ["no HCPCS cells"])
    out["band_by_stratum"] = (pd.crosstab(sp.stratum, sp.band, normalize="index") * 100).reindex(STRATA_LAB + ["no HCPCS cells"]).reindex(columns=BANDS).round(1)
    out["by_band"] = sp.groupby("band")[[f"y_pause{L}" for L in LS]].mean().reindex(BANDS)
    out["artefact_total"] = pd.DataFrame({f"y_pause{L}": {"positives": int(sp[f"y_pause{L}"].sum()), "expected artefact positives (sum of art)": float(sp[f"art{L}"].sum()),
                                                          "share": float(sp[f"art{L}"].sum() / sp[f"y_pause{L}"].sum())} for L in LS})
    out["p0_quantiles"] =sp.p0_6.quantile([0.1, 0.25, 0.5, 0.75, 0.9, 0.99]).to_frame("p0_6")
    out["robust_share"] = pd.DataFrame({"rows with p0_6 < 5%": [float((sp.p0_6 < ROBUST).mean())], "rows without HCPCS cells": [float(sp.p0_6.isna().mean())]})
    return out


def plot_prevalence(d, path):
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.4))
    labs = STRATA_LAB + ["no HCPCS cells"]
    a = ax[0]
    for L, col in zip(LS, (C["aqua"], C["blue"], C["orange"])):
        v = d.groupby("stratum")[f"y_pause{L}"].mean().reindex(labs) * 100
        a.plot(range(len(labs)), v.values, marker="o", color=col, label=f"pause >= {L} month(s)")
    a.set(xticks=range(len(labs)), xticklabels=labs, title="Pause label by suppression sensitivity (p0_6 of the baseline year)", xlabel="chance of a floor-artefact zero month in the horizon", ylabel="% of clinician-months with a pause")
    a.tick_params(axis="x", labelsize=7.5)
    a.legend(fontsize=8)
    a = ax[1]
    a.hist(d.p0_6.dropna().clip(upper=1), bins=np.linspace(0, 1, 51), color=C["blue"])
    a.set(yscale="log", title="Distribution of p0_6", xlabel="p0_6", ylabel="clinician-months (log)")
    a = ax[2]
    t = d.groupby("band")[[f"y_pause{L}" for L in LS]].mean().reindex(BANDS) * 100
    for L, col in zip(LS, (C["aqua"], C["blue"], C["orange"])):
        a.plot(range(4), t[f"y_pause{L}"].values, marker="o", color=col, label=f"pause >= {L}")
    a.set(xticks=range(4), xticklabels=BANDS, title="Pause label by baseline size", xlabel="baseline claim lines per month", ylabel="% of clinician-months")
    a.legend(fontsize=8)
    fig.text(0.01, -0.03, "5% sample, continuous-baseline rows. p0_6 = Poisson chance that all baseline cells fall below the 12-line floor in some month of the 6-month horizon (assumptions in src/pause_label.py).", fontsize=8, color="#444")
    fig.tight_layout()
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
