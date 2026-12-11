"""Audit of declines vs reporting-related disappearance (notebook 26).

Facts of the source file (notebook 01): one row = one cell (billing NPI x servicing NPI x HCPCS x month) with claim lines, patients, paid; cells below 12 claim lines / 12 patients are
not published (suppressed). There is no suppression flag. A clinician-month (unit = servicing NPI, billing NPI if there is none) is the sum of its published cells; a month without a
published cell is filled with 0 in the gap-free monthly grid of the panel. So a 0 means 'no published claim lines', which cannot be separated from 'no claims' by the data alone.

What this module measures (all on the 5% sample of the model table, HCPCS cells; NDC lines are only part of the label total and are left out of the cell statistics):
  source_facts       smallest published cell, cell-size histogram near the floor, share of zero months, zeros inside the label horizon of the positives
  cell_audit         per clinician-month the cell structure of the baseline year: share of baseline claim lines in cells below 24 / 40 lines ('suppression exposure'):
                       a cell of s lines is still published when the true activity falls to a fraction f only if f x s >= 12, i.e. cells below 24 vanish at a true 50% decline,
                       cells below 40 at a true 70% decline. Decline rate by exposure and by baseline size; reported activity, number of cells / HCPCS codes / billing NPIs and
                       cell size around the origin; how the disappearance looks (abrupt vs fading into the floor)
  identifier_audit   for declines that end in zero: does the billing group keep its volume (activity moved to colleagues), does a new servicing NPI join the group at the same time
                       (possible successor identifier), does the NPI keep billing for others (role change), does the clinician reappear later
Only what the data directly establish is reported; nothing is classified automatically as suppression or as true inactivity.
"""
import duckdb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from src.eval_report import onset_mask
from src.target_eda import C

DATA_END = "2024-10-01"
EDGES = [50, 100, 500, 1000, np.inf]
LABELS = ["50-100", "100-500", "500-1000", "> 1000"]
V_BINS = [0, 0.05, 0.2, 0.4, 0.6, 1.0001]
V_LABELS = ["< 5%", "5-20%", "20-40%", "40-60%", ">= 60%"]


def band(x):
    return pd.cut(x, EDGES, labels=LABELS, right=False)


# ---------------------------------------------------------------------------------------------------------------------
def source_facts(sp, ndc, panel, any_path, model_path):
    con = duckdb.connect()
    out = {}
    out["floor"] = con.execute(f"""SELECT COUNT(*) AS cells, MIN(claim_lines) AS min_claim_lines, MIN(patients) AS min_patients,
                                          AVG((claim_lines BETWEEN 12 AND 14)::INT) AS share_cells_12_14,
                                          AVG((claim_lines < 24)::INT) AS share_cells_lt24, SUM(claim_lines) FILTER (WHERE claim_lines < 24) / SUM(claim_lines) AS share_lines_lt24,
                                          AVG((claim_lines < 40)::INT) AS share_cells_lt40, SUM(claim_lines) FILTER (WHERE claim_lines < 40) / SUM(claim_lines) AS share_lines_lt40
                                   FROM read_parquet('{sp}')""").df()
    out["hist"] = con.execute(f"SELECT claim_lines, COUNT(*) AS cells FROM read_parquet('{sp}') WHERE claim_lines BETWEEN 1 AND 60 GROUP BY 1 ORDER BY 1").df()
    out["ndc"] = con.execute(f"SELECT COUNT(*) AS cells, MIN(claim_lines) AS min_claim_lines, MIN(beneficiaries) AS min_beneficiaries FROM read_parquet('{ndc}')").df()
    out["panel"] = con.execute(f"""SELECT COUNT(*) AS unit_months, AVG((cl_total = 0)::INT) AS share_zero_months,
                                          AVG((cl_hcpcs = 0 AND cl_ndc = 0)::INT) AS share_no_claims_in_either_file FROM read_parquet('{panel}')""").df()
    a = con.execute(f"SELECT active_12, COUNT(*) AS rows FROM read_parquet('{any_path}') WHERE split IN ('train', 'val', 'test') GROUP BY 1 ORDER BY 1").df()
    a["share of eligible rows"] = a.rows / a.rows.sum()
    out["active12"] = a
    zsum = " + ".join(f"(COALESCE(LEAD(cl_total, {k}) OVER w, 0) = 0)::INT" for k in range(1, 7))
    z = con.execute(f"""WITH p AS (SELECT provider_id, month, {zsum} AS zero_months FROM read_parquet('{panel}') WINDOW w AS (PARTITION BY provider_id ORDER BY month))
                        SELECT p.zero_months, COUNT(*) AS positives FROM read_parquet('{model_path}') m JOIN p USING (provider_id, month)
                        WHERE CAST(m.y AS INTEGER) = 1 AND m.split IN ('train', 'val', 'test') GROUP BY 1 ORDER BY 1""").df()
    z["share of positives"] = z.positives / z.positives.sum()
    out["horizon_zeros"] = z.rename(columns={"zero_months": "months with no published claims inside t+1..t+6"})
    return out


# ---------------------------------------------------------------------------------------------------------------------
def cell_audit(sp, panel, model_path, any_path, sample_pct, tmp_dir=None, n_neg=100000, seed=42):
    con = duckdb.connect()
    if tmp_dir:
        con.execute(f"SET temp_directory='{tmp_dir}'")
    cols = ["provider_id", "month", "split", "y", "y_exit", "cl_mean_12", "ratio_fut_base", "ndc_share_12", "active_12"]
    have = pq.ParquetFile(model_path).schema.names
    rows = pd.read_parquet(model_path, columns=[c for c in cols if c in have])
    rows = rows[rows.split.isin(["train", "val", "test"])].reset_index(drop=True)
    rows["month"] = pd.to_datetime(rows.month)
    rows["y"] = rows.y.astype(int)
    rows["onset"] = onset_mask(any_path, rows)
    rows["band"] = band(rows.cl_mean_12)
    con.register("rows_df", rows[["provider_id", "month"]])
    con.execute(f"""CREATE TABLE cells AS
        SELECT COALESCE(servicing_npi, billing_npi) AS provider_id, month, COUNT(*) AS n_cells, SUM(claim_lines) AS lines,
               SUM(claim_lines) FILTER (WHERE claim_lines < 24) AS l24, SUM(claim_lines) FILTER (WHERE claim_lines < 40) AS l40
        FROM read_parquet('{sp}')
        WHERE COALESCE(servicing_npi, billing_npi) IS NOT NULL AND month <= DATE '{DATA_END}' AND hash(COALESCE(servicing_npi, billing_npi)) % 100 < {sample_pct}
        GROUP BY 1, 2""")
    con.execute(f"""CREATE TABLE u AS
        SELECT p.provider_id, p.month, p.cl_hcpcs, COALESCE(c.n_cells, 0) AS n_cells, COALESCE(c.lines, 0) AS lines, COALESCE(c.l24, 0) AS l24, COALESCE(c.l40, 0) AS l40,
               p.n_hcpcs, p.n_billing
        FROM read_parquet('{panel}') p LEFT JOIN cells c USING (provider_id, month)""")
    lead = ", ".join(f"LEAD(lines, {k}) OVER w AS l{k}, LEAD(n_cells, {k}) OVER w AS c{k}, LEAD(n_hcpcs, {k}) OVER w AS h{k}, LEAD(n_billing, {k}) OVER w AS b{k}" for k in range(1, 7))
    wide = con.execute(f"""WITH w0 AS (SELECT provider_id, month, lines, n_cells, cl_hcpcs, n_hcpcs AS h0, n_billing AS b0,
                                  SUM(l24) OVER wb AS s24, SUM(l40) OVER wb AS s40, SUM(lines) OVER wb AS sl, SUM(n_cells) OVER wb AS sc,
                                  AVG(n_cells) OVER wb AS c_base, AVG(n_hcpcs) OVER wb AS h_base, AVG(n_billing) OVER wb AS b_base, AVG(lines) OVER wb AS l_base, {lead}
                                  FROM u WINDOW w AS (PARTITION BY provider_id ORDER BY month),
                                                wb AS (PARTITION BY provider_id ORDER BY month ROWS BETWEEN 11 PRECEDING AND CURRENT ROW))
                           SELECT w0.* FROM rows_df r JOIN w0 USING (provider_id, month)""").df()
    wide["month"] = pd.to_datetime(wide.month)
    d = rows.merge(wide, on=["provider_id", "month"], how="left")
    d["v24"], d["v40"] = d.s24 / d.sl.replace(0, np.nan), d.s40 / d.sl.replace(0, np.nan)
    d["cell_base"] = d.sl / d.sc.replace(0, np.nan)
    d["vbin"] = pd.cut(d.v24, V_BINS, labels=V_LABELS, right=False)
    out = {"check_hcpcs_lines": float((d.lines == d.cl_hcpcs).mean()), "rows": d}

    def rate(g):
        return pd.Series({"rows": len(g), "positives": int(g.y.sum()), "decline rate": g.y.mean(), "full-stop rate (y_exit)": g.y_exit.mean() if "y_exit" in g else np.nan,
                          "median baseline claim lines / month": g.cl_mean_12.median()})
    out["by_band"] = d.groupby("band", observed=True).apply(rate)
    ok = d.dropna(subset=["v24"])
    out["by_exposure"] = ok.groupby("vbin", observed=True).apply(rate)
    if "ndc_share_12" in ok:
        out["by_exposure_hcpcs_only"] = ok[ok.ndc_share_12 <= 0.2].groupby("vbin", observed=True).apply(rate)
    out["by_band_exposure"] = ok.assign(sensitive=np.where(ok.v24 >= 0.4, "v24 >= 40%", "v24 < 40%")).groupby(["band", "sensitive"], observed=True).apply(rate)
    q = ok.groupby("y")[["v24", "v40", "cell_base"]].quantile([0.25, 0.5, 0.75]).unstack()
    q.columns = [f"{a} p{int(b * 100)}" for a, b in q.columns]
    out["exposure_quantiles"] = q.rename(index={0: "no decline (y = 0)", 1: "decline (y = 1)"})
    lost = (d.cl_mean_12 * (1 - d.ratio_fut_base)).clip(lower=0).fillna(0) * d.y if "ratio_fut_base" in d else None
    if lost is not None:
        m = (d.v24 >= 0.4).values
        out["sensitive_share"] = pd.DataFrame({"share of rows": [m.mean()], "share of decline rows": [m[d.y.values == 1].mean()], "share of lost volume": [lost.values[m].sum() / lost.sum()]},
                                              index=["baseline year with >= 40% of claim lines in cells below 24 lines"])
    # profile around the origin: reported lines, cells, HCPCS codes, billing NPIs, cell size (relative to the baseline year)
    dd = d[d.l_base > 0]
    groups = {"declines (y = 1)": dd[dd.y == 1], "first-origin declines": dd[(dd.y == 1) & dd.onset], "no decline (sample)": dd[dd.y == 0].sample(min(n_neg, int((dd.y == 0).sum())), random_state=seed)}
    prof = []
    for g, x in groups.items():
        for k in range(0, 7):
            L, Cc = (x.lines if k == 0 else x[f"l{k}"]), (x.n_cells if k == 0 else x[f"c{k}"])
            Hk, Bk = (x.h0 if k == 0 else x[f"h{k}"]), (x.b0 if k == 0 else x[f"b{k}"])
            prof.append({"group": g, "k": k, "reported lines / baseline": (L / x.l_base).median(), "published cells / baseline": (Cc / x.c_base.replace(0, np.nan)).median(),
                         "HCPCS codes / baseline": (Hk / x.h_base.replace(0, np.nan)).median(), "billing NPIs / baseline": (Bk / x.b_base.replace(0, np.nan)).median(),
                         "share with no published claims": (L == 0).mean(), "claim lines per cell / baseline": ((L / Cc.replace(0, np.nan)) / x.cell_base).median()})
    out["profile"] = pd.DataFrame(prof)
    # how the disappearance looks: declines whose activity stays at zero in t+4..t+6
    z = d[(d.y == 1) & d.onset & (d.l4 == 0) & (d.l5 == 0) & (d.l6 == 0) & (d.l_base > 0)].copy()
    last_k = np.select([z.l3 > 0, z.l2 > 0, z.l1 > 0], [3, 2, 1], default=0)
    L_last = np.choose(last_k, [z.lines, z.l1, z.l2, z.l3])
    C_last = np.choose(last_k, [z.n_cells, z.c1, z.c2, z.c3])
    z["last_k"], z["ratio_last"], z["cell_last"] = last_k, L_last / z.l_base, L_last / np.where(C_last > 0, C_last, np.nan)
    z["type"] = np.where(z.ratio_last >= 0.5, "abrupt: last published month still >= 50% of baseline", "fading: last published month < 50% of baseline")
    z["near_floor"] = z.cell_last <= 24
    t = z.groupby("type").agg(declines=("y", "size"), median_ratio_last=("ratio_last", "median"), median_cell_lines=("cell_last", "median"), share_cells_le24=("near_floor", "mean")).reset_index()
    t["share of disappearing declines"] = t.declines / t.declines.sum()
    out["disappearance"] = t
    out["disappearance_by_band"] = z.groupby("band", observed=True).agg(declines=("y", "size"), share_abrupt=("type", lambda v: v.str.startswith("abrupt").mean()), median_cell_last=("cell_last", "median"),
                                                                         share_cells_le24=("near_floor", "mean"))
    out["disappearing"] = z
    return out


# ---------------------------------------------------------------------------------------------------------------------
def identifier_audit(sp, panel, d, tmp_dir=None, seed=42, ctrl_ratio=5):
    """Declines that stay at zero in t+4..t+6 (first-origin declines) vs matched non-declines (same month and size band, up to 5 per decline)."""
    pos = d[(d.y == 1) & d.onset & (d.l4 == 0) & (d.l5 == 0) & (d.l6 == 0) & (d.l_base > 0)][["provider_id", "month", "band", "l_base"]].assign(grp="decline, zero in t+4..t+6")
    cand = d[(d.y == 0) & d.onset & (d.l_base > 0)]
    cg = {k: g for k, g in cand.groupby(["month", "band"], observed=True)}
    rng = np.random.default_rng(seed)
    ctrl = []
    for key, n in pos.groupby(["month", "band"], observed=True).size().items():
        g = cg.get(key)
        if g is not None and len(g):
            ctrl.append(g.iloc[rng.choice(len(g), min(len(g), ctrl_ratio * n), replace=False)][["provider_id", "month", "band", "l_base"]].assign(grp="no decline (matched)"))
    ev = pd.concat([pos] + ctrl, ignore_index=True)
    ev["eid"] = np.arange(len(ev))
    con = duckdb.connect()
    if tmp_dir:
        con.execute(f"SET temp_directory='{tmp_dir}'")
    con.register("ev_df", ev[["eid", "provider_id", "month", "l_base"]])
    con.execute("CREATE TABLE ev AS SELECT eid, provider_id AS unit, CAST(month AS DATE) AS t, l_base FROM ev_df")
    con.execute(f"""CREATE TABLE evb AS
        WITH x AS (SELECT e.eid, s.billing_npi, SUM(s.claim_lines) AS l
                   FROM ev e JOIN read_parquet('{sp}') s ON COALESCE(s.servicing_npi, s.billing_npi) = e.unit
                        AND s.month BETWEEN e.t - INTERVAL 11 MONTH AND e.t
                   WHERE s.billing_npi IS NOT NULL GROUP BY 1, 2)
        SELECT eid, arg_max(billing_npi, l) AS b FROM x GROUP BY eid""")
    con.execute(f"""CREATE TABLE gb AS
        SELECT billing_npi AS b, COALESCE(servicing_npi, billing_npi) AS unit, month, SUM(claim_lines) AS lines
        FROM read_parquet('{sp}') WHERE billing_npi IN (SELECT DISTINCT b FROM evb) AND month <= DATE '{DATA_END}' GROUP BY 1, 2, 3""")
    con.execute(f"""CREATE TABLE ufm AS
        SELECT COALESCE(servicing_npi, billing_npi) AS unit, MIN(month) AS fm FROM read_parquet('{sp}')
        WHERE COALESCE(servicing_npi, billing_npi) IN (SELECT DISTINCT unit FROM gb) GROUP BY 1""")
    con.execute(f"""CREATE TABLE rs AS
        SELECT billing_npi AS unit, month, SUM(claim_lines) AS lines FROM read_parquet('{sp}')
        WHERE billing_npi IN (SELECT DISTINCT unit FROM ev) AND servicing_npi IS NOT NULL AND servicing_npi <> billing_npi GROUP BY 1, 2""")
    g = con.execute("""SELECT e.eid,
            SUM(CASE WHEN g.unit <> e.unit AND g.month BETWEEN e.t - INTERVAL 11 MONTH AND e.t THEN g.lines ELSE 0 END) / 12.0 AS g_before,
            SUM(CASE WHEN g.unit <> e.unit AND g.month BETWEEN e.t + INTERVAL 4 MONTH AND e.t + INTERVAL 6 MONTH THEN g.lines ELSE 0 END) / 3.0 AS g_after,
            SUM(CASE WHEN g.unit = e.unit AND g.month BETWEEN e.t - INTERVAL 11 MONTH AND e.t THEN g.lines ELSE 0 END) / 12.0 AS u_base,
            SUM(CASE WHEN g.unit <> e.unit AND f.fm BETWEEN e.t - INTERVAL 1 MONTH AND e.t + INTERVAL 3 MONTH
                          AND g.month BETWEEN e.t + INTERVAL 4 MONTH AND e.t + INTERVAL 6 MONTH THEN g.lines ELSE 0 END) / 3.0 AS new_after
        FROM ev e JOIN evb b USING (eid) JOIN gb g ON g.b = b.b AND g.month BETWEEN e.t - INTERVAL 11 MONTH AND e.t + INTERVAL 6 MONTH
        LEFT JOIN ufm f ON f.unit = g.unit GROUP BY 1""").df()
    r = con.execute("""SELECT e.eid, SUM(x.lines) / 3.0 AS rs_after FROM ev e JOIN rs x ON x.unit = e.unit AND x.month BETWEEN e.t + INTERVAL 4 MONTH AND e.t + INTERVAL 6 MONTH GROUP BY 1""").df()
    re = con.execute(f"""WITH q AS (SELECT provider_id, month, SUM(cl_total) OVER wf AS later, COUNT(*) OVER wf AS n_later FROM read_parquet('{panel}')
                                   WINDOW wf AS (PARTITION BY provider_id ORDER BY month ROWS BETWEEN 7 FOLLOWING AND 18 FOLLOWING))
                         SELECT e.eid, q.later, q.n_later FROM ev e JOIN q ON q.provider_id = e.unit AND q.month = e.t""").df()
    m = ev.merge(g, on="eid", how="left").merge(r, on="eid", how="left").merge(re, on="eid", how="left")
    m["rs_after"] = m.rs_after.fillna(0)
    m["has_group"] = m.g_before > 0
    m["group_ratio"] = m.g_after / m.g_before.replace(0, np.nan)
    m["successor_ratio"] = m.new_after / m.u_base.replace(0, np.nan)
    m["role_ratio"] = m.rs_after / m.l_base
    m["reappears"] = np.where(m.n_later == 12, (m.later > 0).astype(float), np.nan)
    rows = []
    for name, x in m.groupby("grp"):
        xg = x[x.has_group]
        rows.append({"group": name, "events": len(x), "billing NPI found": int(x.g_before.notna().sum()), "no other clinician in the billing group": float((~x.has_group & x.g_before.notna()).sum() / max(x.g_before.notna().sum(), 1)),
                     "group volume (others) after / before, median": xg.group_ratio.median(), "group volume ratio p10 / p90": f"{xg.group_ratio.quantile(0.1):.2f} / {xg.group_ratio.quantile(0.9):.2f}",
                     "share with group volume >= 80% of before": (xg.group_ratio >= 0.8).mean(), "share with group volume <= 30% of before": (xg.group_ratio <= 0.3).mean(),
                     "possible successor: new NPI in the group carries >= 50% of the baseline": (xg.successor_ratio >= 0.5).mean(),
                     "NPI bills for other clinicians afterwards (>= 50% of baseline)": (x.role_ratio >= 0.5).mean(), "reappears within t+7..t+18": x.reappears.mean(), "reappearance observable": int(x.reappears.notna().sum())})
    return pd.DataFrame(rows), m


# ---------------------------------------------------------------------------------------------------------------------
def plot_audit(res, facts, path):
    fig, ax = plt.subplots(2, 2, figsize=(13, 8.4))
    a = ax[0, 0]
    b = res["by_band"]
    a.bar(range(len(b)), b["decline rate"] * 100, color=C["blue"], label="decline rate")
    a.bar(np.arange(len(b)) + 0.0, b["full-stop rate (y_exit)"] * 100, color=C["orange"], width=0.45, label="no published claims at all in t+1..t+6")
    a.set(xticks=range(len(b)), xticklabels=b.index, title="Declines by baseline size", xlabel="baseline claim lines per month", ylabel="% of clinician-months")
    a.legend(fontsize=8)
    a = ax[0, 1]
    e = res["by_exposure"]
    a.bar(range(len(e)), e["decline rate"] * 100, color=C["aqua"])
    for i, n in enumerate(e["rows"]):
        a.text(i, 0.05, f"n={int(n):,}", ha="center", fontsize=7)
    a.set(xticks=range(len(e)), xticklabels=e.index, title="Declines by suppression exposure of the baseline year", xlabel="share of baseline claim lines in cells below 24 lines", ylabel="decline rate, %")
    a = ax[1, 0]
    p = res["profile"]
    for g, col, ls in (("first-origin declines", C["blue"], "-"), ("no decline (sample)", C["grey"], "--")):
        x = p[p.group == g]
        a.plot(x.k, x["reported lines / baseline"], color=col, ls=ls, marker="o", ms=3, label=f"{g}: reported claim lines")
        a.plot(x.k, x["published cells / baseline"], color=col, ls=ls, marker="s", ms=3, alpha=0.6, label=f"{g}: published cells")
    a.set(title="Around the origin (medians, relative to the baseline year)", xlabel="months after the origin (0 = origin)", ylabel="ratio", ylim=(0, 1.3))
    a.legend(fontsize=7)
    a = ax[1, 1]
    z = res["disappearing"]
    v = z.cell_last.dropna()
    a.hist(v.clip(upper=400), bins=np.logspace(np.log10(12), np.log10(400), 40), color=C["orange"])
    a.axvline(12, color="#444", ls=":")
    a.axvline(24, color=C["grey"], ls="--")
    a.set(xscale="log", title="Declines that end in zero: claim lines per cell in the last published month", xlabel="claim lines per published cell (log scale, 12 = publication floor, dashed = 24)", ylabel="declines")
    fig.text(0.01, -0.01, f"5% sample, model table. Cells below 12 claim lines are not published; a missing clinician-month is filled with 0. Floor of the source file: {int(facts['floor'].min_claim_lines.iloc[0])} claim lines / {int(facts['floor'].min_patients.iloc[0])} patients. "
             "Right panels: first-origin declines whose reported activity stays at zero in t+4..t+6.", fontsize=8, color="#444", wrap=True)
    fig.tight_layout()
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------------------------------------------------
def servicing_missing_audit(sp, d, tmp_dir=None, seed=42, ctrl_ratio=5):
    """Servicing NPIs do not change, but the unit falls back to the billing NPI when a row has no servicing NPI. If a billing group stops recording the servicing NPI, the clinician's unit
    vanishes although the activity continues under the group's billing NPI. For declines that stay at zero in t+4..t+6 (first-origin declines) and matched non-declines:
    lines of the clinician's main billing group WITHOUT servicing NPI before (t-11..t) and after (t+4..t+6), relative to the clinician's baseline."""
    d = d.assign(band=d.band.astype(str))
    pos = d[(d.y == 1) & d.onset & d.zero_late & (d.l_base > 0)][["provider_id", "month", "band", "l_base"]].assign(grp="decline, zero in t+4..t+6")
    cand = d[(d.y == 0) & d.onset & (d.l_base > 0)]
    cg = {k: g for k, g in cand.groupby(["month", "band"])}
    rng = np.random.default_rng(seed)
    ctrl = []
    for key, n in pos.groupby(["month", "band"]).size().items():
        g = cg.get(key)
        if g is not None and len(g):
            ctrl.append(g.iloc[rng.choice(len(g), min(len(g), ctrl_ratio * n), replace=False)][["provider_id", "month", "band", "l_base"]].assign(grp="no decline (matched)"))
    ev = pd.concat([pos] + ctrl, ignore_index=True)
    ev["eid"] = np.arange(len(ev))
    con = duckdb.connect()
    if tmp_dir:
        con.execute(f"SET temp_directory='{tmp_dir}'")
    con.register("ev_df", ev[["eid", "provider_id", "month", "l_base"]])
    con.execute("CREATE TABLE ev AS SELECT eid, provider_id AS unit, CAST(month AS DATE) AS t, l_base FROM ev_df")
    con.execute(f"""CREATE TABLE evb AS
        WITH x AS (SELECT e.eid, s.billing_npi, SUM(s.claim_lines) AS l
                   FROM ev e JOIN read_parquet('{sp}') s ON COALESCE(s.servicing_npi, s.billing_npi) = e.unit
                        AND s.month BETWEEN e.t - INTERVAL 11 MONTH AND e.t
                   WHERE s.billing_npi IS NOT NULL GROUP BY 1, 2)
        SELECT eid, arg_max(billing_npi, l) AS b FROM x GROUP BY eid""")
    con.execute(f"""CREATE TABLE gg AS
        SELECT billing_npi AS b, month, SUM(claim_lines) AS lines, SUM(claim_lines) FILTER (WHERE servicing_npi IS NULL) AS lines_null
        FROM read_parquet('{sp}') WHERE billing_npi IN (SELECT DISTINCT b FROM evb) AND month <= DATE '{DATA_END}' GROUP BY 1, 2""")
    q = con.execute("""SELECT e.eid,
            SUM(CASE WHEN g.month BETWEEN e.t - INTERVAL 11 MONTH AND e.t THEN COALESCE(g.lines_null, 0) ELSE 0 END) / 12.0 AS null_before,
            SUM(CASE WHEN g.month BETWEEN e.t + INTERVAL 4 MONTH AND e.t + INTERVAL 6 MONTH THEN COALESCE(g.lines_null, 0) ELSE 0 END) / 3.0 AS null_after,
            SUM(CASE WHEN g.month BETWEEN e.t - INTERVAL 11 MONTH AND e.t THEN g.lines ELSE 0 END) / 12.0 AS group_before
        FROM ev e JOIN evb b USING (eid) JOIN gg g ON g.b = b.b GROUP BY 1""").df()
    m = ev.merge(q, on="eid", how="left")
    m["null_share_group"] = m.null_before / m.group_before.replace(0, np.nan)
    m["null_gain"] = (m.null_after - m.null_before) / m.l_base
    rows = []
    for name, x in m.groupby("grp"):
        f = x[x.group_before.notna()]
        rows.append({"group": name, "events": len(x), "billing group found": len(f), "group records some lines without servicing NPI in the baseline year": float((f.null_before > 0).mean()),
                     "share of the group's baseline lines without servicing NPI, median": f.null_share_group.median(), "... mean": f.null_share_group.mean(),
                     "lines without servicing NPI after / clinician baseline, median": f.null_gain.median(), "share with gain >= 25% of the clinician's baseline": float((f.null_gain >= 0.25).mean()),
                     "share with gain >= 50%": float((f.null_gain >= 0.5).mean())})
    return pd.DataFrame(rows), m
