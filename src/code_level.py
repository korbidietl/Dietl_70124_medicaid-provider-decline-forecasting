"""Code level: does suppression remove single HCPCS codes while the others hold, or do the codes of a clinician decline together? (notebook 30)

Cells of the source file: servicing NPI (unit) x billing NPI x HCPCS code x month; a cell is published only with >= 12 claim lines. A clinician-month with several codes (or several
billing NPIs) has several cells, each of which can drop below the floor on its own.
Panels:
  1 how many codes a clinician-month bills (share of clinician-months and of claim lines)
  2 what-if: if the true activity of a clinician-month fell to a fraction f in every cell, which share of the baseline would still be published (cells below 12 lines vanish), by number of codes
  3 what-if: share of clinician-months for which a true decline to f would already be PUBLISHED as a drop of 70% or more (the label threshold), by number of codes
  4 observed: share of the codes of the origin month that are still published k months later (first-origin declines vs a sample of non-declines; clinician-months with >= 2 codes)
  5 observed: joint behaviour of the two largest codes in t+4..t+6 (gone = no published lines in the three months)
  6 observed: for declines whose codes are all gone by t+6, the spread between the first and the last code that disappears
5% sample; origin rows of notebook 27 (first-origin declines = y = 1 and previous month not positive; non-decline sample = y = 0, first-origin rows).
"""
import duckdb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.target_eda import C

DATA_END = "2024-10-01"
GROUPS = ["1", "2", "3-5", "6+"]
FGRID = np.round(np.arange(0.10, 1.0001, 0.05), 2)
FLOOR = 12


def _grp(n):
    return pd.cut(n, [0, 1, 2, 5, np.inf], labels=GROUPS)


def code_level_audit(sp, panel_path, cat_path, sample_pct, tmp_dir=None, n_neg=40000, seed=42):
    cat = pd.read_parquet(cat_path, columns=["provider_id", "month", "y", "onset"])
    cat["month"] = pd.to_datetime(cat.month)
    dec = cat[(cat.y == 1) & cat.onset]
    neg = cat[(cat.y == 0) & cat.onset].sample(n_neg, random_state=seed)
    S = pd.concat([dec.assign(grp="first-origin declines"), neg.assign(grp="no decline (sample)")], ignore_index=True)
    S["eid"] = np.arange(len(S))
    con = duckdb.connect()
    if tmp_dir:
        con.execute(f"SET temp_directory='{tmp_dir}'")
    con.register("s_df", S[["eid", "provider_id", "month", "grp"]])
    con.execute("CREATE TABLE s AS SELECT eid, provider_id AS unit, CAST(month AS DATE) AS t, grp FROM s_df")
    con.execute(f"""CREATE TABLE c5 AS
        SELECT COALESCE(servicing_npi, billing_npi) AS unit, month, billing_npi AS b, hcpcs, claim_lines AS lines
        FROM read_parquet('{sp}')
        WHERE COALESCE(servicing_npi, billing_npi) IS NOT NULL AND month <= DATE '{DATA_END}' AND hash(COALESCE(servicing_npi, billing_npi)) % 100 < {sample_pct}""")
    con.execute("CREATE TABLE uc AS SELECT unit, month, hcpcs, SUM(lines) AS lines FROM c5 GROUP BY 1, 2, 3")
    con.execute("CREATE TABLE oc AS SELECT s.eid, u.hcpcs, u.lines AS l0 FROM s JOIN uc u ON u.unit = s.unit AND u.month = s.t")
    joins = " ".join(f"LEFT JOIN uc u{k} ON u{k}.unit = s.unit AND u{k}.hcpcs = oc.hcpcs AND u{k}.month = CAST(s.t + INTERVAL {k} MONTH AS DATE)" for k in range(1, 7))
    cols = ", ".join(f"COALESCE(u{k}.lines, 0) AS l{k}" for k in range(1, 7))
    q = con.execute(f"SELECT oc.eid, s.grp, oc.hcpcs, oc.l0, {cols} FROM oc JOIN s ON s.eid = oc.eid {joins}").df()
    cells = con.execute("""SELECT s.eid, c.lines FROM s JOIN c5 c ON c.unit = s.unit AND c.month = s.t WHERE s.grp = 'no decline (sample)'""").df()
    um = con.execute(f"SELECT n_hcpcs, cl_hcpcs FROM read_parquet('{panel_path}') WHERE cl_hcpcs > 0 AND n_hcpcs > 0").df()
    out = {"n_events": S.groupby("grp").size().to_frame("events")}

    # 1 number of codes
    um["g"] = pd.cut(um.n_hcpcs, [0, 1, 2, 3, 5, 10, 20, np.inf], labels=["1", "2", "3", "4-5", "6-10", "11-20", "> 20"])
    t1 = um.groupby("g", observed=True).agg(unit_months=("n_hcpcs", "size"), lines=("cl_hcpcs", "sum"))
    t1["share of clinician-months"] = t1.unit_months / t1.unit_months.sum()
    t1["share of claim lines"] = t1.lines / t1.lines.sum()
    out["codes_per_month"] = t1
    # 2 / 3 what-if
    ncodes = q.groupby("eid").hcpcs.nunique()
    cells["g"] = cells.eid.map(_grp(ncodes).astype(object))
    tot = cells.groupby("eid").lines.sum()
    g_of = cells.drop_duplicates("eid").set_index("eid").g
    rows = []
    for f in FGRID:
        pub = (cells.lines * f).where(cells.lines * f >= FLOOR, 0).groupby(cells.eid).sum() / tot
        for g in GROUPS:
            r = pub[g_of.reindex(pub.index) == g]
            rows.append({"f": f, "codes": g, "median published share": r.median(), "share published as a drop of 70% or more": float((r <= 0.3).mean()), "clinician-months": len(r)})
    out["what_if"] = pd.DataFrame(rows)
    # 4 persistence of the origin-month codes
    q["multi"] = q.eid.map(ncodes) >= 2
    qm = q[q.multi]
    pers = []
    for grp, x in qm.groupby("grp"):
        for k in range(0, 7):
            col = "l0" if k == 0 else f"l{k}"
            share = (x[col] > 0).groupby(x.eid).mean()
            pers.append({"group": grp, "k": k, "share of the origin-month codes still published": share.mean(), "clinician-months": len(share)})
    out["persistence"] = pd.DataFrame(pers)
    # 5 joint behaviour of the two largest codes
    q["late"] = q.l4 + q.l5 + q.l6
    qs = qm.assign(late=qm.l4 + qm.l5 + qm.l6).sort_values(["eid", "l0"], ascending=[True, False])
    qs["rank"] = qs.groupby("eid").cumcount()
    A, B = qs[qs["rank"] == 0].set_index("eid"), qs[qs["rank"] == 1].set_index("eid")
    j = pd.DataFrame({"grp": A.grp, "A_gone": A.late == 0, "B_gone": B.late.reindex(A.index) == 0}).dropna()
    j["state"] = np.select([j.A_gone & j.B_gone, j.A_gone, j.B_gone], ["both gone", "largest code gone only", "second code gone only"], default="both still published")
    t5 = pd.crosstab(j.grp, j.state, normalize="index")
    t5["P(second gone | largest gone)"] = j[j.A_gone].groupby("grp").B_gone.mean()
    t5["P(largest gone | second gone)"] = j[j.B_gone].groupby("grp").A_gone.mean()
    t5["clinician-months"] = j.groupby("grp").size()
    out["joint"] = t5
    # 6 spread between first and last code loss (declines whose codes are all gone by t+6)
    g = q[(q.grp == "first-origin declines") & q.multi].copy()
    L = g[[f"l{k}" for k in range(1, 7)]].values
    absent_from = np.full(len(g), 99)
    for k in range(6, 0, -1):                                         # first month k from which the code is absent until t+6
        absent_from = np.where((L[:, k - 1:] == 0).all(axis=1), k, absent_from)
    g["gone_k"] = absent_from
    per = g.groupby("eid").gone_k.agg(first="min", last="max")
    per = per[per["last"] < 99]
    per["gap"] = per["last"] - per["first"]
    out["spread"] = per.gap.value_counts(normalize=True).sort_index().rename("share of declines with all codes gone").to_frame().join(per.gap.value_counts().sort_index().rename("declines"))
    out["spread_n"] = len(per)
    return out


def plot_code_level(o, path):
    fig, ax = plt.subplots(2, 3, figsize=(17, 9))
    cols = {"1": C["grey"], "2": C["orange"], "3-5": C["aqua"], "6+": C["blue"]}
    t = o["codes_per_month"]
    a = ax[0, 0]
    x = np.arange(len(t))
    a.bar(x - 0.2, t["share of clinician-months"] * 100, width=0.4, color=C["blue"], label="share of clinician-months")
    a.bar(x + 0.2, t["share of claim lines"] * 100, width=0.4, color=C["orange"], label="share of claim lines")
    a.set(xticks=x, xticklabels=t.index, title="1  How many HCPCS codes a clinician-month bills", xlabel="distinct codes in the month", ylabel="%")
    a.legend(fontsize=8)
    w = o["what_if"]
    for a, col, ttl, yl in ((ax[0, 1], "median published share", "2  What-if: published share of the baseline", "published share (median)"),
                             (ax[0, 2], "share published as a drop of 70% or more", "3  What-if: looks like a drop of 70% or more", "share of clinician-months")):
        for g in GROUPS:
            x = w[w.codes == g]
            a.plot(x.f, x[col], color=cols[g], marker="o", ms=3, label=f"{g} code(s)")
        a.set(title=ttl, xlabel="true remaining activity f (every cell shrinks to f of its size)", ylabel=yl)
        a.legend(fontsize=8)
    ax[0, 1].plot([0, 1], [0, 1], color="#444", ls=":", lw=1)
    a = ax[1, 0]
    p = o["persistence"]
    for grp, col in (("first-origin declines", C["blue"]), ("no decline (sample)", C["grey"])):
        x = p[p.group == grp]
        a.plot(x.k, x["share of the origin-month codes still published"] * 100, color=col, marker="o", label=f"{grp} (n = {int(x['clinician-months'].iloc[0]):,})")
    a.set(title="4  Codes of the origin month still published (clinician-months with 2+ codes)", xlabel="months after the origin", ylabel="% of the origin-month codes")
    a.legend(fontsize=8)
    a = ax[1, 1]
    j = o["joint"]
    states = ["both still published", "second code gone only", "largest code gone only", "both gone"]
    cc = [C["grey"], C["yellow"], C["orange"], C["blue"]]
    bottom = np.zeros(len(j))
    for s, c in zip(states, cc):
        v = j[s].values * 100 if s in j else np.zeros(len(j))
        a.bar(range(len(j)), v, bottom=bottom, color=c, label=s)
        bottom += v
    a.set(xticks=range(len(j)), xticklabels=[s.replace(" (", chr(10) + "(") for s in j.index], title="5  The two largest codes in t+4..t+6", ylabel="% of clinician-months")
    a.legend(fontsize=7, loc="lower right")
    a = ax[1, 2]
    s = o["spread"]
    a.bar(s.index.astype(int), s.iloc[:, 0] * 100, color=C["aqua"])
    a.set(title=f"6  Declines with all codes gone by t+6 (n = {o['spread_n']:,}): spread between first and last code lost", xlabel="months between the first and the last code that disappears", ylabel="% of declines")
    fig.text(0.01, -0.01, "5% sample. A cell (servicing NPI x billing NPI x code x month) is published only with >= 12 claim lines. Panels 2-3 are what-ifs (uniform shrinkage, cells below 12 lines vanish), "
             "panels 4-6 show observed code behaviour around the origin.", fontsize=8, color="#444")
    fig.tight_layout()
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
