"""Sector split of the COVID-window bump in decline onsets and of claim lines (notebook 26, section 26c).

Sector = clinician's primary NPPES taxonomy code (taxonomy_code_full of features_nppes), grouped by NUCC code prefix (SECTOR_RULES, first match wins).
This is a hand-made grouping, not a validated classification: the summary lists the most frequent taxonomy families inside every sector so it can be checked.
Clinicians without NPPES taxonomy (blank records) = 'Unknown'; sectors with fewer clinicians than MIN_N in the model table = 'Other'.
Claims: claim lines (HCPCS + NDC, original unadjusted table activity_unit) summed per sector and month, indexed to the mean of Jan-Feb 2020 = 100.
Onsets: same definition as target_eda.episodes (y turns 0 to 1 between consecutive eligible origin months), split by sector.
"""
import duckdb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.target_eda import C, mark_time

SECTOR_RULES = [
    ("Dental", ["122", "124", "125", "126"]),
    ("Behavioral health", ["2084P", "103", "104", "101Y", "261QM08"]),
    ("Therapy / rehab (PT, OT, speech)", ["225", "235"]),
    ("Elective / procedural specialists", ["207X", "207W", "207N", "207Y", "207T", "2082", "2086", "2088", "208C", "208G", "152W", "213E"]),
    ("Primary care (MD/DO, NP, PA)", ["207Q", "207R", "208D", "2080", "363L", "363A"]),
    ("Home & community care", ["251", "253", "374"]),
    ("Pharmacy, lab, DME, transport", ["3336", "332", "291", "341", "343"]),
    ("Clinics, hospitals, facilities", ["261Q", "281", "282", "283", "311"]),
]
MIN_N = 150
LO, HI = pd.Timestamp("2019-07-01"), pd.Timestamp("2020-12-01")            # plotted window
COVID_FLAG = (pd.Timestamp("2019-09-01"), pd.Timestamp("2021-05-01"))       # panel flag covid_window: window t-11..t+6 touches Mar-Jun 2020
PALETTE = [C["blue"], C["orange"], C["aqua"], C["yellow"], C["magenta"], "#7a4fd1", "#00a3b8", "#a05a2c", "#2e2e2e", C["grey"]]


def sector_case(col):
    whens = []
    for name, prefixes in SECTOR_RULES:
        cond = " OR ".join(f"{col} LIKE '{p}%'" for p in prefixes)
        whens.append(f"WHEN {cond} THEN '{name}'")
    return f"CASE WHEN {col} IS NULL THEN 'Unknown (no NPPES taxonomy)' " + " ".join(whens) + " ELSE 'Other' END"


def sector_analysis(act_path, nppes_path, any_path):
    con = duckdb.connect()
    con.execute(f"""CREATE TABLE sec AS SELECT provider_id, taxonomy_code_full AS t, SUBSTR(taxonomy_code_full, 1, 4) AS t4,
                    {sector_case('taxonomy_code_full')} AS sector FROM read_parquet('{nppes_path}')""")
    prov = con.execute(f"""SELECT DISTINCT a.provider_id, COALESCE(s.sector, 'Unknown (no NPPES taxonomy)') AS sector, s.t4
                           FROM read_parquet('{any_path}') a LEFT JOIN sec s USING (provider_id)""").df()
    n_by = prov.sector.value_counts()
    small = n_by[(n_by < MIN_N) & (~n_by.index.str.startswith("Unknown"))].index.tolist()
    remap = {s: "Other" for s in small}
    prov["sector"] = prov.sector.replace(remap)
    n_by = prov.sector.value_counts()
    order = n_by.index.tolist()
    # --- claims by sector and month (all sampled clinicians of the activity table)
    cl = con.execute(f"""SELECT COALESCE(s.sector, 'Unknown (no NPPES taxonomy)') AS sector, a.month, SUM(a.cl_total) AS cl
                         FROM read_parquet('{act_path}') a LEFT JOIN sec s USING (provider_id) GROUP BY 1, 2""").df()
    cl["sector"] = cl.sector.replace(remap)
    cl["month"] = pd.to_datetime(cl.month)
    cl = cl.groupby(["sector", "month"], as_index=False).cl.sum()
    base = cl[cl.month.isin([pd.Timestamp("2020-01-01"), pd.Timestamp("2020-02-01")])].groupby("sector").cl.mean()
    cl["index"] = cl.cl / cl.sector.map(base) * 100
    # --- onsets by sector and origin month (definition of target_eda.episodes)
    on = con.execute(f"""WITH b AS (SELECT provider_id, month, CAST(y AS INTEGER) AS y, LAG(month) OVER w AS m_prev, LAG(CAST(y AS INTEGER)) OVER w AS y_prev
                                    FROM read_parquet('{any_path}') WINDOW w AS (PARTITION BY provider_id ORDER BY month)),
                              c AS (SELECT *, (m_prev IS NOT NULL AND month = CAST(m_prev + INTERVAL 1 MONTH AS DATE)) AS consec FROM b)
                         SELECT COALESCE(s.sector, 'Unknown (no NPPES taxonomy)') AS sector, c.month,
                                COUNT(*) FILTER (WHERE consec AND y_prev = 0) AS at_risk,
                                COUNT(*) FILTER (WHERE consec AND y_prev = 0 AND y = 1) AS onsets
                         FROM c LEFT JOIN sec s USING (provider_id) GROUP BY 1, 2""").df()
    on["sector"] = on.sector.replace(remap)
    on["month"] = pd.to_datetime(on.month)
    on = on.groupby(["sector", "month"], as_index=False)[["at_risk", "onsets"]].sum()
    on["rate"] = on.onsets / on.at_risk.replace(0, np.nan)
    # --- per-sector summary
    jf = on[on.month.isin([pd.Timestamp("2020-01-01"), pd.Timestamp("2020-02-01")])].groupby("sector")[["onsets", "at_risk"]].sum()
    out = on[(on.month < COVID_FLAG[0]) | (on.month > COVID_FLAG[1])].groupby("sector")[["onsets", "at_risk"]].sum()
    rows = []
    for s in order:
        c = cl[cl.sector == s].set_index("month")["index"]
        rows.append({"sector": s, "clinicians": int(n_by[s]),
                     "onset rate Jan-Feb 2020 %": jf.onsets[s] / jf.at_risk[s] * 100 if s in jf.index and jf.at_risk[s] else np.nan,
                     "onset rate outside COVID window %": out.onsets[s] / out.at_risk[s] * 100 if s in out.index and out.at_risk[s] else np.nan,
                     "claims index Apr 2020 (Jan-Feb = 100)": c.get(pd.Timestamp("2020-04-01"), np.nan),
                     "claims index Jul 2020": c.get(pd.Timestamp("2020-07-01"), np.nan),
                     "share of Jan-Feb 2020 onsets %": jf.onsets[s] / jf.onsets.sum() * 100 if s in jf.index else np.nan,
                     "share of at-risk Jan-Feb 2020 %": jf.at_risk[s] / jf.at_risk.sum() * 100 if s in jf.index else np.nan})
    summ = pd.DataFrame(rows)
    summ["rate ratio (Jan-Feb / outside)"] = summ["onset rate Jan-Feb 2020 %"] / summ["onset rate outside COVID window %"]
    tot_jf, tot_out = jf.sum(), out.sum()
    allrow = {"sector": "All clinicians", "clinicians": int(n_by.sum()), "onset rate Jan-Feb 2020 %": tot_jf.onsets / tot_jf.at_risk * 100,
              "onset rate outside COVID window %": tot_out.onsets / tot_out.at_risk * 100}
    # --- mapping check: most frequent taxonomy families per sector
    chk = (prov.dropna(subset=["t4"]).groupby("sector").t4.apply(lambda v: ", ".join(f"{k} ({n})" for k, n in v.value_counts().head(5).items())).rename("top taxonomy families (n)"))
    chk = pd.concat([n_by.rename("clinicians"), chk], axis=1).reindex(order).reset_index().rename(columns={"index": "sector"})
    return {"claims": cl, "onsets": on, "summary": summ, "all": allrow, "map_check": chk, "order": order, "n": n_by}


def plot_sectors(res, path):
    cl, on, order, n = res["claims"], res["onsets"], res["order"], res["n"]
    col = {s: PALETTE[i % len(PALETTE)] for i, s in enumerate(order)}
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.6), gridspec_kw={"width_ratios": [1.2, 1.2, 1]})
    for s in order:
        d = cl[(cl.sector == s) & (cl.month >= LO) & (cl.month <= HI)]
        ax[0].plot(d.month, d["index"], color=col[s], label=f"{s} (n={n[s]:,})", lw=1.8)
        d = on[(on.sector == s) & (on.month >= LO) & (on.month <= HI)]
        ax[1].plot(d.month, d.rate * 100, color=col[s], lw=1.8)
    for a in ax[:2]:
        mark_time(a)
        a.set_xlim(LO, HI)
        a.tick_params(axis="x", labelrotation=45)
    ax[0].axhline(100, color="#444", lw=0.8, ls=":")
    ax[0].set(title="Claim lines per sector (Jan-Feb 2020 = 100)", ylabel="index")
    ax[1].set(title="Decline onset rate per sector, by origin month", ylabel="% of clinicians with y = 0 the month before")
    s = res["summary"]
    y = np.arange(len(s) + 1)[::-1]
    names = list(s.sector) + ["All clinicians"]
    out = list(s["onset rate outside COVID window %"]) + [res["all"]["onset rate outside COVID window %"]]
    jf = list(s["onset rate Jan-Feb 2020 %"]) + [res["all"]["onset rate Jan-Feb 2020 %"]]
    ax[2].barh(y + 0.2, out, height=0.4, color=C["grey"], label="outside COVID window (before Sep 2019 / after May 2021)")
    ax[2].barh(y - 0.2, jf, height=0.4, color=C["orange"], label="origins Jan-Feb 2020")
    ax[2].set(yticks=y, yticklabels=[x.replace(" (", "\n(") for x in names], title="Onset rate: Jan-Feb 2020 vs. normal months", xlabel="% per origin month")
    ax[2].tick_params(axis="y", labelsize=7.5)
    ax[2].legend(loc="upper right", fontsize=7.5)
    h, l = ax[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, fontsize=8, bbox_to_anchor=(0.36, -0.12))
    fig.text(0.01, -0.17, "Sector = primary NPPES taxonomy grouped by code prefix (own grouping, see summary for the families inside each sector). Shaded: Mar-Jun 2020; train / val / test windows tinted. "
             "Original (unadjusted) data; 5% sample.", fontsize=8, color="#444")
    fig.tight_layout()
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
