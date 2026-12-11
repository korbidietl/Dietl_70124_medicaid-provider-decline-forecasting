"""EDA of the target and of revocations on the CURRENT setup (servicing NPI, floor 50; notebook 26).

Data: model_table_any{TAG}.parquet = all eligible origins with a defined target (also origins that are already falling, so decline episodes stay unbroken).
Definitions
  consecutive origins = same clinician, adjacent calendar months, both eligible rows
  episode             = maximal run of consecutive y = 1 origins; onset ('0 to 1 switch') = an episode whose preceding consecutive row has y = 0
                        (episodes at a clinician's first row or after a gap are 'not observed from the start')
  labels overlap (y at t covers t+1..t+6), so the run length is NOT the duration of the decline
Revocation check: stored scores of a model (validation and test origins that are healthy at t = onset gate); flagged = top 10% of the risk score within an origin month.
"""
import duckdb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

C = {"blue": "#2a78d6", "orange": "#eb6834", "aqua": "#1baf7a", "yellow": "#eda100", "magenta": "#e87ba4", "grey": "#8c8c8c"}
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e6e6",
                     "grid.linewidth": 0.6, "axes.axisbelow": True, "font.size": 9, "axes.titlesize": 10, "axes.titleweight": "bold",
                     "axes.titlelocation": "left", "legend.frameon": False, "lines.linewidth": 2})
GATE = 0.8                                   # onset gate of notebook 01: trend_3_12 >= 0.8 (healthy at t)
MONTH_NAMES = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def mark_time(ax):
    ax.axvspan(pd.Timestamp("2020-03-01"), pd.Timestamp("2020-06-30"), color="#d9d9d9", alpha=0.5, lw=0)
    for (a, b), col in [(("2019-01-01", "2021-06-30"), C["blue"]), (("2022-01-01", "2022-12-31"), C["orange"]), (("2023-07-01", "2024-04-30"), C["aqua"])]:
        ax.axvspan(pd.Timestamp(a), pd.Timestamp(b), color=col, alpha=0.06, lw=0)


def wilson(k, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return centre - half, centre + half


# ---------------------------------------------------------------------------------------------------------------------
def episodes(any_path):
    """Per-month onset table, episode table, per-clinician onset counts and consistency checks."""
    con = duckdb.connect()
    con.execute(f"""CREATE OR REPLACE TABLE base AS
    WITH b AS (SELECT provider_id, month, CAST(y AS INTEGER) AS y, trend_3_12,
                      LAG(month) OVER w AS m_prev, LAG(CAST(y AS INTEGER)) OVER w AS y_prev
               FROM read_parquet('{any_path}') WINDOW w AS (PARTITION BY provider_id ORDER BY month)),
         c AS (SELECT *, (m_prev IS NOT NULL AND month = CAST(m_prev + INTERVAL 1 MONTH AS DATE)) AS consec FROM b),
         d AS (SELECT *, CASE WHEN y = 1 AND NOT (consec AND y_prev = 1) THEN 1 ELSE 0 END AS run_start FROM c)
    SELECT *, SUM(run_start) OVER (PARTITION BY provider_id ORDER BY month ROWS UNBOUNDED PRECEDING) AS run_id FROM d""")
    mo = con.execute("""SELECT month, COUNT(*) AS rows, COUNT(*) FILTER (WHERE y = 1) AS y1_rows,
                               COUNT(*) FILTER (WHERE consec AND y_prev = 0) AS at_risk,
                               COUNT(*) FILTER (WHERE consec AND y_prev = 0 AND y = 1) AS onsets
                        FROM base GROUP BY month ORDER BY month""").df()
    ep = con.execute("""SELECT provider_id, run_id, MIN(month) AS start, COUNT(*) AS length,
                               MAX(CASE WHEN run_start = 1 THEN (consec AND y_prev = 0)::INT END) AS switch,
                               MAX(CASE WHEN run_start = 1 THEN trend_3_12 END) AS start_trend
                        FROM base WHERE y = 1 GROUP BY provider_id, run_id""").df()
    n_prov = con.execute("SELECT COUNT(DISTINCT provider_id) FROM base").fetchone()[0]
    n_rows, n_y1 = int(mo.rows.sum()), int(mo.y1_rows.sum())
    sw = ep[ep.switch == 1].groupby("provider_id").size()
    pos_prov = ep.provider_id.nunique()
    dist = pd.DataFrame({"onsets": ["0", "1", "2", "3", "4+"]})
    cap = lambda s: pd.concat([s.clip(upper=4)]).value_counts().reindex(range(1, 5), fill_value=0)
    c_sw = cap(sw)
    dist["all clinicians"] = [n_prov - len(sw)] + c_sw.tolist()
    dist["ever positive"] = [pos_prov - len(sw)] + c_sw.tolist()
    dist["share all"] = dist["all clinicians"] / dist["all clinicians"].sum()
    dist["share ever positive"] = dist["ever positive"] / dist["ever positive"].sum()
    ep["calendar"] = pd.to_datetime(ep.start).dt.month
    cal = mo.assign(cm=pd.to_datetime(mo.month).dt.month).groupby("cm")[["onsets", "at_risk"]].sum()
    cal["rate"] = cal.onsets / cal.at_risk
    checks = [f"rows {n_rows:,}, y = 1 rows {n_y1:,} ({n_y1 / n_rows:.2%}); sum of episode lengths {int(ep.length.sum()):,}: {n_y1 == int(ep.length.sum())}",
              f"onsets by origin month {int(mo.onsets.sum()):,} = switch episodes {int((ep.switch == 1).sum()):,}: {int(mo.onsets.sum()) == int((ep.switch == 1).sum())}",
              f"onsets per clinician sum {int(sw.sum()):,} = switch episodes: {int(sw.sum()) == int((ep.switch == 1).sum())}"]
    stats = {"clinicians": n_prov, "ever positive": pos_prov, "episodes": len(ep), "switch episodes (0 to 1 observed)": int((ep.switch == 1).sum()),
             "episodes not observed from the start": int((ep.switch == 0).sum()),
             "episode length median / mean / share 1 month / share > 6 months": f"{ep.length.median():.0f} / {ep.length.mean():.2f} / {(ep.length == 1).mean():.1%} / {(ep.length > 6).mean():.1%}",
             f"share of switch episodes healthy at the first origin (trend_3_12 >= {GATE})": f"{(ep[ep.switch == 1].start_trend >= GATE).mean():.1%}",
             "onsets per clinician among ever positive: mean": f"{(sw.sum() / pos_prov):.2f}"}
    return {"month": mo, "episodes": ep, "dist": dist, "calendar": cal, "checks": checks, "stats": stats}


def plot_timing(r, path):
    mo, cal = r["month"], r["calendar"]
    fig, ax = plt.subplots(1, 3, figsize=(15, 3.8), gridspec_kw={"width_ratios": [1.3, 1.3, 1]})
    m = pd.to_datetime(mo.month)
    ax[0].bar(m, mo.onsets, width=25, color=C["blue"])
    mark_time(ax[0])
    ax[0].set(title="Decline onsets (y turns 0 to 1) per origin month", ylabel="clinicians")
    ax[1].plot(m, mo.onsets / mo.at_risk.replace(0, np.nan) * 100, color=C["orange"])
    mark_time(ax[1])
    ax[1].set(title="Onset rate (share of clinicians with y = 0 the month before)", ylabel="%")
    ax[2].bar(range(1, 13), cal.rate.reindex(range(1, 13)) * 100, color=C["aqua"])
    ax[2].set(title="Onset rate by calendar month of the origin", ylabel="%", xticks=range(1, 13), xticklabels=MONTH_NAMES)
    ax[2].tick_params(axis="x", labelrotation=60)
    fig.text(0.01, -0.02, "Shaded: Mar-Jun 2020; train / validation / test origin windows tinted blue / orange / green. Label horizon: the 6 months after the origin.",
             fontsize=8, color="#444")
    fig.tight_layout()
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def plot_episodes(r, path):
    d, ep = r["dist"], r["episodes"]
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    x = np.arange(len(d))
    ax[0].bar(x - 0.2, d["share ever positive"] * 100, width=0.4, color=C["blue"], label="clinicians with at least one decline")
    ax[0].bar(x + 0.2, d["share all"] * 100, width=0.4, color=C["grey"], label="all clinicians")
    ax[0].set(title="Number of 0-to-1 switches per clinician", xlabel="switches in the observed period", ylabel="% of clinicians", xticks=x, xticklabels=d.onsets)
    ax[0].legend()
    ln = ep.length.clip(upper=12).value_counts().sort_index()
    ax[1].bar(ln.index, ln.values / ln.sum() * 100, color=C["orange"])
    ax[1].set(title="Length of a decline episode (consecutive positive origin months)", xlabel="months in a row (12 = 12 or more)", ylabel="% of episodes", xticks=range(1, 13))
    ax[1].axvline(6.5, color=C["grey"], ls=":")
    ax[1].text(0.97, 0.95, f"median {ep.length.median():.0f}, mean {ep.length.mean():.1f}\nsingle month {(ep.length == 1).mean():.0%}\nlonger than 6: {(ep.length > 6).mean():.0%}",
               transform=ax[1].transAxes, ha="right", va="top", fontsize=9)
    fig.text(0.01, -0.03, "Run length = number of consecutive origins with y = 1 (each label covers 6 future months).",
             fontsize=8, color="#444")
    fig.tight_layout()
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------------------------------------------------
def revocation_check(any_path, score_path, data_start="2018-12-01", data_end="2024-10-01", top=0.10):
    """Do clinicians whose Medicare enrollment is revoked get flagged by the decline score before the revocation date?"""
    con = duckdb.connect()
    d = con.execute(f"""SELECT provider_id, month, CAST(y AS INTEGER) AS y, first_revocation, CAST(revoked_in_horizon AS INTEGER) AS rev_h
                        FROM read_parquet('{any_path}')""").df()
    d["month"] = pd.to_datetime(d.month)
    sc = pd.read_parquet(score_path)[["provider_id", "month", "score"]]
    sc["month"] = pd.to_datetime(sc.month)
    d = d.merge(sc, on=["provider_id", "month"], how="left")
    d["scored"] = d.score.notna()
    d["pct"] = d.groupby("month").score.rank(pct=True)
    d["flag"] = d.pct >= 1 - top
    rev = d[d.first_revocation.notna()].groupby("provider_id").first_revocation.first().to_frame()
    rev["rev_month"] = pd.to_datetime(rev.first_revocation).dt.to_period("M").dt.to_timestamp()
    win = rev[(rev.rev_month >= pd.Timestamp(data_start)) & (rev.rev_month <= pd.Timestamp(data_end))]
    dr = d[d.provider_id.isin(win.index)].merge(win[["rev_month"]], left_on="provider_id", right_index=True)
    dr["lead"] = (dr.rev_month.dt.year - dr.month.dt.year) * 12 + (dr.rev_month.dt.month - dr.month.dt.month)
    pre = dr[dr.lead.between(1, 12)]
    pre_sc = pre[pre.scored]
    fl = pre_sc[pre_sc.flag]
    n = {"revoked clinicians with an eligible origin (any time)": len(rev), "revocation date within the data period": len(win),
         "eligible origin in the 12 months before revocation": pre.provider_id.nunique(),
         "scored origin before revocation (healthy at t, val / test period)": pre_sc.provider_id.nunique(),
         "flagged at least once (top 10% of the month)": fl.provider_id.nunique()}
    for k in (1, 3, 6):
        n[f"flagged at least {k} month(s) before revocation"] = fl[fl.lead >= k].provider_id.nunique()
    den = n["scored origin before revocation (healthy at t, val / test period)"]
    funnel = pd.DataFrame({"stage": list(n), "clinicians": list(n.values())})
    funnel["share of scored"] = [np.nan] * 4 + [v / den if den else np.nan for v in list(n.values())[4:]]
    ci = [wilson(v, den) if (i >= 4 and den) else (np.nan, np.nan) for i, v in enumerate(n.values())]
    funnel["wilson_low"], funnel["wilson_high"] = [c[0] for c in ci], [c[1] for c in ci]
    by_lead = pre_sc.groupby("lead").pct.agg(["mean", "std", "count"]).reindex(range(1, 13))
    by_lead["ci_half"] = 1.96 * by_lead["std"] / np.sqrt(by_lead["count"].clip(lower=1))
    sc_rows = d[d.scored]
    out = {"funnel": funnel, "by_lead": by_lead}
    pos = sc_rows.rev_h.sum()
    flagged = sc_rows[sc_rows.flag]
    out["row_level"] = {"scored rows": len(sc_rows), "rows with a revocation within the next 6 months": int(pos), "of them in the top 10%": int(flagged.rev_h.sum()),
                        "lift@10% for revocation within 6 months": (flagged.rev_h.mean() / sc_rows.rev_h.mean()) if pos > 0 else np.nan,
                        "lift@10% for the decline label y (same rule)": flagged.y.mean() / sc_rows.y.mean()}
    return out


def plot_revocations(r, path):
    f, bl = r["funnel"], r["by_lead"]
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.2), gridspec_kw={"width_ratios": [1.5, 1]})
    y = np.arange(len(f))[::-1]
    ax[0].barh(y, f.clinicians, color=[C["grey"]] * 4 + [C["blue"]] * (len(f) - 4))
    for yi, (cnt, sh) in zip(y, zip(f.clinicians, f["share of scored"])):
        ax[0].text(cnt, yi, f"  {cnt}" + (f" ({sh:.0%})" if pd.notna(sh) else ""), va="center", fontsize=8)
    ax[0].set(yticks=y, yticklabels=[s.replace(" (", "\n(") for s in f.stage], title="Revoked clinicians: from the sample to flagged before revocation",
              xlabel="clinicians (5% sample); % = share of scored clinicians")
    ax[0].tick_params(axis="y", labelsize=7.5)
    ax[1].axhline(0.5, color=C["grey"], ls="--", lw=1)
    ax[1].plot(bl.index, bl["mean"], color=C["orange"], marker="o", ms=4)
    ax[1].fill_between(bl.index, bl["mean"] - bl.ci_half, bl["mean"] + bl.ci_half, color=C["orange"], alpha=0.15, lw=0)
    for k, cnt in bl["count"].items():
        if pd.notna(cnt):
            ax[1].text(k, 0.02, f"n={int(cnt)}", ha="center", fontsize=7, color="#444", transform=ax[1].get_xaxis_transform())
    ax[1].set(title="Mean risk percentile before revocation", xlabel="months before the revocation date", ylabel="percentile within the origin month (0.5 = average)",
              ylim=(0, 1), xlim=(12.5, 0.5))
    fig.text(0.01, -0.03, "Scored: origins that are healthy at t (onset gate) in the validation / test period.",
             fontsize=8, color="#444")
    fig.tight_layout()
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------------------------------------------------
# Original vs COVID market-adjusted target (notebook 26, comparison section). Same functions, second data file (model_table_any{TAG}c).
LAB_O, LAB_C = "original", "COVID-adjusted"


def compare_tables(r0, r1):
    """Per origin month: onsets, at-risk and onset rate of both versions side by side (+ difference in onsets)."""
    cols = ["month", "rows", "y1_rows", "at_risk", "onsets"]
    t = r0["month"][cols].merge(r1["month"][cols], on="month", how="outer", suffixes=("_orig", "_adj")).sort_values("month")
    t["month"] = pd.to_datetime(t.month)
    t["rate_orig"] = t.onsets_orig / t.at_risk_orig.replace(0, np.nan)
    t["rate_adj"] = t.onsets_adj / t.at_risk_adj.replace(0, np.nan)
    t["onsets_diff"] = t.onsets_adj - t.onsets_orig
    cal = pd.DataFrame({"rate_orig": r0["calendar"].rate, "rate_adj": r1["calendar"].rate})
    cal.index = [MONTH_NAMES[i - 1] for i in cal.index]
    stats = pd.DataFrame({LAB_O: pd.Series(r0["stats"]), LAB_C: pd.Series(r1["stats"])})
    return {"month": t, "calendar": cal, "stats": stats}


def plot_timing_compare(r0, r1, path):
    """Same three panels as plot_timing, original (blue) and COVID-adjusted (orange) overlaid."""
    c0, c1 = r0["calendar"], r1["calendar"]
    fig, ax = plt.subplots(1, 3, figsize=(15, 3.9), gridspec_kw={"width_ratios": [1.3, 1.3, 1]})
    for m, col, lab in [(r0["month"], C["blue"], LAB_O), (r1["month"], C["orange"], LAB_C)]:
        x = pd.to_datetime(m.month)
        ax[0].plot(x, m.onsets, color=col, label=lab, lw=1.8)
        ax[1].plot(x, m.onsets / m.at_risk.replace(0, np.nan) * 100, color=col, label=lab, lw=1.8)
    for a in ax[:2]:
        mark_time(a)
    ax[0].set(title="Decline onsets (y turns 0 to 1) per origin month", ylabel="clinicians")
    ax[1].set(title="Onset rate (share of clinicians with y = 0 the month before)", ylabel="%")
    ax[0].legend(loc="upper left")
    w = 0.4
    ax[2].bar(np.arange(1, 13) - w / 2, c0.rate.reindex(range(1, 13)) * 100, width=w, color=C["blue"], label=LAB_O)
    ax[2].bar(np.arange(1, 13) + w / 2, c1.rate.reindex(range(1, 13)) * 100, width=w, color=C["orange"], label=LAB_C)
    ax[2].set(title="Onset rate by calendar month of the origin", ylabel="%", xticks=range(1, 13), xticklabels=MONTH_NAMES)
    ax[2].tick_params(axis="x", labelrotation=60)
    ax[2].legend()
    fig.text(0.01, -0.02, "Shaded: Mar-Jun 2020; train / validation / test origin windows tinted blue / orange / green. Adjusted = national Mar-Jun 2020 activity rescaled to the Feb-Jul 2020 linear path (notebook 24).",
             fontsize=8, color="#444")
    fig.tight_layout()
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def plot_timing_zoom(r0, r1, path, start="2019-06-01", end="2021-03-01"):
    """Zoom on the COVID window: onsets and onset rate per origin month, original vs adjusted."""
    fig, ax = plt.subplots(1, 2, figsize=(12, 3.9))
    lo, hi = pd.Timestamp(start), pd.Timestamp(end)
    for m, col, lab in [(r0["month"], C["blue"], LAB_O), (r1["month"], C["orange"], LAB_C)]:
        x = pd.to_datetime(m.month)
        k = (x >= lo) & (x <= hi)
        ax[0].plot(x[k], m.onsets[k], color=col, marker="o", ms=3.5, label=lab)
        ax[1].plot(x[k], (m.onsets / m.at_risk.replace(0, np.nan) * 100)[k], color=col, marker="o", ms=3.5, label=lab)
    for a in ax:
        mark_time(a)
        a.set_xlim(lo, hi)
        a.tick_params(axis="x", labelrotation=45)
    ax[0].set(title="Decline onsets per origin month, zoom", ylabel="clinicians")
    ax[1].set(title="Onset rate, zoom", ylabel="%")
    ax[0].legend(loc="upper left")
    fig.text(0.01, -0.05, "A label at origin t compares t+1..t+6 with the baseline, so origins from Sep 2019 on already reach into Mar-Jun 2020; origin Jan 2020 compares the horizon Feb-Jul 2020.",
             fontsize=8, color="#444")
    fig.tight_layout()
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def plot_episodes_compare(r0, r1, path):
    """Same two panels as plot_episodes, original (blue) and COVID-adjusted (orange) overlaid."""
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.9))
    d0, d1, e0, e1 = r0["dist"], r1["dist"], r0["episodes"], r1["episodes"]
    x, w = np.arange(len(d0)), 0.4
    ax[0].bar(x - w / 2, d0["share ever positive"] * 100, width=w, color=C["blue"], label=LAB_O)
    ax[0].bar(x + w / 2, d1["share ever positive"] * 100, width=w, color=C["orange"], label=LAB_C)
    ax[0].set(title="Number of 0-to-1 switches per clinician (ever positive)", xlabel="switches in the observed period", ylabel="% of clinicians with at least one decline",
              xticks=x, xticklabels=d0.onsets)
    ax[0].legend()
    l0 = e0.length.clip(upper=12).value_counts().sort_index()
    l1 = e1.length.clip(upper=12).value_counts().sort_index()
    ax[1].bar(l0.index - w / 2, l0.values / l0.sum() * 100, width=w, color=C["blue"], label=LAB_O)
    ax[1].bar(l1.index + w / 2, l1.values / l1.sum() * 100, width=w, color=C["orange"], label=LAB_C)
    ax[1].set(title="Length of a decline episode (consecutive positive origin months)", xlabel="months in a row (12 = 12 or more)", ylabel="% of episodes", xticks=range(1, 13))
    ax[1].axvline(6.5, color=C["grey"], ls=":")
    ax[1].legend(loc="center right")
    ax[1].text(0.97, 0.95, f"median {e0.length.median():.0f} / {e1.length.median():.0f}, mean {e0.length.mean():.1f} / {e1.length.mean():.1f}\n"
                           f"single month {(e0.length == 1).mean():.0%} / {(e1.length == 1).mean():.0%}\nlonger than 6: {(e0.length > 6).mean():.0%} / {(e1.length > 6).mean():.0%}\n(original / adjusted)",
               transform=ax[1].transAxes, ha="right", va="top", fontsize=9)
    fig.text(0.01, -0.03, "Run length = number of consecutive origins with y = 1 (each label covers 6 future months).",
             fontsize=8, color="#444")
    fig.tight_layout()
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
