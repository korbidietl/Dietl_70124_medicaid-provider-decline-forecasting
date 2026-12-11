"""Event study around decline onsets (notebook 26, section 26d): how do claim lines behave before and after y turns from 0 to 1?

Event = onset origin t (same definition as target_eda.episodes: consecutive eligible origin months, y_prev = 0, y = 1). Event time k = month relative to t
(k = 0 is the origin month; the label horizon is k = 1..6).
Normalisation: claim lines of month t+k divided by the clinician's OWN baseline at the origin, cl_mean_12 (mean over t-11..t, the denominator of the label), so that
clinicians of any size are comparable (raw claim lines would be dominated by the few very large clinicians). Per k: median and IQR, and mean of the ratio clipped
at CLIP (a clinician with a tiny baseline and a spike would otherwise dominate the mean). Zeros (exits) stay in.
Control: for every origin month, up to CTRL_RATIO x (number of onsets of that month) clinicians that are at risk but do NOT have an onset (y = 0), drawn at random;
same calendar months, so seasonality and market-wide shocks (COVID) are the same as for the onsets.
Reading aid: by construction the mean of the 12 months t-11..t equals 1 and the horizon mean is <= 0.3 for onsets; the informative parts are the SHAPE
(glide vs cliff), the gate (last 3 months before t), the comparison with the control, and what happens after the horizon (k = 7..).
Only events with all months k_pre..k_post observed are used (origin between FIRST_T and DATA_END - k_post months).
"""
import duckdb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.target_eda import C

CLIP = 5.0
CTRL_RATIO = 5
COVID = (pd.Timestamp("2019-09-01"), pd.Timestamp("2021-05-01"))       # panel flag covid_window
DATA_END = pd.Timestamp("2024-10-01")


def event_curves(panel_path, any_path, k_pre=12, k_post=12, first_t="2019-01-01", seed=42):
    last_t = DATA_END - pd.DateOffset(months=k_post)
    con = duckdb.connect()
    ar = con.execute(f"""WITH b AS (SELECT provider_id, month, CAST(y AS INTEGER) AS y, LAG(month) OVER w AS m_prev, LAG(CAST(y AS INTEGER)) OVER w AS y_prev
                                    FROM read_parquet('{any_path}') WINDOW w AS (PARTITION BY provider_id ORDER BY month)),
                              c AS (SELECT provider_id, month AS t, y, y_prev,
                                           (m_prev IS NOT NULL AND month = CAST(m_prev + INTERVAL 1 MONTH AS DATE)) AS consec FROM b)
                         SELECT provider_id, t, y FROM c WHERE consec AND y_prev = 0
                           AND t BETWEEN DATE '{first_t}' AND DATE '{last_t:%Y-%m-%d}'""").df()
    ar["t"] = pd.to_datetime(ar.t)
    on = ar[ar.y == 1][["provider_id", "t"]].assign(grp="onset")
    n_on = on.groupby("t").size()
    rng = np.random.default_rng(seed)
    ctrl = []
    for t, g in ar[ar.y == 0].groupby("t"):
        n = min(len(g), CTRL_RATIO * int(n_on.get(t, 0)))
        if n > 0:
            ctrl.append(g.iloc[rng.choice(len(g), n, replace=False)][["provider_id", "t"]].assign(grp="control"))
    events = pd.concat([on] + ctrl, ignore_index=True)
    events["eid"] = np.arange(len(events))
    con.register("events_df", events)
    long = con.execute(f"""WITH ev AS (SELECT eid, grp, provider_id, CAST(t AS DATE) AS t FROM events_df),
                                ks AS (SELECT CAST(unnest(range({-k_pre}, {k_post + 1})) AS INTEGER) AS k)
                           SELECT e.eid, e.grp, e.t, ks.k, p.cl_total / NULLIF(b.cl_mean_12, 0) AS ratio
                           FROM ev e CROSS JOIN ks
                           JOIN read_parquet('{panel_path}') b ON b.provider_id = e.provider_id AND b.month = e.t
                           JOIN read_parquet('{panel_path}') p ON p.provider_id = e.provider_id AND p.month = CAST(e.t + to_months(ks.k) AS DATE)""").df()
    n_k = k_pre + k_post + 1
    cnt = long.groupby("eid").ratio.count()
    complete = cnt[cnt == n_k].index
    long = long[long.eid.isin(complete)].copy()
    long["t"] = pd.to_datetime(long.t)
    long["covid"] = (long.t >= COVID[0]) & (long.t <= COVID[1])
    rows = []
    for scope, d_scope in (("all origins", long), ("outside COVID window", long[~long.covid])):
        for grp, d in d_scope.groupby("grp"):
            r = d.assign(rc=d.ratio.clip(upper=CLIP))
            g = r.groupby("k").agg(median=("ratio", "median"), p25=("ratio", lambda v: v.quantile(0.25)), p75=("ratio", lambda v: v.quantile(0.75)),
                                   mean_clipped=("rc", "mean"), share_le30=("ratio", lambda v: (v <= 0.3).mean()), share_ge80=("ratio", lambda v: (v >= 0.8).mean()),
                                   n=("ratio", "size")).reset_index()
            rows.append(g.assign(scope=scope, group=grp))
    curves = pd.concat(rows, ignore_index=True)
    ev_n = long.drop_duplicates("eid").groupby(["grp", "covid"]).size().unstack(fill_value=0)
    ev_n.columns = ["outside COVID window" if not c else "inside COVID window" for c in ev_n.columns]
    ev_n["total"] = ev_n.sum(axis=1)
    return {"curves": curves, "n_events": ev_n, "k_pre": k_pre, "k_post": k_post, "first_t": first_t, "last_t": last_t,
            "dropped": int(len(events) - len(complete))}


def plot_event_study(res, path):
    cv, k_post = res["curves"], res["k_post"]
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.2), gridspec_kw={"width_ratios": [1.2, 1.2, 1]})
    for a, scope in zip(ax[:2], ("all origins", "outside COVID window")):
        o = cv[(cv.scope == scope) & (cv.group == "onset")].sort_values("k")
        c = cv[(cv.scope == scope) & (cv.group == "control")].sort_values("k")
        a.axvspan(0.5, 6.5, color="#d9d9d9", alpha=0.45, lw=0)
        a.axhline(1, color="#444", lw=0.8, ls=":")
        a.axhline(0.3, color=C["grey"], lw=0.8, ls="--")
        a.fill_between(o.k, o.p25, o.p75, color=C["blue"], alpha=0.15, lw=0, label="onset: interquartile range")
        a.plot(o.k, o["median"], color=C["blue"], label="onset: median")
        a.plot(o.k, o.mean_clipped, color=C["orange"], ls="--", label=f"onset: mean (ratio clipped at {CLIP:g})")
        a.plot(c.k, c["median"], color=C["grey"], label="control: median (no onset, same months)")
        n_on = int(res["n_events"].loc["onset", "total" if scope == "all origins" else "outside COVID window"])
        a.set(title=f"{scope}: claim lines relative to own baseline (n = {n_on:,} onsets)", xlabel="months relative to the onset origin (0 = origin, 1..6 = label horizon)",
              ylabel="claim lines / baseline (mean of t-11..t)", xticks=range(-res["k_pre"], k_post + 1, 3), ylim=(0, 1.6))
    ax[0].legend(fontsize=7.5, loc="lower left")
    o = cv[(cv.scope == "outside COVID window") & (cv.group == "onset")].sort_values("k")
    c = cv[(cv.scope == "outside COVID window") & (cv.group == "control")].sort_values("k")
    ax[2].axvspan(0.5, 6.5, color="#d9d9d9", alpha=0.45, lw=0)
    ax[2].plot(o.k, o.share_le30 * 100, color=C["blue"], label="onset: at or below 30% of baseline")
    ax[2].plot(o.k, o.share_ge80 * 100, color=C["aqua"], label="onset: at or above 80% of baseline")
    ax[2].plot(c.k, c.share_le30 * 100, color=C["grey"], ls="--", label="control: at or below 30%")
    ax[2].plot(c.k, c.share_ge80 * 100, color=C["grey"], ls=":", label="control: at or above 80%")
    ax[2].set(title="Share of clinicians below / above a level, outside the COVID window", xlabel="months relative to the onset origin", ylabel="% of clinicians",
              xticks=range(-res["k_pre"], k_post + 1, 3))
    ax[2].legend(fontsize=7.5)
    fig.text(0.01, -0.04, "Each clinician's claim lines are divided by their own baseline at the origin (the denominator of the label), then median / mean over clinicians. Grey band: label horizon. "
             f"Control: up to {CTRL_RATIO} at-risk clinicians without onset per onset, drawn from the same origin months. Origins {res['first_t'][:7]} to {res['last_t']:%Y-%m} (all months -{res['k_pre']}..+{k_post} observed). "
             "Mean of the 12 months up to 0 equals 1 and the horizon is at most 0.3 by construction.", fontsize=8, color="#444", wrap=True)
    fig.tight_layout()
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
