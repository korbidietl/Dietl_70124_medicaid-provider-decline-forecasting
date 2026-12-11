"""Alternative target: a sustained decline must not end in a complete stop (notebook 33; 5% sample, all eligible origins = model_table_any).

Original label (notebook 01): y = 1 if mean claim lines over t+1..t+6 <= theta x baseline AND mean over t+4..t+6 <= theta x baseline, theta = 1 - drop.
Alternative ("non-zero"): the same two conditions AND the mean over t+4..t+6 is not zero (ratio_end_base > 0), i.e. the clinician is still published in at least one of the
last three horizon months.
Rows that meet the original conditions but have ratio_end_base == 0 ("complete stops") are neither clean positives nor clean negatives of the alternative label. They are EXCLUDED
(status NULL), not relabelled as negatives: otherwise clinicians who vanish would sit in the negative / control group and distort it. Everywhere below, onset = y turns 0 -> 1 between
consecutive eligible origins; excluded rows can be neither onset nor control.
Thresholds: drop 0.5 / 0.6 / 0.7 = future mean at most 50% / 40% / 30% of the clinician's baseline (cl_mean_12). theta is computed as 1 - drop exactly as in notebook 01, so the
original label at drop 0.7 reproduces the stored y.
Functions: label_counts (positives, onsets, prevalence and excluded stops per threshold, split and scope), event_curves_alt (same event study as notebook 20 for a chosen drop and
variant), and the three plots.
"""
import functools

import duckdb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.event_study import CLIP, COVID, CTRL_RATIO, DATA_END
from src.target_eda import C

DROPS = (0.5, 0.6, 0.7)


def theta_of(drop):
    return 1 - drop                                              # same float expression as notebook 01


def _duck(sql):
    """Run a query on a fresh connection. DuckDB 2.0.0 sometimes raises an INTERNAL 'dictionary cache' error on parquet scans (intermittent, not a logic error), so the query is
    retried with a single thread before giving up."""
    last = None
    for threads in (4, 1, 1):
        con = duckdb.connect()
        try:
            con.execute(f"SET threads={threads}")
            return con.execute(sql).df()
        except Exception as e:
            last = e
        finally:
            con.close()
    raise last


@functools.lru_cache(maxsize=2)
def _panel_small(panel_path):
    """The four panel columns the event studies need, loaded once (the panel has about 5 million unit-months): avoids a double parquet join inside DuckDB."""
    df = pd.read_parquet(panel_path, columns=["provider_id", "month", "cl_total", "cl_mean_12"])
    df["month"] = pd.to_datetime(df.month).astype("datetime64[ns]")
    return df


def _long_from_events(events, panel_path, k_pre, k_post):
    """claim lines of month t+k divided by the baseline cl_mean_12 at the origin t, for k = -k_pre..k_post and every event (pandas version of the former DuckDB join)."""
    pan = _panel_small(str(panel_path))
    ks = np.arange(-k_pre, k_post + 1)
    ev = events[["eid", "grp", "provider_id", "t"]].reset_index(drop=True)
    ev["t"] = pd.to_datetime(ev.t).astype("datetime64[ns]")
    rep = ev.loc[ev.index.repeat(len(ks))].reset_index(drop=True)
    rep["k"] = np.tile(ks, len(ev))
    rep["tm"] = (rep.t.values.astype("datetime64[M]") + rep.k.values.astype("timedelta64[M]")).astype("datetime64[ns]")
    base = ev.merge(pan[["provider_id", "month", "cl_mean_12"]], left_on=["provider_id", "t"], right_on=["provider_id", "month"], how="inner")[["eid", "cl_mean_12"]]
    rep = rep.merge(base, on="eid", how="inner")
    rep = rep.merge(pan[["provider_id", "month", "cl_total"]].rename(columns={"month": "tm"}), on=["provider_id", "tm"], how="inner")
    rep["ratio"] = rep.cl_total / rep.cl_mean_12.where(rep.cl_mean_12 > 0)
    return rep[["eid", "grp", "t", "k", "ratio"]]


def label_sql(drop, variant):
    th = repr(theta_of(drop))
    pos = "1" if variant == "original" else "CASE WHEN ratio_end_base > 0 THEN 1 END"
    return f"CASE WHEN ratio_fut_base <= {th} AND ratio_end_base <= {th} THEN {pos} ELSE 0 END"


def label_counts(any_path, drops=DROPS):
    parts = []
    for d in drops:
        q = f"""WITH l AS (SELECT provider_id, month, split, COALESCE(trend_3_12 >= 0.8, FALSE) AS healthy,
                                 {label_sql(d, 'original')} AS yo, {label_sql(d, 'nonzero')} AS yn
                          FROM read_parquet('{any_path}') WHERE ratio_fut_base IS NOT NULL AND ratio_end_base IS NOT NULL),
                     w AS (SELECT *, LAG(yo) OVER p AS yo_prev, LAG(yn) OVER p AS yn_prev, LAG(month) OVER p AS m_prev FROM l
                           WINDOW p AS (PARTITION BY provider_id ORDER BY month)),
                     x AS (SELECT *, (m_prev IS NOT NULL AND month = CAST(m_prev + INTERVAL 1 MONTH AS DATE)) AS consec FROM w)
                SELECT split, healthy, COUNT(*) AS rows, SUM(yo) AS pos_original, SUM(CASE WHEN yn = 1 THEN 1 ELSE 0 END) AS pos_nonzero,
                       SUM(CASE WHEN yn IS NULL THEN 1 ELSE 0 END) AS stops_excluded,
                       SUM(CASE WHEN yo = 1 AND consec AND yo_prev = 0 THEN 1 ELSE 0 END) AS onsets_original,
                       SUM(CASE WHEN yn = 1 AND consec AND yn_prev = 0 THEN 1 ELSE 0 END) AS onsets_nonzero
                FROM x GROUP BY split, healthy"""
        df = _duck(q)
        df["drop"] = d
        parts.append(df)
    c = pd.concat(parts, ignore_index=True)
    num = ["rows", "pos_original", "pos_nonzero", "stops_excluded", "onsets_original", "onsets_nonzero"]
    out = {}
    for scope, sub in (("all eligible origins", c), ("healthy-at-t origins (model table)", c[c.healthy])):
        g = sub.groupby(["drop", "split"])[num].sum().reset_index()
        tot = sub.groupby("drop")[num].sum().reset_index().assign(split="all splits")
        t = pd.concat([g, tot], ignore_index=True)
        t["share of original positives kept"] = t.pos_nonzero / t.pos_original
        t["share of original positives = complete stop"] = t.stops_excluded / t.pos_original
        t["prevalence original"] = t.pos_original / t.rows
        t["prevalence non-zero (excluded rows removed)"] = t.pos_nonzero / (t.rows - t.stops_excluded)
        out[scope] = t.sort_values(["drop", "split"]).reset_index(drop=True)
    chk = _duck(f"SELECT SUM(y) AS stored_y, SUM({label_sql(0.7, 'original')}) AS recomputed FROM read_parquet('{any_path}')")
    out["check"] = chk
    return out


def event_curves_alt(panel_path, any_path, drop, variant, k_pre=12, k_post=12, first_t="2019-01-01", seed=42):
    th = theta_of(drop)
    last_t = DATA_END - pd.DateOffset(months=k_post)
    ar = _duck(f"""WITH b AS (SELECT provider_id, month, {label_sql(drop, variant)} AS y FROM read_parquet('{any_path}')
                                    WHERE ratio_fut_base IS NOT NULL AND ratio_end_base IS NOT NULL),
                              b2 AS (SELECT provider_id, month, y, LAG(month) OVER w AS m_prev, LAG(y) OVER w AS y_prev FROM b WINDOW w AS (PARTITION BY provider_id ORDER BY month)),
                              c AS (SELECT provider_id, month AS t, y, y_prev, (m_prev IS NOT NULL AND month = CAST(m_prev + INTERVAL 1 MONTH AS DATE)) AS consec FROM b2)
                         SELECT provider_id, t, y FROM c WHERE consec AND y_prev = 0
                           AND t BETWEEN DATE '{first_t}' AND DATE '{last_t:%Y-%m-%d}'""")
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
    long = _long_from_events(events, panel_path, k_pre, k_post)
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
                                   mean_clipped=("rc", "mean"), share_le_theta=("ratio", lambda v: (v <= th + 1e-12).mean()), share_ge80=("ratio", lambda v: (v >= 0.8).mean()),
                                   share_zero=("ratio", lambda v: (v == 0).mean()), n=("ratio", "size")).reset_index()
            rows.append(g.assign(scope=scope, group=grp))
    curves = pd.concat(rows, ignore_index=True)
    ev_n = long.drop_duplicates("eid").groupby(["grp", "covid"]).size().unstack(fill_value=0)
    ev_n.columns = ["outside COVID window" if not c else "inside COVID window" for c in ev_n.columns]
    ev_n["total"] = ev_n.sum(axis=1)
    return {"curves": curves, "n_events": ev_n, "k_pre": k_pre, "k_post": k_post, "first_t": first_t, "last_t": last_t, "drop": drop, "theta": th, "variant": variant,
            "dropped": int(len(events) - len(complete))}


def plot_event_study_alt(res, path):
    cv, k_post, th, drop = res["curves"], res["k_post"], res["theta"], res["drop"]
    name = VARIANT_NAMES.get(res["variant"], res["variant"])
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.2), gridspec_kw={"width_ratios": [1.2, 1.2, 1]})
    for a, scope in zip(ax[:2], ("all origins", "outside COVID window")):
        o = cv[(cv.scope == scope) & (cv.group == "onset")].sort_values("k")
        c = cv[(cv.scope == scope) & (cv.group == "control")].sort_values("k")
        a.axvspan(0.5, 6.5, color="#d9d9d9", alpha=0.45, lw=0)
        a.axhline(1, color="#444", lw=0.8, ls=":")
        a.axhline(th, color=C["grey"], lw=0.8, ls="--")
        a.fill_between(o.k, o.p25, o.p75, color=C["blue"], alpha=0.15, lw=0, label="onset: interquartile range")
        a.plot(o.k, o["median"], color=C["blue"], label="onset: median")
        a.plot(o.k, o.mean_clipped, color=C["orange"], ls="--", label=f"onset: mean (ratio clipped at {CLIP:g})")
        a.plot(c.k, c["median"], color=C["grey"], label="control: median (no onset, same months)")
        n_on = int(res["n_events"].loc["onset", "total" if scope == "all origins" else "outside COVID window"])
        a.set(title=f"drop {drop:.0%}, {scope} (n = {n_on:,} onsets)", xlabel="months relative to the onset origin (0 = origin, 1..6 = label horizon)",
              ylabel="claim lines / baseline (mean of t-11..t)", xticks=range(-res["k_pre"], k_post + 1, 3), ylim=(0, 1.6))
    ax[0].legend(fontsize=7.5, loc="lower left")
    o = cv[(cv.scope == "outside COVID window") & (cv.group == "onset")].sort_values("k")
    c = cv[(cv.scope == "outside COVID window") & (cv.group == "control")].sort_values("k")
    ax[2].axvspan(0.5, 6.5, color="#d9d9d9", alpha=0.45, lw=0)
    ax[2].plot(o.k, o.share_le_theta * 100, color=C["blue"], label=f"onset: at or below {th:.0%} of baseline")
    ax[2].plot(o.k, o.share_zero * 100, color=C["orange"], label="onset: exactly zero")
    ax[2].plot(o.k, o.share_ge80 * 100, color=C["aqua"], label="onset: at or above 80% of baseline")
    ax[2].plot(c.k, c.share_le_theta * 100, color=C["grey"], ls="--", label=f"control: at or below {th:.0%}")
    ax[2].plot(c.k, c.share_ge80 * 100, color=C["grey"], ls=":", label="control: at or above 80%")
    ax[2].set(title="Share of clinicians below / above a level, outside the COVID window", xlabel="months relative to the onset origin", ylabel="% of clinicians",
              xticks=range(-res["k_pre"], k_post + 1, 3))
    ax[2].legend(fontsize=7)
    fig.suptitle(f"Event study, {name}: drop of at least {drop:.0%} (future mean <= {th:.0%} of baseline in t+1..t+6 and t+4..t+6)", fontsize=10, y=1.03)
    excl = ("rows excluded from the alternative label (complete stop in t+4..t+6)" if res["variant"] in ("nonzero", "original") else
            "original positives of the other outcome classes (with at least one zero month in t+4..t+6, or the other classes)")
    fig.text(0.01, -0.04, "5% sample, all eligible origins. Each clinician's claim lines are divided by their own baseline at the origin. Control: up to "
             f"{CTRL_RATIO} at-risk clinicians without onset per onset, same origin months; {excl} are neither onset nor control. "
             f"Origins {res['first_t'][:7]} to {res['last_t']:%Y-%m}, all months -{res['k_pre']}..+{k_post} observed.", fontsize=8, color="#444", wrap=True)
    fig.tight_layout()
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def plot_counts(counts, path):
    fig, ax = plt.subplots(2, 3, figsize=(15, 8))
    for i, scope in enumerate(("healthy-at-t origins (model table)", "all eligible origins")):
        t = counts[scope]
        t = t[t.split == "all splits"].sort_values("drop")
        x = np.arange(len(t))
        a = ax[i, 0]
        a.bar(x, t.pos_nonzero, color=C["blue"], label="alternative label: positives")
        a.bar(x, t.stops_excluded, bottom=t.pos_nonzero, color=C["orange"], label="complete stop in t+4..t+6 (excluded)")
        for xi, (p, s) in enumerate(zip(t.pos_nonzero, t.stops_excluded)):
            a.text(xi, p + s, f"{int(p + s):,}", ha="center", va="bottom", fontsize=8)
        a.set(xticks=x, xticklabels=[f"drop {d:.0%}" for d in t["drop"]], ylabel="positive rows", title=f"{scope}: positive rows (stack = original label)")
        a.legend(fontsize=7.5)
        a = ax[i, 1]
        a.bar(x - 0.2, t.onsets_original, width=0.4, color=C["grey"], label="original label")
        a.bar(x + 0.2, t.onsets_nonzero, width=0.4, color=C["blue"], label="alternative label")
        a.set(xticks=x, xticklabels=[f"drop {d:.0%}" for d in t["drop"]], ylabel="onsets (first month of an episode)", title="onsets")
        a.legend(fontsize=7.5)
        a = ax[i, 2]
        a.plot(x, t["prevalence original"] * 100, marker="o", color=C["grey"], label="original label (% of rows)")
        a.plot(x, t["prevalence non-zero (excluded rows removed)"] * 100, marker="o", color=C["blue"], label="alternative label (% of rows, stops removed)")
        a2 = a.twinx()
        a2.plot(x, t["share of original positives = complete stop"] * 100, marker="s", color=C["orange"], ls="--", label="share of original positives that are complete stops (right axis, %)")
        a.set(xticks=x, xticklabels=[f"drop {d:.0%}" for d in t["drop"]], ylabel="prevalence, %", title="prevalence and share of complete stops")
        a2.set_ylabel("%")
        h1, l1 = a.get_legend_handles_labels()
        h2, l2 = a2.get_legend_handles_labels()
        a.legend(h1 + h2, l1 + l2, fontsize=7)
    fig.text(0.01, -0.01, "5% sample, all splits. Positive = future mean at most (1 - drop) x baseline in t+1..t+6 and t+4..t+6; alternative label additionally requires a non-zero mean in t+4..t+6.", fontsize=8, color="#444")
    fig.tight_layout()
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def plot_compare(results, path):
    """results[(drop, variant)] -> event_curves_alt result. Onset median (outside COVID window) of both labels and the control, one panel per drop."""
    drops = sorted({k[0] for k in results})
    fig, ax = plt.subplots(1, len(drops), figsize=(5.6 * len(drops), 4.3), sharey=True)
    ax = np.atleast_1d(ax)
    for a, d in zip(ax, drops):
        th = theta_of(d)
        a.axvspan(0.5, 6.5, color="#d9d9d9", alpha=0.45, lw=0)
        a.axhline(1, color="#444", lw=0.8, ls=":")
        a.axhline(th, color=C["grey"], lw=0.8, ls="--")
        for variant, col, lab in (("original", C["blue"], "original label"), ("nonzero", C["orange"], "alternative label (last 3 horizon months not zero)")):
            cv = results[(d, variant)]["curves"]
            o = cv[(cv.scope == "outside COVID window") & (cv.group == "onset")].sort_values("k")
            n = int(results[(d, variant)]["n_events"].loc["onset", "outside COVID window"])
            a.plot(o.k, o["median"], color=col, label=f"{lab}: onset median (n = {n:,})")
            a.fill_between(o.k, o.p25, o.p75, color=col, alpha=0.10, lw=0)
        c = results[(d, "nonzero")]["curves"]
        c = c[(c.scope == "outside COVID window") & (c.group == "control")].sort_values("k")
        a.plot(c.k, c["median"], color=C["grey"], label="control (alternative label)")
        a.set(title=f"drop {d:.0%} (threshold {th:.0%} of baseline)", xlabel="months relative to the onset origin", xticks=range(-12, 13, 3), ylim=(0, 1.6))
    ax[0].set_ylabel("claim lines / baseline")
    ax[0].legend(fontsize=7.5, loc="lower left")
    fig.suptitle("Onset median and interquartile range, outside the COVID window: original vs alternative label", fontsize=10, y=1.02)
    fig.tight_layout()
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------------------------------------------------
# competing outcomes (notebook 33, second part)
# ---------------------------------------------------------------------------------------------------------------------
CLASS_NAMES = {0: "no decline", 1: "decline, continued service (all 3 last months > 0)", 2: "decline, intermittent (1-2 of the last 3 months zero)", 3: "complete stop (all 3 last months zero)"}
CLASS_SHORT = {1: "continued service", 2: "intermittent", 3: "complete stop"}
VARIANT_NAMES = {"original": "original label", "nonzero": "alternative label (mean of the last 3 horizon months not zero)",
                 "allmonths": "all-months label (every one of the last 3 horizon months above zero)",
                 "intermittent": "intermittent decline (1 or 2 of the last 3 horizon months zero)", "stop": "complete stop (all 3 last horizon months zero)"}


def outcome_table(panel_path, any_path, drops=DROPS):
    """One row per eligible origin with mutually exclusive outcome classes for every drop:
    0 no decline | 1 decline with continued service (original conditions and t+4, t+5, t+6 all > 0) | 2 intermittent decline (original conditions, 1 or 2 of the last 3 months zero) |
    3 complete stop (original conditions, all 3 last months zero). Classes 1 + 2 + 3 = original positives; 1 + 2 = 'non-zero' label; 1 = 'all-months' label."""
    a = _duck(f"""SELECT provider_id, month, split, COALESCE(trend_3_12 >= 0.8, FALSE) AS healthy, ratio_fut_base AS f, ratio_end_base AS e
                  FROM read_parquet('{any_path}') WHERE ratio_fut_base IS NOT NULL AND ratio_end_base IS NOT NULL""")
    pan = _panel_small(str(panel_path)).sort_values(["provider_id", "month"]).reset_index(drop=True)
    g = pan.groupby("provider_id").cl_total                      # gap-free monthly grid (audit notebook 21): row offsets = month offsets
    pan = pan.assign(c4=g.shift(-4), c5=g.shift(-5), c6=g.shift(-6))
    a["month"] = pd.to_datetime(a.month).astype("datetime64[ns]")
    df = a.merge(pan[["provider_id", "month", "c4", "c5", "c6"]], on=["provider_id", "month"], how="left")
    n0 = len(df)
    df = df.dropna(subset=["c4", "c5", "c6"]).copy()
    df.attrs["dropped_missing_months"] = n0 - len(df)
    df["month"] = pd.to_datetime(df.month)
    df = df.sort_values(["provider_id", "month"]).reset_index(drop=True)
    mi = df.month.dt.year * 12 + df.month.dt.month
    same = (df.provider_id == df.provider_id.shift()).values
    consec = same & (mi.diff().values == 1)
    allpos = ((df.c4 > 0) & (df.c5 > 0) & (df.c6 > 0)).values
    stop = ((df.c4 == 0) & (df.c5 == 0) & (df.c6 == 0)).values
    df["consec"] = consec
    for d in drops:
        th = theta_of(d)
        key = int(round(d * 100))
        orig = ((df.f <= th) & (df.e <= th)).values
        cls = np.where(~orig, 0, np.where(allpos, 1, np.where(stop, 3, 2))).astype(np.int8)
        df[f"cls{key}"] = cls
        prev = pd.Series(cls, index=df.index).shift(1).astype(float)
        prev[~consec] = np.nan
        df[f"prev{key}"] = prev
    return df.drop(columns=["c4", "c5", "c6"])


def class_counts(out, drops=DROPS):
    res = {}
    for scope, sub in (("all eligible origins", out), ("healthy-at-t origins (model table)", out[out.healthy])):
        rows = []
        for d in drops:
            key = int(round(d * 100))
            c, p = f"cls{key}", f"prev{key}"
            groups = {s: g for s, g in sub.groupby("split")}
            groups["all splits"] = sub
            for sname, g in groups.items():
                n = len(g)
                k = {j: int((g[c] == j).sum()) for j in (1, 2, 3)}
                on = {j: int(((g[c] == j) & (g[p] == 0)).sum()) for j in (1, 2, 3)}
                pos = k[1] + k[2] + k[3]
                rows.append({"drop": d, "split": sname, "rows": n, "class 1 continued service": k[1], "class 2 intermittent": k[2], "class 3 complete stop": k[3],
                             "onsets class 1": on[1], "onsets class 2": on[2], "onsets class 3": on[3],
                             "prevalence original label": pos / n, "prevalence non-zero label (stops removed)": (k[1] + k[2]) / (n - k[3]),
                             "prevalence all-months label (classes 2 and 3 removed)": k[1] / (n - k[2] - k[3]),
                             "prevalence class 1 (of all rows)": k[1] / n, "prevalence class 2 (of all rows)": k[2] / n, "prevalence class 3 (of all rows)": k[3] / n,
                             "share of original positives: class 1": k[1] / pos, "share of original positives: class 2": k[2] / pos, "share of original positives: class 3": k[3] / pos})
        res[scope] = pd.DataFrame(rows)
    return res


def plot_class_counts(counts, path):
    fig, ax = plt.subplots(2, 3, figsize=(16, 8))
    cols = {1: C["blue"], 2: C["yellow"], 3: C["orange"]}
    for i, scope in enumerate(("healthy-at-t origins (model table)", "all eligible origins")):
        t = counts[scope]
        t = t[t.split == "all splits"].sort_values("drop")
        x = np.arange(len(t))
        lab = [f"drop {d:.0%}" for d in t["drop"]]
        a = ax[i, 0]
        bottom = np.zeros(len(t))
        for j, nm in ((1, "class 1 continued service"), (2, "class 2 intermittent"), (3, "class 3 complete stop")):
            a.bar(x, t[nm], bottom=bottom, color=cols[j], label=f"{j}: {CLASS_SHORT[j]}")
            bottom += t[nm].values
        for xi, v in enumerate(bottom):
            a.text(xi, v, f"{int(v):,}", ha="center", va="bottom", fontsize=8)
        a.set(xticks=x, xticklabels=lab, ylabel="positive rows", title=f"{scope}: rows by outcome class (stack = original positives)")
        a.legend(fontsize=7.5)
        a = ax[i, 1]
        a.plot(x, t["prevalence original label"] * 100, marker="o", color=C["grey"], label="original label")
        a.plot(x, t["prevalence non-zero label (stops removed)"] * 100, marker="o", color=C["orange"], label="non-zero label (stops removed)")
        a.plot(x, t["prevalence all-months label (classes 2 and 3 removed)"] * 100, marker="o", color=C["blue"], label="all-months label (classes 2 and 3 removed)")
        a.set(xticks=x, xticklabels=lab, ylabel="prevalence, % of rows", title="prevalence of the three labels")
        a.legend(fontsize=7.5)
        a = ax[i, 2]
        bottom = np.zeros(len(t))
        for j, nm in ((1, "share of original positives: class 1"), (2, "share of original positives: class 2"), (3, "share of original positives: class 3")):
            a.bar(x, t[nm] * 100, bottom=bottom, color=cols[j], label=f"{j}: {CLASS_SHORT[j]}")
            bottom += t[nm].values * 100
        a.set(xticks=x, xticklabels=lab, ylabel="% of original positives", title="what the original positives consist of")
        a.legend(fontsize=7.5)
    fig.text(0.01, -0.01, "5% sample, all splits. Class 1 = original conditions and every one of t+4, t+5, t+6 above zero; class 2 = 1 or 2 of them zero; class 3 = all three zero.", fontsize=8, color="#444")
    fig.tight_layout()
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def event_curves_cls(panel_path, out, drop, target, k_pre=12, k_post=12, first_t="2019-01-01", seed=42):
    """Event study (as notebook 20) for onsets of outcome class `target` (1, 2 or 3): onset = origin in that class whose previous consecutive eligible origin is class 0;
    control = class-0 origins whose previous consecutive origin is class 0, up to CTRL_RATIO per onset and origin month."""
    th = theta_of(drop)
    key = int(round(drop * 100))
    c, p = f"cls{key}", f"prev{key}"
    last_t = DATA_END - pd.DateOffset(months=k_post)
    base = out[(out[p] == 0) & (out.month >= pd.Timestamp(first_t)) & (out.month <= last_t)]
    on = base[base[c] == target][["provider_id", "month"]].rename(columns={"month": "t"}).assign(grp="onset")
    n_on = on.groupby("t").size()
    rng = np.random.default_rng(seed)
    ctrl = []
    for t, g in base[base[c] == 0].groupby("month"):
        n = min(len(g), CTRL_RATIO * int(n_on.get(t, 0)))
        if n > 0:
            ctrl.append(g.iloc[rng.choice(len(g), n, replace=False)][["provider_id", "month"]].rename(columns={"month": "t"}).assign(grp="control"))
    events = pd.concat([on] + ctrl, ignore_index=True)
    events["eid"] = np.arange(len(events))
    long = _long_from_events(events, panel_path, k_pre, k_post)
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
                                   mean_clipped=("rc", "mean"), share_le_theta=("ratio", lambda v: (v <= th + 1e-12).mean()), share_ge80=("ratio", lambda v: (v >= 0.8).mean()),
                                   share_zero=("ratio", lambda v: (v == 0).mean()), n=("ratio", "size")).reset_index()
            rows.append(g.assign(scope=scope, group=grp))
    curves = pd.concat(rows, ignore_index=True)
    ev_n = long.drop_duplicates("eid").groupby(["grp", "covid"]).size().unstack(fill_value=0)
    ev_n.columns = ["outside COVID window" if not cc else "inside COVID window" for cc in ev_n.columns]
    ev_n["total"] = ev_n.sum(axis=1)
    variant = {1: "allmonths", 2: "intermittent", 3: "stop"}[target]
    return {"curves": curves, "n_events": ev_n, "k_pre": k_pre, "k_post": k_post, "first_t": first_t, "last_t": last_t, "drop": drop, "theta": th, "variant": variant, "target": target,
            "dropped": int(len(events) - len(complete))}


def plot_competing(results, drop, path):
    """results {1: res, 2: res, 3: res} of event_curves_cls for one drop: onset medians by outcome class vs control, share exactly zero, share at or below theta."""
    th = theta_of(drop)
    cols = {1: C["blue"], 2: C["yellow"], 3: C["orange"]}
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.4))
    for j in (1, 2, 3):
        cv = results[j]["curves"]
        o = cv[(cv.scope == "outside COVID window") & (cv.group == "onset")].sort_values("k")
        n = int(results[j]["n_events"].loc["onset", "outside COVID window"])
        ax[0].plot(o.k, o["median"], color=cols[j], label=f"{j}: {CLASS_SHORT[j]} (n = {n:,})")
        if j == 1:
            ax[0].fill_between(o.k, o.p25, o.p75, color=cols[j], alpha=0.12, lw=0)
        ax[1].plot(o.k, o.share_zero * 100, color=cols[j], label=f"{j}: {CLASS_SHORT[j]}")
        ax[2].plot(o.k, o.share_le_theta * 100, color=cols[j], label=f"{j}: {CLASS_SHORT[j]}")
    c = results[1]["curves"]
    c = c[(c.scope == "outside COVID window") & (c.group == "control")].sort_values("k")
    ax[0].plot(c.k, c["median"], color=C["grey"], label="control (class 1 run)")
    ax[1].plot(c.k, c.share_zero * 100, color=C["grey"], ls="--", label="control")
    ax[2].plot(c.k, c.share_le_theta * 100, color=C["grey"], ls="--", label="control")
    for a in ax:
        a.axvspan(0.5, 6.5, color="#d9d9d9", alpha=0.45, lw=0)
        a.set_xticks(range(-12, 13, 3))
        a.set_xlabel("months relative to the onset origin (1..6 = label horizon)")
    ax[0].axhline(1, color="#444", lw=0.8, ls=":")
    ax[0].axhline(th, color=C["grey"], lw=0.8, ls="--")
    ax[0].set(title=f"drop {drop:.0%}: onset median claim lines / baseline (outside COVID)", ylabel="claim lines / baseline", ylim=(0, 1.6))
    ax[1].set(title="share of onsets with exactly zero claims in the month", ylabel="% of clinicians")
    ax[2].set(title=f"share of onsets at or below {th:.0%} of baseline", ylabel="% of clinicians")
    ax[0].legend(fontsize=7.5, loc="lower left")
    ax[1].legend(fontsize=7.5)
    fig.suptitle(f"Competing outcomes at drop {drop:.0%}: onsets by what happens in the last three horizon months (5% sample, all eligible origins)", fontsize=10, y=1.03)
    fig.tight_layout()
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
