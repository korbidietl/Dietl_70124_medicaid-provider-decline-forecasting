"""Checks of the prediction target and timing (notebook 21).

Q1  Is the model predicting a FUTURE decline rather than detecting one that has already begun? What is known at the prediction date?
    - split_timeline        calendar windows per split (feature window, label window, embargo) computed from the model table
    - recompute_check       independent re-implementation (pandas, series sliced at t) of the activity features and of the label for sampled rows,
                            compared with the stored values: no feature may depend on t+1.., the label must follow the definition
    - underway              state of the clinician at the prediction date and lead time of the decline (months until activity falls below x% of baseline)
    - feature_audit         time basis and leakage status of every feature family (from src/feature_catalog.py)
Q2  Overlapping prediction windows / repeated clinicians
    - overlap_tables        rows per clinician, positives per clinician, persistence of y between consecutive months
    - eval_schemes          the same stored scores evaluated row by row, with clinician-cluster bootstrap, on non-overlapping origins (stride 6),
                            with one random origin per clinician, month by month, and split by clinicians seen / not seen in training. No refit.
Definitions (notebook 01): origin t = month, baseline = mean claim lines t-11..t (cl_mean_12), label y = 1 if mean(t+1..t+6) <= 0.3 x baseline AND
mean(t+4..t+6) <= 0.3 x baseline; gate trend_3_12 = mean(t-2..t) / baseline >= 0.8; split by origin month with 6-month embargo.
"""
import duckdb
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle
from sklearn.metrics import average_precision_score

from src.target_eda import C

H, DROP, GATE = 6, 0.7, 0.8
THR = 1 - DROP
MI = lambda s: s.dt.year * 12 + s.dt.month                         # month index for arithmetic


# ---------------------------------------------------------------------------------------------------------------------
# Q1a calendar windows
# ---------------------------------------------------------------------------------------------------------------------
def split_timeline(model_path):
    d = pd.read_parquet(model_path, columns=["provider_id", "month", "split"])
    d["month"] = pd.to_datetime(d.month)
    t = d.groupby("split").agg(rows=("month", "size"), clinicians=("provider_id", "nunique"), first_origin=("month", "min"), last_origin=("month", "max"))
    t["first_label_month"] = t.first_origin + pd.DateOffset(months=1)
    t["last_label_month"] = t.last_origin + pd.DateOffset(months=H)
    t["first_feature_month"] = t.first_origin - pd.DateOffset(months=23)
    t = t.reindex([s for s in ("train", "embargo", "val", "test") if s in t.index])
    chk = []
    order = [s for s in ("train", "val", "test") if s in t.index]
    for a, b in zip(order[:-1], order[1:]):
        gap = (t.loc[b, "first_origin"].year - t.loc[a, "last_label_month"].year) * 12 + (t.loc[b, "first_origin"].month - t.loc[a, "last_label_month"].month)
        chk.append(f"last label month of {a} = {t.loc[a, 'last_label_month']:%Y-%m}, first origin of {b} = {t.loc[b, 'first_origin']:%Y-%m}: "
                   f"{'no label of ' + a + ' reaches into the ' + b + ' origins' if gap >= 1 else 'OVERLAP'} (gap {gap} month(s) between the label window and the next split)")
    return t.reset_index(), chk


def plot_timeline(tl, path):
    """Schematic for the thesis: windows around one origin (top) and the chronological split (bottom)."""
    fig, ax = plt.subplots(2, 1, figsize=(12, 6.2), gridspec_kw={"height_ratios": [1.15, 1]})
    a = ax[0]
    rows = [("history features (hist, YoY, lags)", -23, 0, C["grey"]), ("baseline and 12-month features", -11, 0, C["blue"]),
            ("onset gate: last 3 months >= 80% of baseline", -2, 0, C["aqua"]), ("label horizon (decline must happen here)", 1, 6, C["orange"]),
            ("'sustained': mean of months 4-6 also <= 30% of baseline", 4, 6, C["magenta"])]
    for i, (lab, lo, hi, col) in enumerate(rows):
        y = len(rows) - 1 - i
        a.add_patch(Rectangle((lo - 0.5, y - 0.35), hi - lo + 1, 0.7, color=col, alpha=0.85, lw=0))
        a.text(hi + 0.9 if hi < 6 else -0.5, y, lab, va="center", ha="left" if hi < 6 else "right", fontsize=8.5)
    a.axvline(0.5, color="#222", lw=1.4)
    a.text(0.5, len(rows) - 0.1, "prediction date = end of origin month t\n(everything left of the line is known, everything right is the future)", ha="center", va="bottom", fontsize=8.5)
    a.set(xlim=(-26, 9), ylim=(-0.7, len(rows) + 0.9), xticks=range(-23, 7, 2), yticks=[], xlabel="months relative to the origin month t (k = 0)", title="Information window and label window of one observation (clinician x origin month)")
    a.grid(False)
    b = ax[1]
    cols = {"train": C["blue"], "embargo": "#bdbdbd", "val": C["orange"], "test": C["aqua"]}
    num = mdates.date2num
    t = tl.set_index("split")
    one = pd.DateOffset(months=1)
    emb = [(t.loc["train", "last_origin"] + one, t.loc["val", "first_origin"] - one), (t.loc["val", "last_origin"] + one, t.loc["test", "first_origin"] - one)]
    for a_, b_ in emb:                                                  # the two embargo gaps (origins that are not used as rows)
        b.barh(3 + 0.18, num(b_) - num(a_) + 30, left=num(a_), height=0.32, color=cols["embargo"])
    b.text(num(emb[0][0]), 3.42, f"embargo (6 origin months each, not used as rows): {emb[0][0]:%Y-%m} to {emb[0][1]:%Y-%m} and {emb[1][0]:%Y-%m} to {emb[1][1]:%Y-%m}", fontsize=8, va="bottom")
    for i, s in enumerate(("train", "val", "test")):
        r = t.loc[s]
        x0, x1 = r.first_origin, r.last_origin
        y = 2 - i
        b.barh(y + 0.18, num(x1) - num(x0) + 30, left=num(x0), height=0.32, color=cols[s])
        b.barh(y - 0.18, num(r.last_label_month) - num(r.first_label_month) + 30, left=num(r.first_label_month), height=0.32, color=cols[s], alpha=0.4, hatch="//", edgecolor="white")
        b.text(num(x0), y + 0.42, f"{s}: origins {x0:%Y-%m} to {x1:%Y-%m}, labels look at {r.first_label_month:%Y-%m} to {r.last_label_month:%Y-%m}", fontsize=8, va="bottom")
    b.xaxis_date()
    b.set(yticks=[], ylim=(-0.8, 4.2), title="Chronological split: origin months (solid) and the months their labels look at (hatched)")
    b.grid(False)
    fig.tight_layout()
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------------------------------------------------
# Q1b independent recomputation (series sliced at t)
# ---------------------------------------------------------------------------------------------------------------------
def recompute_check(panel_path, model_path, n_pos=1500, n_neg=1500, seed=42):
    con = duckdb.connect()
    s = con.execute(f"SELECT provider_id, month, y, split FROM read_parquet('{model_path}')").df()
    s["month"] = pd.to_datetime(s.month)
    samp = pd.concat([s[s.y == 1].sample(n_pos, random_state=seed), s[s.y == 0].sample(n_neg, random_state=seed)], ignore_index=True)
    con.register("ids", pd.DataFrame({"provider_id": samp.provider_id.unique()}))
    ser = con.execute(f"""SELECT p.provider_id, p.month, p.cl_total, p.cl_mean_3, p.cl_mean_12, p.cl_std_12, p.active_12, p.trend_3_12, p.yoy_ratio,
                                 p.cl_min_12, p.cl_max_12, p.drawdown_12
                          FROM read_parquet('{panel_path}') p JOIN ids USING (provider_id) ORDER BY p.provider_id, p.month""").df()
    ser["month"] = pd.to_datetime(ser.month)
    ser["mi"] = MI(ser.month)
    by = {pid: g.reset_index(drop=True) for pid, g in ser.groupby("provider_id")}
    gaps = sum(int((np.diff(g.mi.values) != 1).any()) for g in by.values())
    names = ["cl_mean_3", "cl_mean_12", "cl_std_12", "active_12", "trend_3_12", "yoy_ratio", "cl_min_12", "cl_max_12", "drawdown_12"]
    rec = {n: [] for n in names}
    sto = {n: [] for n in names}
    y_re, y_st, used = [], [], 0
    for r in samp.itertuples():
        g = by[r.provider_id]
        i = int(np.flatnonzero(g.mi.values == r.month.year * 12 + r.month.month)[0])
        if i < 12 or i + H >= len(g):
            continue
        cl = g.cl_total.values.astype(float)
        past = cl[:i + 1]                                           # only data up to t: nothing from t+1 on enters the features
        w12 = past[-12:]
        m3, m12 = past[-3:].mean(), w12.mean()
        vals = {"cl_mean_3": m3, "cl_mean_12": m12, "cl_std_12": w12.std(), "active_12": float((w12 > 0).sum()), "trend_3_12": m3 / m12 if m12 else np.nan,
                "yoy_ratio": past[-1] / past[-13] if past[-13] else np.nan, "cl_min_12": w12.min(), "cl_max_12": w12.max(), "drawdown_12": m3 / w12.max() if w12.max() else np.nan}
        for n in names:
            rec[n].append(vals[n])
            sto[n].append(g[n].values[i])
        fut = cl[i + 1:i + H + 1]                                   # the future: only used for the label
        y_re.append(int(fut.mean() / m12 <= THR and fut[H - 3:].mean() / m12 <= THR))
        y_st.append(int(r.y))
        used += 1
    rows = []
    for n in names:
        a, b = np.array(rec[n], dtype=float), np.array(sto[n], dtype=float)
        ok = np.isclose(a, b, rtol=1e-6, atol=1e-9, equal_nan=True)
        rows.append({"quantity": n, "rows compared": len(a), "share identical (rtol 1e-6)": ok.mean(), "max abs difference": np.nanmax(np.abs(a - b)) if np.isfinite(a - b).any() else np.nan})
    y_re, y_st = np.array(y_re), np.array(y_st)
    rows.append({"quantity": "label y (recomputed from t+1..t+6 and the baseline)", "rows compared": len(y_re), "share identical (rtol 1e-6)": float((y_re == y_st).mean()),
                 "max abs difference": float(np.abs(y_re - y_st).max())})
    info = {"sampled rows": len(samp), "rows used (history >= 12 months, label window inside the data)": used, "providers": len(by),
            "providers with a gap in the monthly grid": gaps, "positives among used rows": int(y_st.sum())}
    return pd.DataFrame(rows), info


# ---------------------------------------------------------------------------------------------------------------------
# Q1c predicting vs detecting
# ---------------------------------------------------------------------------------------------------------------------
def underway(panel_path, model_path, any_path):
    con = duckdb.connect()
    d = con.execute(f"""WITH p AS (SELECT provider_id, month, cl_total, cl_mean_12, trend_3_12,
                                   LAG(cl_total, 1) OVER w AS l1, LAG(cl_total, 2) OVER w AS l2,
                                   LEAD(cl_total, 1) OVER w AS f1, LEAD(cl_total, 2) OVER w AS f2, LEAD(cl_total, 3) OVER w AS f3,
                                   LEAD(cl_total, 4) OVER w AS f4, LEAD(cl_total, 5) OVER w AS f5, LEAD(cl_total, 6) OVER w AS f6
                                   FROM read_parquet('{panel_path}') WINDOW w AS (PARTITION BY provider_id ORDER BY month))
                        SELECT m.split, CAST(m.y AS INTEGER) AS y, p.* EXCLUDE (provider_id, month)
                        FROM read_parquet('{model_path}') m JOIN p USING (provider_id, month) WHERE m.split IN ('train', 'val', 'test')""").df()
    b = d.cl_mean_12
    d["r_t"] = d.cl_total / b
    d["r_min3"] = np.minimum(np.minimum(d.cl_total, d.l1), d.l2) / b
    F = np.column_stack([d[f"f{k}"].values / b.values for k in range(1, H + 1)])
    d["r_f1"] = F[:, 0]
    for lvl in (0.8, 0.5, 0.3):
        hit = F <= lvl
        d[f"first_k_le{int(lvl * 100)}"] = np.where(hit.any(axis=1), hit.argmax(axis=1) + 1, 0)       # 0 = never inside the horizon
    q = lambda v: v.quantile([0.1, 0.5, 0.9])
    tab = []
    for y, g in d.groupby("y"):
        tab.append({"group": "positives (y = 1)" if y else "negatives (y = 0)", "rows": len(g), "trend_3_12 p10 / median / p90": " / ".join(f"{x:.2f}" for x in q(g.trend_3_12)),
                    "claims in month t vs baseline, p10 / median / p90": " / ".join(f"{x:.2f}" for x in q(g.r_t)),
                    "share with month t below 50% of baseline": (g.r_t < 0.5).mean(), "share with month t below 30%": (g.r_t < 0.3).mean(),
                    "share with min of last 3 months below 50%": (g.r_min3 < 0.5).mean(), "share with min of last 3 months below 30%": (g.r_min3 < 0.3).mean()})
    pos = d[d.y == 1]
    lead = pd.DataFrame({"month in horizon": list(range(1, H + 1)) + ["never"]})
    for lvl in (80, 50, 30):
        c = pos[f"first_k_le{lvl}"].value_counts()
        lead[f"first month <= {lvl}% of baseline"] = [c.get(k, 0) / len(pos) for k in range(1, H + 1)] + [c.get(0, 0) / len(pos)]
    a = con.execute(f"""SELECT split, COUNT(*) AS rows, SUM(CAST(y AS INTEGER)) AS positives,
                               SUM(CAST(y AS INTEGER)) FILTER (WHERE trend_3_12 < {GATE}) AS positives_already_falling,
                               AVG(CAST(y AS INTEGER)) AS rate_all_eligible, AVG(CAST(y AS INTEGER)) FILTER (WHERE trend_3_12 >= {GATE}) AS rate_gated,
                               AVG(CAST(y AS INTEGER)) FILTER (WHERE trend_3_12 < {GATE}) AS rate_already_falling
                        FROM read_parquet('{any_path}') WHERE split IN ('train', 'val', 'test') GROUP BY split ORDER BY split""").df()
    a["share of positives already falling at t (trend_3_12 < 0.8)"] = a.positives_already_falling / a.positives
    return {"table": pd.DataFrame(tab), "lead": lead, "gate": a, "r_f1_ge80": float((pos.r_f1 >= 0.8).mean()), "n_pos": len(pos), "data": d[["y", "r_t", "r_min3", "trend_3_12"]]}


def plot_underway(res, path):
    d = res["data"]
    fig, ax = plt.subplots(1, 3, figsize=(15, 3.9))
    bins = np.linspace(0, 2.5, 51)
    for y, col, lab in ((0, C["grey"], "no decline (y = 0)"), (1, C["blue"], "decline follows (y = 1)")):
        g = d[d.y == y]
        ax[0].hist(g.r_t.clip(0, 2.5), bins=bins, density=True, histtype="step", color=col, label=lab, lw=1.8)
        ax[1].hist(g.trend_3_12.clip(0.8, 2.0), bins=np.linspace(0.8, 2.0, 49), density=True, histtype="step", color=col, label=lab, lw=1.8)
    ax[0].axvline(0.5, color=C["orange"], ls=":")
    ax[0].set(title="State at the prediction date: month t vs own baseline", xlabel="claim lines in month t / baseline (mean t-11..t)", ylabel="density")
    ax[0].legend()
    ax[1].set(title="Gate variable: mean(t-2..t) / baseline (>= 0.8 for every row)", xlabel="trend_3_12 (clipped at 2)", ylabel="density")
    lead = res["lead"].iloc[:-1]
    w = 0.27
    x = np.arange(len(lead))
    for j, (lvl, col) in enumerate((("80", C["aqua"]), ("50", C["blue"]), ("30", C["orange"]))):
        ax[2].bar(x + (j - 1) * w, lead[f"first month <= {lvl}% of baseline"] * 100, width=w, color=col, label=f"first month at or below {lvl}% of baseline")
    ax[2].set(title="Lead time: when does activity first fall (positives only)", xlabel="months after the prediction date", ylabel="% of positives", xticks=x, xticklabels=lead["month in horizon"])
    ax[2].legend(fontsize=7.5)
    fig.text(0.01, -0.04, "Positives and negatives are the gated model table (train / val / test). 'Never' (decline only via the horizon mean, not reaching the level in a single month) is not shown in the bars.", fontsize=8, color="#444")
    fig.tight_layout()
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------------------------------------------------
# Q1d time basis of every feature family
# ---------------------------------------------------------------------------------------------------------------------
TIME_BASIS = {
    "A": "windows ending at t (3 / 12 months, lag 12); enrollment segments covering t; revoked_by_t",
    "B": "windows ending at t; market / state trend = median over clinicians in month t",
    "hist": "windows ending at t (24 months, lag 12)",
    "group": "billing group of the latest active month <= t, group volumes up to t",
    "code": "national series of the clinician's codes up to t",
    "comp": "billing-NPI composition t-2..t vs t-11..t-3",
    "price": "national / state price series up to t",
    "sprice": "state x code price series up to t",
    "peer": "peer medians in month t (taxonomy from the 2026 NPPES snapshot)",
    "context": "state-month values lagged 2 months (publication lag)",
    "nppes": "static 2026 snapshot, treated as time-invariant",
    "county": "static: NPPES address county (2026), ADI / SVI single vintage",
    "ctx": "county-month, designation dates <= t (HPSA, MUA); FQHC site list and CRE are current snapshots",
    "dac": "static: graduation year from the 2026 DAC file",
    "diagnostic": "uses information after t; never a model input",
}


def feature_audit():
    from src import feature_catalog as fc
    df = pd.DataFrame(fc.CATALOG)
    df["in best model"] = df.family.isin(fc.BEST_FAMILIES)
    g = df.groupby(["family", "leakage_check"]).agg(features=("feature_name", "size"), example=("feature_name", lambda v: ", ".join(list(v)[:4])),
                                                   kept=("status", lambda v: int(v.astype(str).str.startswith("Keep").sum()))).reset_index()
    g["time basis"] = g.family.map(TIME_BASIS)
    g["leakage_check"] = g.leakage_check.astype(str).str.slice(0, 110)
    return g


# ---------------------------------------------------------------------------------------------------------------------
# Q2 overlap and repeated observations
# ---------------------------------------------------------------------------------------------------------------------
def overlap_tables(model_path, any_path):
    out = {}
    for name, path in (("model table (healthy at t, used for modelling)", model_path), ("all eligible origins (no gate)", any_path)):
        d = pd.read_parquet(path, columns=["provider_id", "month", "y", "split"])
        d = d[d.split.isin(["train", "val", "test"])].copy()
        d["month"] = pd.to_datetime(d.month)
        d["y"] = d.y.astype(int)
        d["mi"] = MI(d.month)
        d = d.sort_values(["provider_id", "month"])
        g = d.groupby("provider_id")
        d["prev_consec"] = (d.mi - g.mi.shift()) == 1
        d["prev_y"] = g.y.shift()
        rows = []
        for sp, x in d.groupby("split"):
            per = x.groupby("provider_id").size()
            pos = x[x.y == 1]
            pp = pos.groupby("provider_id").size()
            cons = x[x.prev_consec]
            rows.append({"split": sp, "rows": len(x), "clinicians": len(per), "rows per clinician mean / median / p90 / max": f"{per.mean():.1f} / {per.median():.0f} / {per.quantile(0.9):.0f} / {per.max()}",
                         "positive rows": len(pos), "clinicians with a positive row": len(pp), "positive rows per positive clinician (mean)": pp.mean(),
                         "share of positive clinicians with >= 2 positive rows": (pp >= 2).mean(),
                         "share of rows with a consecutive-month row before": x.prev_consec.mean(),
                         "share of positive rows whose previous consecutive row is also positive": (pos.prev_consec & (pos.prev_y == 1)).mean(),
                         "P(y=1 | previous consecutive row y=1)": cons[cons.prev_y == 1].y.mean() if (cons.prev_y == 1).any() else np.nan,
                         "P(y=1 | previous consecutive row y=0)": cons[cons.prev_y == 0].y.mean(), "P(y=1)": x.y.mean()})
        out[name] = pd.DataFrame(rows)
    return out


def _ap(y, p):
    return average_precision_score(y, p) if y.sum() > 0 and y.sum() < len(y) else np.nan


def _lift(y, p, k=0.10):
    if y.sum() == 0:
        return np.nan
    m = max(int(len(y) * k), 1)
    return y[np.argsort(-p, kind="mergesort")[:m]].mean() / y.mean()


def eval_schemes(model_path, scores_dir, names, n_boot=200, n_draw=50, seed=42):
    mt = pd.read_parquet(model_path, columns=["provider_id", "month", "split", "y"])
    mt["month"] = pd.to_datetime(mt.month)
    mt["y"] = mt.y.astype(int)
    mt["mi"] = MI(mt.month)
    train_ids = set(mt.loc[mt.split == "train", "provider_id"])
    rng = np.random.default_rng(seed)
    res = []

    def add(model, split, scheme, ap, lift, units, pos, ap_lo=np.nan, ap_hi=np.nan, lift_lo=np.nan, lift_hi=np.nan, note=""):
        res.append({"model": model, "split": split, "scheme": scheme, "PR_AUC": ap, "PR_AUC_lo": ap_lo, "PR_AUC_hi": ap_hi, "lift@10%": lift, "lift_lo": lift_lo, "lift_hi": lift_hi,
                    "rows / units": units, "positives": pos, "note": note})

    for name in names:
        sc = pd.read_parquet(scores_dir / f"{name}.parquet", columns=["provider_id", "month", "score"])
        sc["month"] = pd.to_datetime(sc.month)
        d = mt[mt.split.isin(["val", "test"])].merge(sc, on=["provider_id", "month"], how="inner")
        for sp in ("val", "test"):
            x = d[d.split == sp].reset_index(drop=True)
            y, p = x.y.values, x.score.values.astype(float)
            add(name, sp, "1 all rows (as in the main evaluation)", _ap(y, p), _lift(y, p), len(x), int(y.sum()))
            groups = list(pd.Series(np.arange(len(x))).groupby(x.provider_id.values).indices.values())
            aps, lifts = [], []
            for _ in range(n_boot):
                idx = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
                aps.append(_ap(y[idx], p[idx]))
                lifts.append(_lift(y[idx], p[idx]))
            ap_ci, lift_ci = np.nanpercentile(aps, [2.5, 97.5]), np.nanpercentile(lifts, [2.5, 97.5])
            add(name, sp, "2 all rows, clinician-cluster bootstrap", _ap(y, p), _lift(y, p), len(x), int(y.sum()), ap_ci[0], ap_ci[1], lift_ci[0], lift_ci[1], f"{n_boot} resamples of clinicians")
            st = [(_ap(y[x.mi.values % H == r], p[x.mi.values % H == r]), _lift(y[x.mi.values % H == r], p[x.mi.values % H == r]), int((x.mi.values % H == r).sum())) for r in range(H)]
            add(name, sp, "3 non-overlapping origins (every 6th month)", np.nanmean([s[0] for s in st]), np.nanmean([s[1] for s in st]), int(np.mean([s[2] for s in st])), int(y.sum() / H),
                np.nanmin([s[0] for s in st]), np.nanmax([s[0] for s in st]), np.nanmin([s[1] for s in st]), np.nanmax([s[1] for s in st]), "mean and min-max over the 6 offsets")
            dr = []
            for k in range(n_draw):
                s1 = x.groupby("provider_id").sample(n=1, random_state=int(rng.integers(1 << 30)))
                dr.append((_ap(s1.y.values, s1.score.values), _lift(s1.y.values, s1.score.values.astype(float)), len(s1), int(s1.y.sum())))
            a_ = [t[0] for t in dr]
            l_ = [t[1] for t in dr]
            add(name, sp, "4 one random origin per clinician", np.nanmean(a_), np.nanmean(l_), int(np.mean([t[2] for t in dr])), int(np.mean([t[3] for t in dr])),
                *np.nanpercentile(a_, [2.5, 97.5]), *np.nanpercentile(l_, [2.5, 97.5]), f"mean and 2.5-97.5% of {n_draw} draws")
            pm = [(_ap(g.y.values, g.score.values.astype(float)), _lift(g.y.values, g.score.values.astype(float))) for _, g in x.groupby("month") if g.y.sum() > 0]
            add(name, sp, "5 month by month (top 10% within each origin month)", np.nanmean([t[0] for t in pm]), np.nanmean([t[1] for t in pm]), int(len(x) / max(len(pm), 1)), int(y.sum() / max(len(pm), 1)),
                np.nanmin([t[0] for t in pm]), np.nanmax([t[0] for t in pm]), np.nanmin([t[1] for t in pm]), np.nanmax([t[1] for t in pm]), f"mean and min-max over {len(pm)} months")
            seen = x.provider_id.isin(train_ids).values
            for flag, lab in ((True, "6a clinicians seen in training"), (False, "6b clinicians never seen in training")):
                m = seen == flag
                add(name, sp, lab, _ap(y[m], p[m]), _lift(y[m], p[m]), int(m.sum()), int(y[m].sum()), note=f"{m.mean():.1%} of the rows")
    return pd.DataFrame(res)


def plot_schemes(res, models, path):
    fig, ax = plt.subplots(2, 2, figsize=(14, 7.2))
    cols = [C["grey"], C["blue"], C["orange"], C["aqua"], C["magenta"]]
    for r, sp in enumerate(("test", "val")):
        for c, (m_, lo, hi, lab) in enumerate((("PR_AUC", "PR_AUC_lo", "PR_AUC_hi", "PR-AUC"), ("lift@10%", "lift_lo", "lift_hi", "lift@10%"))):
            a = ax[r, c]
            d = res[res.split == sp]
            schemes = sorted(d.scheme.unique())
            for j, mdl in enumerate(models):
                e = d[d.model == mdl].set_index("scheme").reindex(schemes)
                yy = np.arange(len(schemes))[::-1] + (j - (len(models) - 1) / 2) * 0.16
                err = np.vstack([(e[m_] - e[lo]).clip(lower=0).fillna(0), (e[hi] - e[m_]).clip(lower=0).fillna(0)])
                a.errorbar(e[m_], yy, xerr=err, fmt="o", ms=4, color=cols[j % len(cols)], capsize=2, lw=1, label=mdl)
            a.set(yticks=np.arange(len(schemes))[::-1], yticklabels=[s.split(" ", 1)[1] for s in schemes], title=f"{lab}, {sp}", xlabel=lab)
            a.tick_params(axis="y", labelsize=7.5)
            if r == 0 and c == 0:
                a.legend(fontsize=7, loc="lower right")
    fig.text(0.01, -0.02, "Same stored scores, five ways of counting. Bars: 95% interval (bootstrap) or min-max / 2.5-97.5% (subsample schemes). Schemes 3-5 and 6b change the evaluation set.", fontsize=8, color="#444")
    fig.tight_layout()
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------------------------------------------------
# Q1e onset-only evaluation: separate true onsets from rows whose decline the previous month's label had already flagged (notebook 25)
# ---------------------------------------------------------------------------------------------------------------------
GROUPS = ("all rows", "onset rows (previous month not positive)", "continuation rows (previous month positive)")


def onset_only_eval(model_path, any_path, panel_path, scores_dir, names, n_boot=200, seed=42):
    """Stored scores evaluated (a) on all rows, (b) on onset rows only (previous consecutive eligible origin has y = 0 or does not exist), (c) on continuation rows;
    plus recall of the global top 10% by the state of the clinician at t and by lead time. No refit."""
    con = duckdb.connect()
    mt = con.execute(f"SELECT provider_id, month, split, CAST(y AS INTEGER) AS y FROM read_parquet('{model_path}') WHERE split IN ('val', 'test')").df()
    prev = con.execute(f"""WITH b AS (SELECT provider_id, month, LAG(month) OVER w AS m_prev, LAG(CAST(y AS INTEGER)) OVER w AS y_prev
                                     FROM read_parquet('{any_path}') WINDOW w AS (PARTITION BY provider_id ORDER BY month))
                           SELECT provider_id, month,
                                  COALESCE(m_prev IS NOT NULL AND month = CAST(m_prev + INTERVAL 1 MONTH AS DATE) AND y_prev = 1, FALSE) AS prev_pos FROM b""").df()
    pan = con.execute(f"""SELECT provider_id, month, cl_total / NULLIF(cl_mean_12, 0) AS r_t,
                                 LEAD(cl_total, 1) OVER w / NULLIF(cl_mean_12, 0) AS f1, LEAD(cl_total, 2) OVER w / NULLIF(cl_mean_12, 0) AS f2,
                                 LEAD(cl_total, 3) OVER w / NULLIF(cl_mean_12, 0) AS f3, LEAD(cl_total, 4) OVER w / NULLIF(cl_mean_12, 0) AS f4,
                                 LEAD(cl_total, 5) OVER w / NULLIF(cl_mean_12, 0) AS f5, LEAD(cl_total, 6) OVER w / NULLIF(cl_mean_12, 0) AS f6
                          FROM read_parquet('{panel_path}') WINDOW w AS (PARTITION BY provider_id ORDER BY month)""").df()
    F = pan[[f"f{k}" for k in range(1, H + 1)]].values
    hit = F <= 0.5
    pan["first_k"] = np.where(hit.any(axis=1), hit.argmax(axis=1) + 1, 0)
    for df_ in (mt, prev, pan):
        df_["month"] = pd.to_datetime(df_.month)
    mt = mt.merge(prev, on=["provider_id", "month"], how="left").merge(pan[["provider_id", "month", "r_t", "first_k"]], on=["provider_id", "month"], how="left")
    mt["prev_pos"] = mt.prev_pos.fillna(False).astype(bool)
    rng = np.random.default_rng(seed)
    rows, rec = [], []
    for name in names:
        sc = pd.read_parquet(scores_dir / f"{name}.parquet", columns=["provider_id", "month", "score"])
        sc["month"] = pd.to_datetime(sc.month)
        d = mt.merge(sc, on=["provider_id", "month"], how="inner")
        for sp in ("val", "test"):
            x = d[d.split == sp].reset_index(drop=True)
            masks = {GROUPS[0]: np.ones(len(x), bool), GROUPS[1]: ~x.prev_pos.values, GROUPS[2]: x.prev_pos.values}
            for gname, m in masks.items():
                g = x[m].reset_index(drop=True)
                y, p = g.y.values, g.score.values.astype(float)
                r = {"model": name, "split": sp, "group": gname, "rows": len(g), "positives": int(y.sum()), "prevalence": y.mean(), "PR_AUC": _ap(y, p), "lift@10%": _lift(y, p)}
                if gname != GROUPS[2]:
                    idxs = list(pd.Series(np.arange(len(g))).groupby(g.provider_id.values).indices.values())
                    aps, lifts = [], []
                    for _ in range(n_boot):
                        ii = np.concatenate([idxs[i] for i in rng.integers(0, len(idxs), len(idxs))])
                        aps.append(_ap(y[ii], p[ii]))
                        lifts.append(_lift(y[ii], p[ii]))
                    r["PR_AUC_lo"], r["PR_AUC_hi"] = np.nanpercentile(aps, [2.5, 97.5])
                    r["lift_lo"], r["lift_hi"] = np.nanpercentile(lifts, [2.5, 97.5])
                rows.append(r)
            if sp != "test":
                continue
            p_all = x.score.values.astype(float)
            flag = np.zeros(len(x), bool)
            flag[np.argsort(-p_all, kind="mergesort")[:int(len(x) * 0.10)]] = True        # global top 10% of the test rows
            x["flag"] = flag
            x["r_bucket"] = pd.cut(x.r_t, [-np.inf, 0.5, 0.8, np.inf], labels=["month t < 50% of baseline", "month t 50-80%", "month t >= 80%"], right=False)
            x["lead_bucket"] = np.select([x.first_k == 1, x.first_k == 2, x.first_k >= 3], ["falls below 50% in month 1", "in month 2", "in month 3 or later"], default="never below 50%")
            for pg, pos in (("all positives", x[x.y == 1]), ("onset positives only", x[(x.y == 1) & ~x.prev_pos])):
                rec.append({"model": name, "positives": pg, "by": "total", "bucket": "all", "n": len(pos), "recall@top10%": pos.flag.mean()})
                for by, col in (("state at t", "r_bucket"), ("lead time", "lead_bucket")):
                    for b, g in pos.groupby(col, observed=True):
                        rec.append({"model": name, "positives": pg, "by": by, "bucket": str(b), "n": len(g), "recall@top10%": g.flag.mean()})
    return {"eval": pd.DataFrame(rows), "recall": pd.DataFrame(rec)}


def plot_onset_only(res, models, path):
    ev, rc = res["eval"], res["recall"]
    ev = ev[ev.split == "test"]
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.4))
    cols = [C["grey"], C["blue"], C["orange"], C["aqua"]]
    for a, (m_, lo, hi, lab) in zip(ax[:2], (("PR_AUC", "PR_AUC_lo", "PR_AUC_hi", "PR-AUC"), ("lift@10%", "lift_lo", "lift_hi", "lift@10%"))):
        for j, mdl in enumerate(models):
            e = ev[ev.model == mdl].set_index("group").reindex(list(GROUPS))
            yy = np.arange(len(GROUPS))[::-1] + (j - (len(models) - 1) / 2) * 0.17
            err = np.vstack([(e[m_] - e[lo]).clip(lower=0).fillna(0), (e[hi] - e[m_]).clip(lower=0).fillna(0)])
            a.errorbar(e[m_], yy, xerr=err, fmt="o", ms=4, color=cols[j % 4], capsize=2, lw=1, label=mdl)
        a.set(yticks=np.arange(len(GROUPS))[::-1], yticklabels=[g.replace(" (", chr(10) + "(") for g in GROUPS], title=f"{lab} by group of rows (test)", xlabel=lab)
        a.tick_params(axis="y", labelsize=7.5)
    ax[0].legend(fontsize=7, loc="lower right")
    d = rc[(rc.positives == "onset positives only") & (rc.by == "state at t")]
    buckets = ["month t < 50% of baseline", "month t 50-80%", "month t >= 80%"]
    w = 0.2
    for j, mdl in enumerate(models):
        e = d[d.model == mdl].set_index("bucket").reindex(buckets)
        ax[2].bar(np.arange(3) + (j - 1.5) * w, e["recall@top10%"] * 100, width=w, color=cols[j % 4], label=mdl)
        for i, nn in enumerate(e.n.fillna(0)):
            if j == 0:
                ax[2].text(i, 1, f"n={int(nn)}", ha="center", fontsize=7, color="#222")
    ax[2].set(xticks=range(3), xticklabels=[b.replace("month t", "month t" + chr(10)) for b in buckets], ylabel="% of onset positives in the top 10% of scores",
              title="Recall of the top 10% for true onsets, by state at t (test)")
    fig.text(0.01, -0.03, "Onset rows: the previous consecutive eligible origin of the clinician is not positive. Continuation rows: it is positive, i.e. the label had already flagged the decline one month earlier. "
             "Top 10% = global top 10% of all test rows. 95% intervals: clinician-cluster bootstrap.", fontsize=8, color="#444")
    fig.tight_layout()
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
