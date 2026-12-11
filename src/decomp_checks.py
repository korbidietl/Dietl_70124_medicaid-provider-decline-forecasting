"""Notebook 37: checks E1-E6 on the stored scores (nothing is refitted, nothing is excluded).

Population as in notebook 36: healthy-at-t eligible rows of the test window (2023-07..2024-04), original label (70% drop), outcome categories O1 continued-activity decline, O2 intermittent activity,
O3 sustained disappearance (src/decomposition.py), monthly screening budget = top 10% of the scores within each origin month, clinician-cluster bootstrap (200 resamples, identical for every model and cut).
Models: naive trend rule and tuned XGBoost (5%: notebook 11 scores; 50%: stored scores of notebook 35, seed mean).
E1  paired difference of recall / onset-event recall / lift between the tuned model and the naive rule per outcome category (the same resamples: a paired interval).
E2  the outcome categories by baseline type (continuous vs intermittent), tenure band and baseline size: recall, onset-event recall, within-group lift.
E3  profile of flagged vs unflagged onsets per outcome category (size, tenure, active months, months since zero, recent trend, billed codes).
E4  episodes and estimated lost claim lines by outcome category (category of the first origin) and the loss captured at the first origin by risk / size / risk x size (budget 10%).
E5  overlap of the outcome categories with the reporting status (a) / (b) / (c) and the criteria C0-C4 of notebook 27 (5% only).
E6  extended segmentation (list fixed in advance, ALL levels are reported): baseline type, tenure, size, billed codes, entity type, specialty family, provider type, state, origin month, and the
    outcome-defined cuts decline depth and decline speed (recall among positives only).
Outcome-defined cuts (category, depth, speed) are not known at the prediction date; the others are.
"""
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from src import decomposition as dc
from src import event_study_alt as es
from src import strengths as st
from src import thesis_style as ts
from src.eval_report import Boot
from src.paths import PROCESSED, tuned_model

SC18 = PROCESSED / "18_scores" / "B_hist_group_code_p5"
FEATS = ["active_12", "tenure_months", "months_since_zero", "n_hcpcs_mean_12", "state", "prvdr_type", "trend_3_12"]
CAT_ROWS = [dc.SHORT[k] for k in (1, 2, 3, "any")]
SHORT_LABEL = {dc.SHORT[1]: "O1", dc.SHORT[2]: "O2", dc.SHORT[3]: "O3", dc.SHORT["any"]: "O1–O3"}
ts.ENTITY.setdefault("s5", ("5% sample", "o", True, 7.0))
ts.ENTITY.setdefault("s50", ("50% sample", "D", False, 6.0))
ts.ENTITY.setdefault("risk", ("Risk", "o", True, 7.0))
ts.ENTITY.setdefault("size", ("Size", "s", False, 6.0))
ts.ENTITY.setdefault("rxs", ("Risk × size", "D", False, 6.0))


def _month(s):
    return pd.to_datetime(s).astype("datetime64[ns]")


def _cols(path, wanted):
    have = set(pq.ParquetFile(path).schema.names)
    return [c for c in wanted if c in have]


def _attach(df, scale):
    """model-table features of the test rows (and the NPPES entity type / specialty family) joined on provider_id and month."""
    path = PROCESSED / f"model_table_p{scale}.parquet"
    cols = ["provider_id", "month", "y", "ratio_fut_base", "cl_mean_12"] + FEATS
    mt = pd.read_parquet(path, columns=_cols(path, cols + ["split"]), filters=[("split", "==", "test")]).drop(columns="split")
    mt["month"] = _month(mt.month)
    drop = [c for c in mt.columns if c in df.columns and c not in ("provider_id", "month")]
    df = df.drop(columns=drop).merge(mt, on=["provider_id", "month"], how="left")
    npath = PROCESSED / f"features_nppes_p{scale}.parquet"
    if npath.exists():
        nc = _cols(npath, ["provider_id", "is_org", "taxonomy_4"])
        if len(nc) > 1:
            df = df.merge(pd.read_parquet(npath, columns=nc).drop_duplicates("provider_id"), on="provider_id", how="left")
    return df


def _finish(df):
    df = df[df.cls.notna()].copy()
    df["cls"] = df.cls.astype(int)
    df["y"] = df.y.astype(int)
    df = df.sort_values(["provider_id", "month"]).reset_index(drop=True)
    return df


def load_5(log=print):
    def sc(name, col):
        s = pd.read_parquet(SC18 / f"{name}.parquet")
        s = s[s.split == "test"][["provider_id", "month", "score"]].rename(columns={"score": col})
        s["month"] = _month(s.month)
        return s
    df = sc("B0 naive rule (-trend_3_12)", "naive").merge(sc(tuned_model(SC18.name), "tuned"), on=["provider_id", "month"])
    out = pd.read_parquet(PROCESSED / "46_outcomes_p5.parquet", columns=["provider_id", "month", "cls70", "prev70"])
    out["month"] = _month(out.month)
    df = df.merge(out, on=["provider_id", "month"], how="left").rename(columns={"cls70": "cls"})
    df["pp"] = df.prev70.isin([1, 2, 3]).values
    df = _attach(df, 5)
    pan = es._panel_small(str(PROCESSED / "panel_p5.parquet")).sort_values(["provider_id", "month"]).reset_index(drop=True)
    pan["c1"] = pan.groupby("provider_id").cl_total.shift(-1)                       # gap-free monthly grid (audit notebook 21)
    df = df.merge(pan[["provider_id", "month", "c1"]], on=["provider_id", "month"], how="left")
    df["ratio1"] = df.c1 / df.cl_mean_12.astype(float)
    df = _finish(df)
    log(f"5% test population: {len(df):,} rows, {int((df.cls > 0).sum()):,} positives, {df.provider_id.nunique():,} clinicians")
    return df


def load_50(log=print):
    from src import large_eval as le
    t = le.assemble(50)["test"]
    t["month"] = _month(t.month)
    oc = dc.outcomes_large(50, t, 0.7, log=log)
    oc["month"] = _month(oc.month)
    df = t.merge(oc[["provider_id", "month", "cls"]], on=["provider_id", "month"], how="left").rename(columns={le.NAIVE: "naive", le.TUNED: "tuned"})
    df["pp"] = df.prev_pos.values.astype(bool)
    df = _attach(df, 50)
    df = _finish(df)
    log(f"50% test population: {len(df):,} rows, {int((df.cls > 0).sum()):,} positives, {df.provider_id.nunique():,} clinicians")
    return df


def make_pop(df, n_boot=200, seed=42):
    return dc.Pop(df.provider_id.values, df.month.values, n_boot, seed)


# ---------------------------------------------------------------------------------------------------------------------
# E1 paired difference model vs naive rule
# ---------------------------------------------------------------------------------------------------------------------
def e1_paired(pop, df, a="tuned", b="naive"):
    cls, onset = df.cls.values, (df.cls.values > 0) & ~df.pp.values
    fl = {m: pop.flags(m, df[m].values, "monthly") for m in (a, b)}
    S = {m: dc._sums(pop, cls, fl[m], onset) for m in (a, b)}
    pt = {m: dc._metrics(S[m].sum(axis=0, keepdims=True)) for m in S}
    dr = {m: dc._metrics(pop.counts @ S[m]) for m in S}
    rows = []
    for key in (1, 2, 3, "any"):
        for met in ("lift@10%", "recall@10%", "event recall"):
            va, vb = float(pt[a][key][met][0]), float(pt[b][key][met][0])
            lo, hi = np.nanpercentile(dr[a][key][met] - dr[b][key][met], [2.5, 97.5])
            rows.append({"category": dc.SHORT[key], "metric": met, f"{a}": va, f"{b}": vb, "difference": va - vb, "lo": float(lo), "hi": float(hi), "interval excludes 0": bool(lo > 0 or hi < 0),
                         "onset events": float(pt[a][key]["onset events"][0])})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------------------------------
# levels of the segmentation (fixed in advance) and segment tables (E2, E6)
# ---------------------------------------------------------------------------------------------------------------------
def _top(series, pos, k):
    s = series.fillna("missing").astype(str)
    top = list(s[pos].value_counts().index[:k])
    masks = {lv: (s == lv).values for lv in top}
    masks["other"] = ~s.isin(top).values
    return masks


def make_levels(df):
    ac, ten, code = (df[c].astype(float).values for c in ("active_12", "tenure_months", "n_hcpcs_mean_12"))
    size = dc.size_band(df.cl_mean_12.values)
    pos = df.cls.values > 0
    r = df.ratio_fut_base.astype(float).values
    L = {"Baseline type": ({"continuous (12 of 12 months)": ac == 12, "intermittent (< 12 months)": ac < 12}, False),
         "Tenure (months)": ({"12–23": (ten >= 12) & (ten < 24), "24–47": (ten >= 24) & (ten < 48), "48–95": (ten >= 48) & (ten < 96), "96+": ten >= 96}, False),
         "Baseline size (lines per month)": ({b.replace("-", "–"): size == b for b in dc.BANDS}, False),
         "Billed codes (mean per month)": ({"< 2": code < 2, "2–3.9": (code >= 2) & (code < 4), "4–7.9": (code >= 4) & (code < 8), "8–15.9": (code >= 8) & (code < 16), "16+": code >= 16}, False)}
    if "is_org" in df:
        io = df.is_org.astype(float).values
        L["Entity type"] = ({"individual": io == 0, "organisation": io == 1}, False)
    if "taxonomy_4" in df:
        L["Specialty family (taxonomy)"] = (_top(df.taxonomy_4, pd.Series(pos, index=df.index), 6), False)
    L["Provider type"] = (_top(df.prvdr_type, pd.Series(pos, index=df.index), 5), False)
    L["State"] = (_top(df.state, pd.Series(pos, index=df.index), 6), False)
    L["Origin month"] = ({str(pd.Timestamp(m))[:7]: df.month.values == m for m in sorted(df.month.unique())}, False)
    L["Decline depth (mean of t+1..t+6 / baseline)"] = ({"<= 5%": pos & (r <= 0.05), "5–15%": pos & (r > 0.05) & (r <= 0.15), "15–30%": pos & (r > 0.15)}, True)
    if "ratio1" in df:
        r1 = df.ratio1.values
        L["Decline speed (month t+1 / baseline)"] = ({"<= 50% (abrupt)": pos & (r1 <= 0.5), "> 50% (gradual)": pos & (r1 > 0.5)}, True)
    return L


def segments(pop, df, dims, models=("tuned", "naive"), cats=("any",), log=print):
    rows = []
    cls, pp = df.cls.values, df.pp.values
    keep = [dc.SHORT[c] for c in cats]
    for dim, (levels, outcome_defined) in dims.items():
        for lv, mask in levels.items():
            if int(mask.sum()) == 0:
                continue
            for m in models:
                t = dc.decompose(pop, m, df[m].values, cls, pp, "monthly", mask=mask)
                rows.append(t[t.category.isin(keep)].assign(dimension=dim, level=lv, outcome_defined=outcome_defined))
        log(f"segments: {dim} done")
    return pd.concat(rows, ignore_index=True)


# ---------------------------------------------------------------------------------------------------------------------
# E3 profile of flagged vs unflagged onsets
# ---------------------------------------------------------------------------------------------------------------------
def e3_profile(pop, df):
    flag = pop.flags("tuned", df.tuned.values, "monthly")
    onset = (df.cls.values > 0) & ~df.pp.values
    cols = [("cl_mean_12", "baseline lines per month"), ("tenure_months", "tenure (months)"), ("active_12", "active months of the last 12"), ("months_since_zero", "months since a zero month"),
            ("n_hcpcs_mean_12", "billed codes per month"), ("trend_3_12", "recent trend (t-2..t / baseline)")]
    rows = []

    def one(label, group, m):
        r = {"category": label, "group": group, "rows": int(m.sum())}
        for c, name in cols:
            if c in df:
                v = df.loc[m, c].astype(float)
                r[f"{name}, median"], r[f"{name}, mean"] = float(v.median()), float(v.mean())
        r["share with an intermittent baseline (< 12 active months)"] = float((df.loc[m, "active_12"].astype(float) < 12).mean())
        return r
    for k in (1, 2, 3):
        for fl, name in ((True, "flagged (top 10% of the month)"), (False, "not flagged")):
            rows.append(one(dc.SHORT[k], name, onset & (df.cls.values == k) & (flag == fl)))
    rows.append(one("all rows (reference)", "all", np.ones(len(df), bool)))
    rows.append(one("no qualifying disruption O0 (reference)", "all", df.cls.values == 0))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------------------------------
# E4 episodes and lost claim lines by outcome category
# ---------------------------------------------------------------------------------------------------------------------
def e4_loss(df, n_boot=200, seed=42, frac=0.10, hz=6):
    t = df.copy()
    t["p"], t["size"] = t.tuned.astype(float), t.cl_mean_12.astype(float)
    t["lost"] = t["size"] * (1 - t.ratio_fut_base.astype(float)) * hz
    ep = st.episodes(t)
    pos = ep >= 0
    eps = t[pos].assign(ep=ep[pos]).groupby("ep").agg(pid=("provider_id", "first"), loss=("lost", "first"), cls=("cls", "first"), n=("y", "size"))
    ranks = {"risk": t.p.values, "size": t["size"].values, "rxs": t.p.values * t["size"].values}
    first = {}
    for name, s in ranks.items():
        f = st.monthly_flags(t, s, frac)
        g = pd.DataFrame({"ep": ep[pos], "f": f[pos]})
        first[name] = g.groupby("ep").f.first().reindex(eps.index).values.astype(bool)
    boot = Boot(eps.pid.values, n_boot, seed)
    cls, loss = eps.cls.values, eps.loss.values
    groups = {dc.SHORT[1]: cls == 1, dc.SHORT[2]: cls == 2, dc.SHORT[3]: cls == 3, "all episodes": np.ones(len(eps), bool)}

    def stats(idx):
        c, l = cls[idx], loss[idx]
        out = {}
        for g, m in groups.items():
            mm = m[idx]
            out[(g, "share of episodes")] = mm.mean()
            out[(g, "share of the estimated loss")] = l[mm].sum() / l.sum()
            for r in ranks:
                f = first[r][idx]
                out[(g, f"{r}: detected at the first origin")] = f[mm].mean() if mm.any() else np.nan
                out[(g, f"{r}: share of the group's loss captured at the first origin")] = (f[mm] * l[mm]).sum() / l[mm].sum() if mm.any() else np.nan
        return out
    pt = stats(np.arange(len(eps)))
    bs = pd.DataFrame([stats(i) for i in boot.idx])
    rows = []
    for (g, met), v in pt.items():
        lo, hi = np.nanpercentile(bs[(g, met)], [2.5, 97.5])
        rows.append({"category of the first origin": g, "metric": met, "value": float(v), "lo": float(lo), "hi": float(hi), "episodes": int(groups[g].sum())})
    info = {"episodes": len(eps), "positive rows": int(pos.sum()), "origins per episode": float(eps.n.mean()), "episodes with one origin": float((eps.n == 1).mean())}
    return pd.DataFrame(rows), info


# ---------------------------------------------------------------------------------------------------------------------
# E5 overlap of the outcome categories with the reporting status (5% only)
# ---------------------------------------------------------------------------------------------------------------------
def e5_overlap():
    oc = pd.read_parquet(PROCESSED / "35_outcome_categories_p5.parquet")
    oc["month"] = _month(oc.month)
    out = pd.read_parquet(PROCESSED / "46_outcomes_p5.parquet", columns=["provider_id", "month", "cls70"])
    out["month"] = _month(out.month)
    d = oc.merge(out, on=["provider_id", "month"], how="inner")
    d = d[d.cls70 > 0]
    d["category"] = d.cls70.map({1: dc.SHORT[1], 2: dc.SHORT[2], 3: dc.SHORT[3]})
    ct = pd.crosstab(d.category, d.cat)
    ct.columns = [{"a": "(a) observed", "b": "(b) potentially reporting-affected", "c": "(c) unresolved"}.get(c, c) for c in ct.columns]
    share = ct.div(ct.sum(axis=1), axis=0)
    crit = {c: d.groupby("category")[c].mean() for c in ("c0_no_cells", "c1_exposure", "c2_fade_floor", "c3_intermittent", "c4_temporary") if c in d}
    return ct, share, pd.DataFrame(crit)


# ---------------------------------------------------------------------------------------------------------------------
# figures (thesis style)
# ---------------------------------------------------------------------------------------------------------------------
def fig_e1(ctx, tabs):
    """tabs {'s5': e1 table, 's50': e1 table}; difference tuned minus naive in percentage points (recall) or lift units."""
    for key, met, scale, ylab in (("event_recall", "event recall", 100.0, "Onset-event recall: tuned minus naive (percentage points)"), ("lift", "lift@10%", 1.0, "Lift@10%: tuned minus naive")):
        rows = []
        for sk, t in tabs.items():
            for _, r in t[t.metric == met].iterrows():
                rows.append({"model": sk, "category": r.category, "d": r.difference * scale, "lo": r.lo * scale, "hi": r.hi * scale})
        d = pd.DataFrame(rows)
        fig, ax = ts.new_figure((4.6, 3.9))
        cats = [(c, SHORT_LABEL[c]) for c in CAT_ROWS]
        top = ts.pointrange(ax, d, cats, [(k, k) for k in tabs], "d", "lo", "hi", dodge=0.22)
        bottom = min(0.0, float(d.lo.min()))
        ts.refline(ax, 0.0)
        ts.set_yrange(ax, top, bottom=bottom - 0.05 * (top - bottom))
        ax.set_xlabel("Outcome category")
        ax.set_ylabel(ylab)
        ts.legend_items(ax, [ts.entity_handle(k) for k in tabs], [ts.ENTITY[k][0] for k in tabs], ncol=1)
        ctx.emit(f"51_e1_model_vs_naive__{key}", fig, ax)


def fig_e4(ctx, scale, tab):
    import matplotlib.pyplot as plt  # noqa: F401
    comp = tab[tab.metric.isin(["share of episodes", "share of the estimated loss"])]
    cats = [dc.SHORT[1], dc.SHORT[2], dc.SHORT[3]]
    fig, ax = ts.new_figure()
    x = np.arange(3)
    top = 0.0
    for k, (met, fill) in enumerate((("share of episodes", ts.GREY["light"]), ("share of the estimated loss", ts.GREY["dark"]))):
        d = comp[comp.metric == met].set_index("category of the first origin").reindex(cats)
        v, lo, hi = d.value.values * 100, d.lo.values * 100, d.hi.values * 100
        ts.bars(ax, x + (k - 0.5) * 0.38, v, 0.36, fill, err=[np.clip(v - lo, 0, None), np.clip(hi - v, 0, None)])
        top = max(top, float(np.nanmax(hi)))
    ax.set_xticks(x)
    ax.set_xticklabels([SHORT_LABEL[c] for c in cats])
    ax.set_xlim(-0.6, 2.6)
    ts.set_yrange(ax, top)
    ax.set_xlabel("Outcome category of the episode (first origin)")
    ax.set_ylabel("% of all episodes / of the estimated loss")
    ts.legend_items(ax, [ts.patch(ts.GREY["light"]), ts.patch(ts.GREY["dark"])], ["Share of episodes", "Share of the estimated lost claim lines"], ncol=1)
    ctx.emit(f"51_e4_loss_by_category__composition_{scale}", fig, ax)
    det = tab[tab.metric.str.endswith("share of the group's loss captured at the first origin")].copy()
    det["model"] = det.metric.str.split(":").str[0]
    det = det.rename(columns={"category of the first origin": "category"})
    cats2 = [(c, SHORT_LABEL[c]) for c in cats] + [("all episodes", "All")]
    d2 = det.rename(columns={"value": "v"})
    fig, ax = ts.new_figure()
    top = ts.pointrange(ax, d2, cats2, [("risk", "risk"), ("size", "size"), ("rxs", "rxs")], "v", "lo", "hi", scale=100.0, dodge=0.2)
    ts.set_yrange(ax, top, band=0.22)
    ax.set_xlabel("Outcome category of the episode (first origin)")
    ax.set_ylabel("% of the group's lost claim lines captured")
    ts.legend_inside(ax, ["risk", "size", "rxs"])
    ctx.emit(f"51_e4_loss_by_category__captured_{scale}", fig, ax)


def _dotchart(ctx, stem, rows, value, lo, hi, scale, xlabel, ref=None):
    fig, ax = ts.new_figure((5.8, 0.17 * len(rows) + 1.3))
    y = np.arange(len(rows))[::-1]
    v, l, h = rows[value].values * scale, rows[lo].values * scale, rows[hi].values * scale
    ax.errorbar(v, y, xerr=[np.clip(v - l, 0, None), np.clip(h - v, 0, None)], fmt="none", ecolor=ts.INK, elinewidth=ts.LW, capsize=2.2, capthick=ts.LW, zorder=3)
    ax.plot(v, y, ls="none", marker="o", ms=4.8, mfc=ts.INK, mec=ts.INK, zorder=4)
    prev = None
    for yy, g in zip(y, rows.dimension):
        if prev is not None and g != prev:
            ts._ignore(ax.axhline(yy + 0.5, color=ts.INK, lw=0.5, ls=ts.LS["dotted"], zorder=1))
        prev = g
    ax.set_yticks(y)
    short = {"Decline depth (mean of t+1..t+6 / baseline)": "Depth", "Decline speed (month t+1 / baseline)": "Speed", "Baseline size (lines per month)": "Size", "Specialty family (taxonomy)": "Specialty",
             "Billed codes (mean per month)": "Codes", "Tenure (months)": "Tenure", "Baseline type": "Baseline", "Entity type": "Entity", "Provider type": "Type", "State": "State"}
    ax.set_yticklabels([f"{short.get(d, d)}: {lv}" if i == 0 or rows.dimension.iloc[i - 1] != d else lv for i, (d, lv) in enumerate(zip(rows.dimension, rows.level))], fontsize=8)
    ax.set_ylim(-0.7, len(rows) - 0.3)
    if ref is not None:
        ts._ignore(ax.axvline(ref, color=ts.INK, lw=0.8, ls=ts.LS["dashed"], zorder=1))
    ax.set_xlabel(xlabel)
    ax._thesis_horizontal_y = True
    ctx.emit(stem, fig, ax)


def fig_map(ctx, scale, seg, maxrows=40):
    """predictability map: recall@10% and within-group lift@10% of the tuned model by segment (rows with at least 20 positives)."""
    t = seg[(seg.model == "tuned") & (seg.dimension != "Origin month")].copy()
    t = t[t.rows >= 20]
    order = list(dict.fromkeys(t.dimension))
    t["o"] = t.dimension.map({d: i for i, d in enumerate(order)})
    t = t.sort_values(["o"], kind="stable").reset_index(drop=True)
    _dotchart(ctx, f"51_e6_predictability_map__recall_{scale}", t.head(maxrows), "recall@10%", "recall@10% lo", "recall@10% hi", 100.0, "Recall@10% (% of the group's positives flagged)", ref=10.0)
    t2 = t[~t.outcome_defined].copy()
    _dotchart(ctx, f"51_e6_predictability_map__lift_{scale}", t2.head(maxrows), "lift@10%", "lift@10% lo", "lift@10% hi", 1.0, "Lift@10% within the group", ref=1.0)
