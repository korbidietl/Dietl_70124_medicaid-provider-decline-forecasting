"""Operational evaluation under a monthly screening budget and within-group performance of the decline model (notebook 32).

Model: the tuned own-history XGBoost of notebook 11 (stored scores, label = sustained 70% decline). Nothing is refitted here.
A  operational evaluation: every test month the top share (5% / 10%) of that month's eligible rows is flagged under four rankings:
     risk (model score) | size (baseline claim lines per month) | risk x size (score x baseline lines = expected loss, up to a constant) | random (mean of 20 draws)
   Events are EPISODES: consecutive monthly origins of one clinician with y = 1 form one episode (repeated months of the same decline are not independent events).
   An episode is detected if the clinician is flagged at ANY of its origins, and detected EARLY if flagged at its FIRST origin. The estimated loss of an episode =
   baseline lines per month x (1 - mean lines t+1..t+6 / baseline) x 6 at its first origin, i.e. recorded Medicaid claim lines, NOT a demonstrated loss of patient access.
   Frontier: score x baseline^gamma for gamma = 0 (pure risk) ... 3 shows the trade-off between detected episodes and captured loss.
B  strengths: within-group lift@10% (ranking inside the group), precision / recall of the global top-10% cut, and consistency over periods
   (test, first and second half of the test window, validation when scores exist); recall among positives by decline type, outcome category, size, baseline type, first origin.
   Strata are fixed in advance (not mined); a strength is called consistent only if the within-group lift exceeds the overall lift in every available period.
Clinician-cluster bootstrap everywhere (episodes are resampled by clinician; the monthly flags themselves are not re-drawn).
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from src.eval_report import Boot
from src.pause_label import BANDS
from src.target_eda import C

BUDGETS = (0.05, 0.10)
GAMMAS = (0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0)
HZ = 6


def load(cat_path, score_path, model_path=None):
    cat = pd.read_parquet(cat_path)
    cat["month"] = pd.to_datetime(cat.month)
    sc = pd.read_parquet(score_path)
    sc["month"] = pd.to_datetime(sc.month)
    sc = sc[["provider_id", "month", "score"]].rename(columns={"score": "p"})
    d = cat.merge(sc, on=["provider_id", "month"], how="inner")
    d["trend"] = np.nan
    if model_path is not None:
        try:
            tr = pd.read_parquet(model_path, columns=["provider_id", "month", "trend_3_12"])
            tr["month"] = pd.to_datetime(tr.month)
            d = d.drop(columns="trend").merge(tr.rename(columns={"trend_3_12": "trend"}), on=["provider_id", "month"], how="left")
        except Exception as e:                                            # trend strata are optional
            print("trend_3_12 not available:", e)
    d = d[d.split.isin(["val", "test"])].sort_values(["provider_id", "month"]).reset_index(drop=True)
    d["y"] = d.y.astype(int)
    d["onset"] = d.onset.fillna(False).astype(bool)
    d["p"] = d.p.astype(float)
    d["size"] = d.cl_mean_12.astype(float)
    d["band5"] = pd.cut(d["size"], [50, 100, 500, 1000, np.inf], labels=BANDS, right=False).astype(str)
    d["cont"] = (d.active_12.astype(float) == 12)
    d["lost"] = d["size"] * (1 - d.ratio_fut_base.astype(float)) * HZ
    return d


# ---------------------------------------------------------------------------------------------------------------------
# A operational evaluation
# ---------------------------------------------------------------------------------------------------------------------
def monthly_flags(t, score, frac, seed=0):
    rng = np.random.default_rng(seed)
    s = pd.Series(np.asarray(score, dtype=float) + rng.random(len(t)) * 1e-9 * (1 + np.abs(np.asarray(score, dtype=float)).max()))
    g = t.month.values
    n = s.groupby(g).transform("size").values
    r = s.groupby(g).rank(ascending=False, method="first").values
    return r <= np.ceil(frac * n)


def episodes(t):
    mi = (t.month.dt.year * 12 + t.month.dt.month).values
    same = (t.provider_id.values[1:] == t.provider_id.values[:-1]) & (mi[1:] - mi[:-1] == 1) & (t.y.values[1:] == 1) & (t.y.values[:-1] == 1)
    cont = np.concatenate([[False], same])
    pos = t.y.values == 1
    new = pos & ~cont
    ep = np.where(pos, np.cumsum(new), -1)
    return ep


def _ci(v):
    v = np.asarray(v, dtype=float)
    return np.nanpercentile(v, [2.5, 97.5])


def ops_eval(d, n_boot=200, seed=42, n_random=20):
    t = d[d.split == "test"].reset_index(drop=True)
    ep = episodes(t)
    t["ep"] = ep
    pos = t[t.ep >= 0]
    eps = pos.groupby("ep").agg(pid=("provider_id", "first"), loss=("lost", "first"), cat=("cat", "first"), band=("band5", "first"), n_origins=("y", "size"), cont=("cont", "first"))
    boot = Boot(eps.pid.values, n_boot, seed)
    info = pd.DataFrame({"test rows": [len(t)], "positive rows": [int((t.y == 1).sum())], "episodes": [len(eps)], "mean origins per episode": [eps.n_origins.mean()],
                         "episodes with 1 origin": [float((eps.n_origins == 1).mean())], "months in the test window": [t.month.nunique()]})
    rankings = {"risk (model score)": t.p.values, "size (baseline lines)": t["size"].values, "risk x size (expected loss)": t.p.values * t["size"].values}
    rows, by_cat, by_band = [], [], []
    for frac in BUDGETS:
        sets = {k: [monthly_flags(t, v, frac)] for k, v in rankings.items()}
        sets["random (mean of draws)"] = [monthly_flags(t, np.random.default_rng(100 + i).random(len(t)), frac) for i in range(n_random)]
        for name, flist in sets.items():
            res = []
            for f in flist:
                fp = f[t.ep.values >= 0]
                g = pd.DataFrame({"ep": t.ep.values[t.ep.values >= 0], "f": fp})
                any_ = g.groupby("ep").f.max().reindex(eps.index).values.astype(bool)
                first = g.groupby("ep").f.first().reindex(eps.index).values.astype(bool)
                res.append((any_, first, f))
            any_ = np.mean([r[0] for r in res], axis=0)
            first = np.mean([r[1] for r in res], axis=0)
            loss = eps.loss.values
            flag_rows = res[0][2]
            row = {"budget": f"{frac:.0%} of each month's rows", "ranking": name, "flagged rows": int(round(np.mean([r[2].sum() for r in res]))),
                   "distinct clinicians flagged": int(round(np.mean([len(np.unique(t.provider_id.values[r[2]])) for r in res]))),
                   "precision of flagged rows (y = 1)": float(np.mean([t.y.values[r[2]].mean() for r in res])),
                   "episodes detected (any origin)": float(any_.mean()), "episodes detected early (first origin)": float(first.mean()),
                   "estimated lost lines captured": float((any_ * loss).sum() / loss.sum()),
                   "estimated lost lines captured early (first origin)": float((first * loss).sum() / loss.sum())}
            bs = np.array([[any_[i].mean(), first[i].mean(), (any_[i] * loss[i]).sum() / loss[i].sum(), (first[i] * loss[i]).sum() / loss[i].sum()] for i in boot.idx])
            for j, c in enumerate(("episodes detected (any origin)", "episodes detected early (first origin)", "estimated lost lines captured", "estimated lost lines captured early (first origin)")):
                row[c + " lo"], row[c + " hi"] = _ci(bs[:, j])
            row["episodes detected per 100 flagged rows"] = row["episodes detected (any origin)"] * len(eps) / max(row["flagged rows"], 1) * 100
            row["lost lines captured per flagged row"] = float((any_ * loss).sum() / max(row["flagged rows"], 1))
            rows.append(row)
            if frac == 0.10:
                for lab, key, store in (("category", "cat", by_cat), ("size", "band", by_band)):
                    for lv, ix in eps.groupby(key).indices.items():
                        store.append({"ranking": name, key: lv, "episodes": len(ix), "detected (any origin)": float(any_[ix].mean()), "detected early": float(first[ix].mean()),
                                      "share of the group's estimated loss captured": float((any_[ix] * loss[ix]).sum() / max(loss[ix].sum(), 1e-9))})
    # frontier over gamma at 10%
    fr = []
    for g_ in GAMMAS:
        f = monthly_flags(t, t.p.values * t["size"].values ** g_, 0.10)
        gg = pd.DataFrame({"ep": t.ep.values[t.ep.values >= 0], "f": f[t.ep.values >= 0]})
        any_ = gg.groupby("ep").f.max().reindex(eps.index).values.astype(bool)
        first = gg.groupby("ep").f.first().reindex(eps.index).values.astype(bool)
        fr.append({"gamma (score x baseline^gamma)": g_, "episodes detected (any origin)": float(any_.mean()), "estimated lost lines captured": float((any_ * eps.loss.values).sum() / eps.loss.sum()),
                   "episodes detected early (first origin)": float(first.mean()), "estimated lost lines captured early (first origin)": float((first * eps.loss.values).sum() / eps.loss.sum()),
                   "precision of flagged rows (y = 1)": float(t.y.values[f].mean())})
    return {"info": info, "ops": pd.DataFrame(rows), "by_cat": pd.DataFrame(by_cat), "by_band": pd.DataFrame(by_band), "frontier": pd.DataFrame(fr)}


def plot_ops(o, path):
    ops = o["ops"]
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.8))
    names = ["risk (model score)", "size (baseline lines)", "risk x size (expected loss)", "random (mean of draws)"]
    cols = [C["aqua"], C["orange"], C["blue"], C["grey"]]
    for a, (col, ttl) in zip(ax[:2], (("episodes detected (any origin)", "decline episodes detected"), ("estimated lost lines captured", "share of estimated lost claim lines captured"))):
        for bi, b in enumerate(ops.budget.unique()):
            x = ops[ops.budget == b].set_index("ranking").reindex(names)
            xx = np.arange(len(names)) + (bi - 0.5) * 0.38
            err = np.vstack([(x[col] - x[col + " lo"]).clip(lower=0), (x[col + " hi"] - x[col]).clip(lower=0)])
            a.bar(xx, x[col] * 100, width=0.36, color=cols, alpha=0.55 if bi == 0 else 1.0, yerr=err * 100, capsize=2, label=b)
        a.set(xticks=range(len(names)), xticklabels=[n.replace(" (", chr(10) + "(") for n in names], ylabel="%", title=ttl)
        a.tick_params(axis="x", labelsize=8)
    ax[0].legend(fontsize=8, title="light = 5%, dark = 10%", title_fontsize=7)
    fr = o["frontier"]
    a = ax[2]
    a.plot(fr["episodes detected (any origin)"] * 100, fr["estimated lost lines captured"] * 100, color=C["blue"], marker="o")
    for _, r in fr.iterrows():
        a.annotate(f"{r.iloc[0]:g}", (r["episodes detected (any origin)"] * 100, r["estimated lost lines captured"] * 100), textcoords="offset points", xytext=(4, 4), fontsize=8)
    r10 = ops[ops.budget == ops.budget.unique()[-1]].set_index("ranking")
    for n, c in (("size (baseline lines)", C["orange"]), ("random (mean of draws)", C["grey"])):
        a.scatter(r10.loc[n, "episodes detected (any origin)"] * 100, r10.loc[n, "estimated lost lines captured"] * 100, color=c, s=60, zorder=3, label=n)
    a.set(xlabel="% of episodes detected", ylabel="% of estimated lost lines captured", title="trade-off at a 10% budget (labels = gamma in score x baseline^gamma)")
    a.legend(fontsize=8)
    fig.text(0.01, -0.03, "Test window, 5% sample. Episode = consecutive monthly origins with y = 1. Loss = recorded Medicaid claim lines (baseline x drop x 6 months).", fontsize=8, color="#444")
    fig.tight_layout()
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------------------------------------------------
# B strengths
# ---------------------------------------------------------------------------------------------------------------------
def lift_k(y, p, k=0.10):
    if len(y) < 30 or y.sum() == 0:
        return np.nan
    m = max(int(len(y) * k), 1)
    return y[np.argsort(-p, kind="mergesort")[:m]].mean() / y.mean()


def strata(d, n_boot=100, seed=42):
    test = (d.split == "test").values
    mths = np.sort(d.month[test].unique())
    half = mths[len(mths) // 2]
    periods = {"test": test, "test, first half": test & (d.month.values < half), "test, second half": test & (d.month.values >= half), "validation": (d.split == "val").values}
    periods = {k: v for k, v in periods.items() if v.sum() > 0}
    y, p = d.y.values, d.p.values
    overall = {k: lift_k(y[m], p[m]) for k, m in periods.items()}
    cut = {k: np.quantile(p[m], 0.90) for k, m in periods.items()}
    st = {"baseline type": {"continuous (12 of 12 months)": d.cont.values, "intermittent (< 12 months)": ~d.cont.values},
          "baseline size (claim lines/month)": {b: (d.band5 == b).values for b in BANDS},
          "evaluation rows": {"all rows": np.ones(len(d), bool), "first-origin rows (previous row not positive)": d.onset.values}}
    if d.trend.notna().any():
        qs = np.nanquantile(d.trend.values[test], [0.25, 0.5, 0.75])
        lab = np.digitize(d.trend.fillna(np.nan).values, qs)
        names = ["trend_3_12 Q1 (lowest)", "Q2", "Q3", "Q4 (highest)"]
        st["recent trend (trend_3_12 quartile of the test rows)"] = {n: (lab == i) & d.trend.notna().values for i, n in enumerate(names)}
    rows = []
    for sname, levels in st.items():
        for lv, m in levels.items():
            r = {"stratifier": sname, "level": lv}
            mt = m & test
            r.update({"test rows": int(mt.sum()), "test positives": int(y[mt].sum()), "prevalence": y[mt].mean() if mt.any() else np.nan})
            if mt.sum() > 30 and y[mt].sum() > 0:
                r["lift@10% within the group"] = lift_k(y[mt], p[mt])
                b = Boot(d.provider_id.values[mt], n_boot, seed)
                bs = np.array([lift_k(y[mt][i], p[mt][i]) for i in b.idx])
                r["lift lo"], r["lift hi"] = _ci(bs)
                fl = p[mt] >= cut["test"]
                r["share of the group flagged by the global top-10% cut"] = fl.mean()
                r["precision of those flags"] = y[mt][fl].mean() if fl.any() else np.nan
                r["recall (share of the group's positives flagged)"] = fl[y[mt] == 1].mean()
            flags = []
            for pn, pm in periods.items():
                mp = m & pm
                r[f"lift: {pn}"] = lift_k(y[mp], p[mp])
                flags.append(r[f"lift: {pn}"] > overall[pn] if not np.isnan(r[f"lift: {pn}"]) else np.nan)
            ok = [f for f in flags if f is not np.nan and not (isinstance(f, float) and np.isnan(f))]
            r["above the overall lift in every period"] = bool(len(ok) > 0 and all(ok))
            rows.append(r)
    ov = pd.DataFrame([{"period": k, "rows": int(m.sum()), "positives": int(y[m].sum()), "overall lift@10%": overall[k], "global cut (score)": cut[k]} for k, m in periods.items()])
    return pd.DataFrame(rows), ov


def recall_by_group(d, n_boot=100, seed=42):
    t = d[(d.split == "test")].reset_index(drop=True)
    cut10, cut5 = np.quantile(t.p, 0.90), np.quantile(t.p, 0.95)
    pos = t[t.y == 1].copy()
    pos["f10"], pos["f5"] = pos.p >= cut10, pos.p >= cut5
    pos["decline type"] = np.where(pos.ratio_fut_base.astype(float) <= 0.05, "near-complete stop (<= 5% of baseline)", "partial decline (5-30% of baseline)")
    pos["origin"] = np.where(pos.onset, "first origin", "repeated month of a decline")
    pos["baseline type"] = np.where(pos.cont, "continuous baseline", "intermittent baseline")
    pos["outcome category"] = pos["cat"].astype(str)
    groups = {"all positives": None, "decline type": "decline type", "outcome category": "outcome category", "baseline size": "band5", "baseline type": "baseline type", "origin": "origin"}
    if pos.trend.notna().any():
        qs = np.nanquantile(t.trend.values, [0.25, 0.5, 0.75])
        pos["trend quartile"] = np.where(pos.trend.isna(), "missing", pd.Series(np.digitize(pos.trend.fillna(0).values, qs)).map({0: "Q1 (lowest)", 1: "Q2", 2: "Q3", 3: "Q4 (highest)"}).values)
        groups["recent trend (trend_3_12)"] = "trend quartile"
    rows = []
    for gname, col in groups.items():
        items = [("all", np.ones(len(pos), bool))] if col is None else [(lv, (pos[col] == lv).values) for lv in sorted(pos[col].astype(str).unique())]
        for lv, m in items:
            if m.sum() < 20:
                continue
            b = Boot(pos.provider_id.values[m], n_boot, seed)
            f10, f5 = pos.f10.values[m], pos.f5.values[m]
            r10 = np.array([f10[i].mean() for i in b.idx])
            lo, hi = _ci(r10)
            rows.append({"grouping": gname, "level": lv, "positive rows": int(m.sum()), "recall @ top 10%": float(f10.mean()), "lo": lo, "hi": hi, "recall @ top 5%": float(f5.mean())})
    return pd.DataFrame(rows), cut10


def plot_strengths(sdf, rdf, ov, path):
    fig, ax = plt.subplots(1, 2, figsize=(17, 7.5))
    s = sdf[sdf["lift@10% within the group"].notna()].copy().iloc[::-1]
    y = np.arange(len(s))
    col = np.where(s["above the overall lift in every period"], C["aqua"], C["grey"])
    a = ax[0]
    a.errorbar(s["lift@10% within the group"], y, xerr=np.vstack([(s["lift@10% within the group"] - s["lift lo"]).clip(lower=0), (s["lift hi"] - s["lift@10% within the group"]).clip(lower=0)]), fmt="none", ecolor="#999", capsize=2)
    a.scatter(s["lift@10% within the group"], y, c=col, s=40, zorder=3)
    a.axvline(float(ov.loc[ov.period == "test", "overall lift@10%"].iloc[0]), color="#444", ls=":", lw=1)
    a.set(yticks=y, yticklabels=[f"{r.stratifier.split(' (')[0]}: {r.level}" for r in s.itertuples()], xlabel="lift@10% (ranking inside the group)", title="Within-group lift on the test rows (green = above the overall lift in every available period)")
    a.tick_params(axis="y", labelsize=7.5)
    r = rdf.iloc[::-1]
    y2 = np.arange(len(r))
    b = ax[1]
    b.barh(y2, r["recall @ top 10%"] * 100, color=C["blue"], xerr=np.vstack([(r["recall @ top 10%"] - r["lo"]).clip(lower=0), (r["hi"] - r["recall @ top 10%"]).clip(lower=0)]) * 100, capsize=2)
    b.axvline(10, color="#444", ls=":", lw=1)
    b.set(yticks=y2, yticklabels=[f"{g}: {l}"[:58] for g, l in zip(r.grouping, r.level)], xlabel="% of positive rows flagged by the global top-10% cut", title="Which declines does the model catch? (recall by group)")
    b.tick_params(axis="y", labelsize=7.5)
    fig.text(0.01, -0.01, "Original decline label, own-history tuned XGBoost (stored scores), test rows, 5% sample, clinician-cluster bootstrap. Dotted lines: overall lift / chance recall (10%).", fontsize=8, color="#444")
    fig.tight_layout()
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
