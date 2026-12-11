"""Evaluation of the stored scores of notebooks 11 and 15 (notebook 24); nothing is refitted.

Primary metrics: PR-AUC and lift@10% (flag the 10% highest scores of the test rows). Secondary: F1 and balanced accuracy (BA) at thresholds chosen on VALIDATION
(F1-optimal / BA-optimal) and applied unchanged to test. All 95% intervals: clinician-cluster bootstrap (resample clinicians with all their months), the same
resamples for every model, so differences are paired.
Future claim volume: lost volume of a decline = cl_mean_12 x (1 - ratio_fut_base) (claim lines per month lost between baseline and the horizon mean; 0 for non-declines).
vol_recall@10% = share of the lost volume of all declines that sits in the top 10% of scores, events_recall@10% = share of the decline events (y = 1 rows) in the top 10%.
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_curve

from src.target_eda import C

K = 0.10
METRICS = ["PR-AUC", "lift@10%", "F1", "BA"]


def load_scored(model_path, scores_dir, names):
    """names: label -> score file stem. Returns label -> rows (val, test) with y, baseline, future ratio and score; row order identical across models (checked)."""
    mt = pd.read_parquet(model_path, columns=["provider_id", "month", "split", "y", "cl_mean_12", "ratio_fut_base"])
    mt["month"] = pd.to_datetime(mt.month)
    mt = mt[mt.split.isin(["val", "test"])]
    out = {}
    for lab, stem in names.items():
        sc = pd.read_parquet(scores_dir / f"{stem}.parquet", columns=["provider_id", "month", "score"])
        sc["month"] = pd.to_datetime(sc.month)
        out[lab] = mt.merge(sc, on=["provider_id", "month"], how="inner").reset_index(drop=True)
    first = next(iter(out.values()))
    for lab, d in out.items():
        assert len(d) == len(first) and (d.provider_id.values == first.provider_id.values).all() and (d.month.values == first.month.values).all(), f"row sets differ: {lab}"
    return out


class Boot:
    def __init__(self, provider_ids, n_boot, seed):
        groups = list(pd.Series(np.arange(len(provider_ids))).groupby(provider_ids).indices.values())
        rng = np.random.default_rng(seed)
        self.idx = [np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))]).astype(np.int32) for _ in range(n_boot)]


def thresholds(yv, pv):
    pr, rc, th = precision_recall_curve(yv, pv)
    f1 = 2 * pr[:-1] * rc[:-1] / np.clip(pr[:-1] + rc[:-1], 1e-12, None)
    fpr, tpr, th2 = roc_curve(yv, pv)
    return float(th[int(np.nanargmax(f1))]), float(th2[int(np.argmax(tpr - fpr))])


def point_stats(y, p, t_f1, t_ba):
    m = max(int(len(y) * K), 1)
    lift = y[np.argsort(-p, kind="mergesort")[:m]].mean() / y.mean()
    pos, neg = y == 1, y == 0

    def f1_(t):
        pr = p >= t
        tp = (pr & pos).sum()
        return 2 * tp / max(2 * tp + (pr & neg).sum() + ((~pr) & pos).sum(), 1)

    def ba_(t):
        pr = p >= t
        return ((pr & pos).sum() / max(pos.sum(), 1) + ((~pr) & neg).sum() / max(neg.sum(), 1)) / 2
    return np.array([average_precision_score(y, p), lift, f1_(t_f1), ba_(t_ba)])


def headline(dfs, n_boot=200, seed=42):
    """One row per model: primary and secondary metrics on test with clinician-cluster bootstrap intervals."""
    dt0 = next(iter(dfs.values()))
    dt0 = dt0[dt0.split == "test"].reset_index(drop=True)
    boot = Boot(dt0.provider_id.values, n_boot, seed)
    rows, P, B = [], {}, {}
    for lab, d in dfs.items():
        dv, dt = d[d.split == "val"], d[d.split == "test"].reset_index(drop=True)
        t_f1, t_ba = thresholds(dv.y.values.astype(int), dv.score.values.astype(float))
        y, p = dt.y.values.astype(int), dt.score.values.astype(float)
        P[lab] = point_stats(y, p, t_f1, t_ba)
        B[lab] = np.array([point_stats(y[i], p[i], t_f1, t_ba) for i in boot.idx])
        lo, hi = np.percentile(B[lab], [2.5, 97.5], axis=0)
        r = {"model": lab, "test rows": len(y), "positives": int(y.sum())}
        for j, m in enumerate(METRICS):
            r[m], r[m + " lo"], r[m + " hi"] = P[lab][j], lo[j], hi[j]
        r["flagged share, F1 threshold"], r["flagged share, BA threshold"] = float((p >= t_f1).mean()), float((p >= t_ba).mean())
        rows.append(r)
    return pd.DataFrame(rows), P, B, boot


def paired(P, B, pairs):
    """pairs: (model, reference, description). Paired difference with a bootstrap interval; verdict per metric: 'excludes 0' or 'includes 0'."""
    rows = []
    for a, b, desc in pairs:
        d = B[a] - B[b]
        lo, hi = np.percentile(d, [2.5, 97.5], axis=0)
        r = {"comparison": desc, "model": a, "reference": b}
        for j, m in enumerate(METRICS):
            r["d " + m] = P[a][j] - P[b][j]
            r["d " + m + " 95% CI"] = f"[{lo[j]:+.4f}, {hi[j]:+.4f}]" if m != "lift@10%" else f"[{lo[j]:+.2f}, {hi[j]:+.2f}]"
            r[m + ": CI"] = "excludes 0" if (lo[j] > 0 or hi[j] < 0) else "includes 0"
        rows.append(r)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------------------------------
# future claim volume
# ---------------------------------------------------------------------------------------------------------------------
def lost_volume(d):
    return (d["cl_mean_12"] * (1 - d["ratio_fut_base"])).clip(lower=0).fillna(0).values


def volume_table(dt, scores, boot, mask=None):
    """Top 10% by each score: share of decline events and share of lost claim volume caught. mask restricts the declines that count (e.g. onsets only)."""
    y = dt.y.values.astype(int)
    w = lost_volume(dt) * y
    mask = np.ones(len(y), bool) if mask is None else mask

    def stat(idx, p):
        yy, ww, pp, mm = y[idx], w[idx], p[idx], mask[idx]
        sel = np.zeros(len(idx), bool)
        sel[np.argsort(-pp, kind="mergesort")[:int(len(idx) * K)]] = True
        return (yy * sel * mm).sum() / max((yy * mm).sum(), 1), (ww * sel * mm).sum() / max((ww * mm).sum(), 1e-12)
    rows = []
    allidx = np.arange(len(y))
    for lab, p in scores.items():
        pt = stat(allidx, p)
        bs = np.array([stat(i, p) for i in boot.idx])
        lo, hi = np.percentile(bs, [2.5, 97.5], axis=0)
        rows.append({"score": lab, "events in top 10%": pt[0], "events lo": lo[0], "events hi": hi[0], "lost volume in top 10%": pt[1], "volume lo": lo[1], "volume hi": hi[1],
                     "volume share / event share": pt[1] / pt[0]})
    rows.append({"score": "random flagging (expectation)", "events in top 10%": K, "lost volume in top 10%": K, "volume share / event share": 1.0})
    return pd.DataFrame(rows)


def capture_curves(dt, scores, grid=np.linspace(0, 0.30, 31)):
    y = dt.y.values.astype(int)
    w = lost_volume(dt) * y
    out = {}
    for lab, p in scores.items():
        o = np.argsort(-p, kind="mergesort")
        ce, cw = np.cumsum(y[o]) / y.sum(), np.cumsum(w[o]) / w.sum()
        k = np.maximum((grid * len(y)).astype(int) - 1, 0)
        out[lab] = (grid, np.where(grid > 0, ce[k], 0), np.where(grid > 0, cw[k], 0))
    return out


BANDS = [(50, 100, "50-100"), (100, 500, "100-500"), (500, 1000, "500-1000"), (1000, np.inf, "> 1000")]


def size_bands(dt, p):
    """Where do declines and lost volume sit by clinician size (baseline claim lines / month) and what does the top 10% catch in each band."""
    y = dt.y.values.astype(int)
    w = lost_volume(dt) * y
    flag = np.zeros(len(y), bool)
    flag[np.argsort(-p, kind="mergesort")[:int(len(y) * K)]] = True
    rows = []
    for lo, hi, lab in BANDS:
        m = (dt.cl_mean_12.values >= lo) & (dt.cl_mean_12.values < hi)
        rows.append({"baseline claim lines / month": lab, "share of rows": m.mean(), "decline events": int(y[m].sum()), "share of all events": y[m].sum() / y.sum(),
                     "share of all lost volume": w[m].sum() / w.sum(), "share of band flagged": flag[m].mean(),
                     "events caught in band": (flag & m & (y == 1)).sum() / max((m & (y == 1)).sum(), 1),
                     "lost volume caught in band": w[flag & m].sum() / max(w[m].sum(), 1e-12)})
    return pd.DataFrame(rows)


def concentration(dt):
    y = dt.y.values.astype(int)
    w = np.sort(lost_volume(dt)[y == 1])[::-1]
    tot = w.sum()
    return {"decline rows": len(w), "total lost volume (claim lines / month summed over decline rows, 5% sample)": float(tot),
            "mean lost volume per decline row": float(w.mean()), "median lost volume per decline row": float(np.median(w)),
            "share of lost volume from the largest 1% of decline rows": float(w[:max(int(len(w) * 0.01), 1)].sum() / tot),
            "share of lost volume from the largest 10% of decline rows": float(w[:max(int(len(w) * 0.10), 1)].sum() / tot)}


def plot_volume(curves, bands, vt, path, main):
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.4))
    col = {main: C["blue"], "size only (baseline claim lines)": C["orange"], "naive rule (-trend_3_12)": C["grey"]}
    for a, j, ttl in ((ax[0], 1, "Share of decline events caught"), (ax[1], 2, "Share of lost claim volume caught")):
        for lab, (g, ce, cw) in curves.items():
            a.plot(g * 100, (ce if j == 1 else cw) * 100, color=col.get(lab, C["aqua"]), label=lab, lw=2)
        a.plot([0, 30], [0, 30], color="#444", ls=":", lw=1, label="random flagging")
        a.axvline(10, color=C["grey"], ls="--", lw=0.8)
        a.set(title=ttl, xlabel="% of test rows flagged (highest scores first)", ylabel="% of " + ("events" if j == 1 else "lost volume"))
    ax[0].legend(fontsize=8)
    x = np.arange(len(bands))
    ax[2].bar(x - 0.2, bands["events caught in band"] * 100, width=0.4, color=C["blue"], label="events caught")
    ax[2].bar(x + 0.2, bands["lost volume caught in band"] * 100, width=0.4, color=C["orange"], label="lost volume caught")
    for i, r in bands.iterrows():
        ax[2].text(i, 1, f"{r['share of all events']:.0%} of events\n{r['share of all lost volume']:.0%} of volume", ha="center", fontsize=7)
    ax[2].set(xticks=x, xticklabels=bands["baseline claim lines / month"], xlabel="clinician size: baseline claim lines per month", ylabel="% caught by the top 10%",
              title=f"{main}: catch rate by clinician size")
    ax[2].legend(fontsize=8)
    fig.text(0.01, -0.03, "Test rows, stored scores. Lost volume of a decline = baseline claim lines per month x (1 - future / baseline), summed over decline rows (a decline appears in several consecutive rows). "
             "Text in the right panel: the share of all events / lost volume that sits in that size band.", fontsize=8, color="#444")
    fig.tight_layout()
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def onset_mask(any_path, dt):
    """True for rows whose previous consecutive eligible origin of the clinician is NOT positive (first origin of a decline), aligned with dt (as in notebook 25)."""
    import duckdb
    prev = duckdb.connect().execute(f"""WITH b AS (SELECT provider_id, month, LAG(month) OVER w AS m_prev, LAG(CAST(y AS INTEGER)) OVER w AS y_prev
                                                   FROM read_parquet('{any_path}') WINDOW w AS (PARTITION BY provider_id ORDER BY month))
                                         SELECT provider_id, month, COALESCE(m_prev IS NOT NULL AND month = CAST(m_prev + INTERVAL 1 MONTH AS DATE) AND y_prev = 1, FALSE) AS prev_pos FROM b""").df()
    prev["month"] = pd.to_datetime(prev.month)
    m = dt[["provider_id", "month"]].merge(prev, on=["provider_id", "month"], how="left").prev_pos.fillna(False).astype(bool).values
    return ~m
