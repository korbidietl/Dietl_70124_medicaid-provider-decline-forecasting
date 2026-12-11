"""Outcome-category decomposition of the stored scores (notebook 36). Nothing is refitted and nothing is excluded.

Alerts of the screening score of the original model (primary 70% definition) by outcome category, on the same prediction dates, the same eligible population
and the same monthly screening budget.

Mutually exclusive outcome categories per origin month t (explicit precedence; recorded Medicaid-paid claim lines of the servicing NPI):
  original conditions = mean claim lines t+1..t+6 <= theta x baseline AND mean t+4..t+6 <= theta x baseline (theta = 1 - drop, baseline = mean t-11..t)
  O0  no qualifying disruption         original conditions not met
  O3  sustained disappearance          original conditions met AND zero recorded claim lines in each of t+4, t+5, t+6   (checked first)
  O1  sustained decline, continued     original conditions met AND recorded claim lines above zero in each of t+4, t+5, t+6
  O2  intermittent activity            original conditions met AND zero in one or two (not all three) of t+4, t+5, t+6
  O1 + O2 + O3 = positives of the original label. Zeros in t+1..t+3 are not used for the categories. Names O1-O3 avoid a clash with the reporting criteria C0-C4 of the suppression audit.

Screening budget: the top 10% of the scores within each origin month are flagged ('monthly budget', the same share every month); the pooled top 10% over all test months is reported as well.
Per category j (and for the original positives O1+O2+O3 together), on the full population:
  prevalence      share of rows in the category
  alert share     share of the alerts (flagged rows) that are in the category = composition of the alerts
  lift@10%        alert share / prevalence = precision in the category / its prevalence
  recall@10%      share of the category's rows that are flagged
  event recall    share of the category's ONSET events flagged; onset = row of the category whose previous consecutive eligible origin is not positive (same definition as the first-origin rows
                  of notebooks 25 / 35); the flag is the flag of that origin row
Uncertainty: clinician-cluster bootstrap (resample clinicians with all their rows), identical resamples for every model; the flags are those of the observed population (the budget is defined on it),
only the clinician weights change.
"""
import time

import duckdb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.paths import INTERIM, PROCESSED
from src.target_eda import C

CATS = {0: "O0 no qualifying disruption", 1: "O1 sustained decline, continued activity", 2: "O2 intermittent activity", 3: "O3 sustained disappearance"}
SHORT = {0: "O0 none", 1: "O1 continued", 2: "O2 intermittent", 3: "O3 disappearance", "any": "O1+O2+O3 (original label)"}
COL = {0: "#bdbdbd", 1: C["blue"], 2: C["yellow"], 3: C["orange"]}
KEYS = (1, 2, 3, "any", 0)
BANDS = ["50-100", "100-500", "500-1000", "> 1000"]


# ---------------------------------------------------------------------------------------------------------------------
# outcome categories at the scale of the large run
# ---------------------------------------------------------------------------------------------------------------------
def _query(sql, register, mem="6GB"):
    last = None
    for threads in (4, 1, 1):                       # DuckDB 2.0 raises intermittent INTERNAL errors on parquet scans: retry with one thread
        con = duckdb.connect()
        try:
            con.execute(f"SET temp_directory='{INTERIM / 'duckdb_tmp'}'")
            con.execute(f"SET memory_limit='{mem}'")
            con.execute(f"SET threads={threads}")
            for k, v in register.items():
                con.register(k, v)
            return con.execute(sql).df()
        except Exception as e:
            last = e
        finally:
            con.close()
    raise last


def outcomes_large(pct, keys, drop=0.7, log=print):
    """Outcome class (0-3) of the given (provider_id, month) rows from the panel and the any-table of the sample (windows over the whole tables, then a join to the keys)."""
    any_p, panel = PROCESSED / f"model_table_any_p{pct}.parquet", PROCESSED / f"panel_p{pct}.parquet"
    k = keys[["provider_id", "month"]].drop_duplicates().copy()
    k["month"] = pd.to_datetime(k.month).astype("datetime64[ns]")
    t0 = time.time()
    a = _query(f"""WITH a AS (SELECT provider_id, month, ratio_fut_base AS f, ratio_end_base AS e, y FROM read_parquet('{any_p}'))
                   SELECT k.provider_id, k.month, a.f, a.e, a.y FROM k JOIN a ON a.provider_id = k.provider_id AND CAST(a.month AS DATE) = CAST(k.month AS DATE)""", {"k": k})
    log(f"any-table rows for the keys: {len(a):,} ({time.time() - t0:.0f}s)")
    t0 = time.time()
    p = _query(f"""WITH p AS (SELECT provider_id, month, LEAD(cl_total, 4) OVER w AS c4, LEAD(cl_total, 5) OVER w AS c5, LEAD(cl_total, 6) OVER w AS c6
                              FROM read_parquet('{panel}') WINDOW w AS (PARTITION BY provider_id ORDER BY month))
                   SELECT k.provider_id, k.month, p.c4, p.c5, p.c6 FROM k JOIN p ON p.provider_id = k.provider_id AND CAST(p.month AS DATE) = CAST(k.month AS DATE)""", {"k": k})
    log(f"panel look-ahead for the keys: {len(p):,} ({time.time() - t0:.0f}s)")
    for d in (a, p):
        d["month"] = pd.to_datetime(d.month).astype("datetime64[ns]")
    o = a.merge(p, on=["provider_id", "month"], how="inner")
    th = 1 - drop                                    # same float expression as notebook 01
    orig = ((o.f <= th) & (o.e <= th)).values
    allpos = ((o.c4 > 0) & (o.c5 > 0) & (o.c6 > 0)).values
    stop = ((o.c4 == 0) & (o.c5 == 0) & (o.c6 == 0)).values
    o["cls"] = np.where(~orig, 0, np.where(stop, 3, np.where(allpos, 1, 2))).astype(np.int8)
    log(f"check: recomputed original label equals the stored y in {(orig == (o.y.values == 1)).mean():.6f} of the rows")
    return o[["provider_id", "month", "cls", "y"]]


# ---------------------------------------------------------------------------------------------------------------------
# flags and per-clinician sums
# ---------------------------------------------------------------------------------------------------------------------
def monthly_flags(month, score, k=0.10, seed=0):
    """top k share of the scores within each origin month (random tie-break, fixed seed)."""
    score = np.asarray(score, dtype=float)
    u = np.random.default_rng(seed).random(len(score))
    order = np.lexsort((u, -score))
    m = np.asarray(month)
    pos = pd.Series(m[order]).groupby(m[order]).cumcount().values
    rank = np.empty(len(score), dtype=np.int64)
    rank[order] = pos
    n_month = pd.Series(m).map(pd.Series(m).value_counts()).values
    return rank < np.floor(k * n_month).astype(np.int64)


def pooled_flags(score, k=0.10, seed=0):
    score = np.asarray(score, dtype=float)
    u = np.random.default_rng(seed).random(len(score))
    order = np.lexsort((u, -score))
    f = np.zeros(len(score), dtype=bool)
    f[order[: int(len(score) * k)]] = True
    return f


class Pop:
    """One evaluation population: clinician codes and bootstrap resamples (the same for every model and every table)."""

    def __init__(self, provider_id, month, n_boot=200, seed=42):
        self.codes, uniq = pd.factorize(provider_id)
        self.n_clin = len(uniq)
        self.month = np.asarray(month)
        rng = np.random.default_rng(seed)
        self.counts = np.vstack([np.bincount(rng.integers(0, self.n_clin, self.n_clin), minlength=self.n_clin) for _ in range(n_boot)]).astype(np.float32)
        self._flags = {}

    def flags(self, name, score, budget, k=0.10):
        key = (name, budget, k)
        if key not in self._flags:
            self._flags[key] = monthly_flags(self.month, score, k) if budget == "monthly" else pooled_flags(score, k)
        return self._flags[key]


def _sums(pop, cls, flag, onset, mask=None):
    w = np.ones(len(cls)) if mask is None else np.asarray(mask, dtype=float)
    cols = [w, w * flag]
    for j in range(4):
        r = (cls == j) * w
        cols += [r, r * flag, r * onset, r * onset * flag]
    return np.column_stack([np.bincount(pop.codes, weights=c, minlength=pop.n_clin) for c in cols])


def _metrics(X):
    """X: (samples, 18) totals -> {key: {metric: array}}"""
    N, F = X[:, 0], X[:, 1]
    out = {}
    with np.errstate(divide="ignore", invalid="ignore"):
        for key in KEYS:
            if key == "any":
                R, Fj, O, OF = (sum(X[:, 2 + 4 * j + i] for j in (1, 2, 3)) for i in range(4))
            else:
                b = 2 + 4 * key
                R, Fj, O, OF = X[:, b], X[:, b + 1], X[:, b + 2], X[:, b + 3]
            prev, share = R / N, Fj / F
            out[key] = {"rows": R, "prevalence": prev, "alerts": Fj, "alert share": share, "lift@10%": share / prev, "recall@10%": Fj / R, "onset events": O, "event recall": OF / O}
    return out


def decompose(pop, model, score, cls, prev_pos, budget="monthly", mask=None, k=0.10, label=None):
    """Table of the categories for one model: point estimate and 95% clinician-cluster bootstrap interval of every metric."""
    flag = pop.flags(label or model, score, budget, k)
    onset = (np.asarray(cls) > 0) & ~np.asarray(prev_pos, dtype=bool)
    S = _sums(pop, np.asarray(cls), flag, onset, mask)
    point = _metrics(S.sum(axis=0, keepdims=True))
    draws = _metrics(pop.counts @ S)
    rows = []
    for key in KEYS:
        r = {"model": model, "budget": f"{budget} top {k:.0%}", "category": SHORT[key]}
        for met in ("rows", "prevalence", "alerts", "alert share", "lift@10%", "recall@10%", "onset events", "event recall"):
            r[met] = float(point[key][met][0])
            if met in ("alert share", "lift@10%", "recall@10%", "event recall"):
                r[met + " lo"], r[met + " hi"] = (float(x) for x in np.nanpercentile(draws[key][met], [2.5, 97.5]))
        rows.append(r)
    return pd.DataFrame(rows)


def capture_curves(pop, model, score, cls, ks=(0.01, 0.02, 0.05, 0.10, 0.20, 0.30), budget="monthly"):
    rows = []
    for k in ks:
        flag = pop.flags(f"{model}|curve", score, budget, k)
        cls = np.asarray(cls)
        for key in (1, 2, 3):
            m = cls == key
            rows.append({"model": model, "budget share": k, "category": SHORT[key], "recall": float(flag[m].mean()), "lift": float(flag[m].mean() / k)})
        m = cls > 0
        rows.append({"model": model, "budget share": k, "category": SHORT["any"], "recall": float(flag[m].mean()), "lift": float(flag[m].mean() / k)})
    return pd.DataFrame(rows)


def size_band(cl_mean_12):
    return pd.cut(np.asarray(cl_mean_12, dtype=float), [50, 100, 500, 1000, np.inf], labels=BANDS, right=False).astype(str)


# ---------------------------------------------------------------------------------------------------------------------
# figures
# ---------------------------------------------------------------------------------------------------------------------
def _pal(n):
    return ["#8c8c8c", C["orange"], C["yellow"], C["blue"], "#1f9e75", "#7e57c2"][:n]


def plot_lift_recall(tabs, models_by_scale, path, budget="monthly top 10%"):
    """tabs: {scale: table}; two rows (lift@10%, event recall) x scales."""
    scales = list(tabs)
    fig, ax = plt.subplots(2, len(scales), figsize=(6.6 * len(scales), 7.4), squeeze=False)
    cats = [SHORT[k] for k in (1, 2, 3, "any")]
    for j, sc in enumerate(scales):
        t = tabs[sc]
        t = t[t.budget == budget]
        ms = models_by_scale[sc]
        for i, (met, ttl) in enumerate((("lift@10%", "lift@10% by outcome category (category = positive, all other rows negative)"), ("event recall", "onset-event recall by outcome category"))):
            a = ax[i, j]
            for q, m in enumerate(ms):
                d = t[t.model == m].set_index("category").reindex(cats)
                x = np.arange(len(cats)) + (q - (len(ms) - 1) / 2) * 0.14
                a.errorbar(x, d[met], yerr=[(d[met] - d[met + " lo"]).clip(lower=0), (d[met + " hi"] - d[met]).clip(lower=0)], fmt="o", ms=4, capsize=2, color=_pal(len(ms))[q], label=m)
            a.set_xticks(np.arange(len(cats)))
            a.set_xticklabels([c.replace(" (original label)", "\n(original label)") for c in cats], fontsize=8)
            a.set(title=f"{sc}: {ttl}" if i == 0 else f"{sc}: {ttl}", ylabel=met)
            a.title.set_fontsize(9)
            if met == "lift@10%":
                a.axhline(1, color="#444", ls=":", lw=0.8)
            if i == 0 and j == 0:
                a.legend(fontsize=7)
    fig.text(0.01, -0.01, "Full eligible population (healthy-at-t model table), test origins 2023-07..2024-04, top 10% of the scores within each origin month, clinician-cluster bootstrap 95% intervals.", fontsize=7.5, color="#444")
    fig.tight_layout()
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def plot_composition(tabs, models_by_scale, path, budget="monthly top 10%"):
    scales = list(tabs)
    fig, ax = plt.subplots(1, len(scales), figsize=(7.2 * len(scales), 4.4), squeeze=False)
    for j, sc in enumerate(scales):
        t = tabs[sc]
        t = t[t.budget == budget]
        ms = models_by_scale[sc]
        first = t[t.model == ms[0]].set_index("category")
        bars = [("population (all rows)", [first.loc[SHORT[k], "prevalence"] if k else 1 - first.loc[SHORT["any"], "prevalence"] for k in (0, 1, 2, 3)])]
        for m in ms:
            d = t[t.model == m].set_index("category")
            bars.append((m, [d.loc[SHORT[k], "alert share"] for k in (0, 1, 2, 3)]))
        a = ax[0, j]
        for i, (name, v) in enumerate(bars[::-1]):
            left = 0
            for k, val in zip((0, 1, 2, 3), v):
                a.barh(i, val * 100, left=left, color=COL[k], label=CATS[k] if i == 0 else None)
                if val > 0.03:
                    a.text(left + val * 50, i, f"{val * 100:.0f}%", ha="center", va="center", fontsize=7)
                left += val * 100
        a.set_yticks(range(len(bars)))
        a.set_yticklabels([b[0] for b in bars[::-1]], fontsize=8)
        a.set(xlabel="% of rows / of the alerts", title=f"{sc}: composition of the alerts by outcome category", xlim=(0, 100))
        a.title.set_fontsize(9)
        if j == 0:
            a.legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def plot_cross(tab, path, budget="monthly top 10%"):
    drops = sorted(tab["drop"].unique())
    fig, ax = plt.subplots(1, len(drops), figsize=(6.4 * len(drops), 4.4), squeeze=False)
    cats = [SHORT[k] for k in (1, 2, 3, "any")]
    for j, d in enumerate(drops):
        t = tab[(tab["drop"] == d) & (tab.budget == budget)]
        ms = list(t.model.unique())
        a = ax[0, j]
        for q, m in enumerate(ms):
            dd = t[t.model == m].set_index("category").reindex(cats)
            x = np.arange(len(cats)) + (q - (len(ms) - 1) / 2) * 0.2
            a.errorbar(x, dd["lift@10%"], yerr=[(dd["lift@10%"] - dd["lift@10% lo"]).clip(lower=0), (dd["lift@10% hi"] - dd["lift@10%"]).clip(lower=0)], fmt="o", ms=4, capsize=2,
                       color=_pal(len(ms))[q], label=m)
        a.axhline(1, color="#444", ls=":", lw=0.8)
        a.set_xticks(np.arange(len(cats)))
        a.set_xticklabels([c.replace(" (original label)", "\n(original label)") for c in cats], fontsize=8)
        a.set(title=f"categories defined at a {d:.0%} drop: lift@10% of each model", ylabel="lift@10%")
        a.title.set_fontsize(9)
        if j == 0:
            a.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def plot_capture(curves, path):
    scales = list(curves)
    fig, ax = plt.subplots(1, len(scales), figsize=(6.2 * len(scales), 4.2), squeeze=False)
    colk = {SHORT[1]: C["blue"], SHORT[2]: C["yellow"], SHORT[3]: C["orange"], SHORT["any"]: "#444444"}
    for j, sc in enumerate(scales):
        t = curves[sc]
        a = ax[0, j]
        for cat, c in colk.items():
            d = t[t.category == cat]
            a.plot(d["budget share"] * 100, d["recall"] * 100, marker="o", ms=3, color=c, label=cat)
        a.plot([0, 30], [0, 30], color="#999", ls=":", lw=0.8, label="random")
        a.set(xlabel="monthly screening budget, % of the population flagged", ylabel="% of the category's rows flagged", title=f"{sc}: capture by outcome category")
        a.title.set_fontsize(9)
        if j == 0:
            a.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
