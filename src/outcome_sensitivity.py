"""Evaluation of the stored scores under the outcome scenarios of notebook 27 (notebook 28).

Stored scores of notebook 11 (naive rule, logistic regression, original XGBoost, tuned XGBoost; no refit), test rows, evaluated under the outcome scenarios of notebook 27
(categories (a) observed, (b) potentially reporting-affected, (c) unresolved; criteria C0-C4):
  S0 original label | S1 robust-baseline rows only (no C1, no C0) | S2b declines (b) removed | S2 declines (b, c) removed (observed declines only) |
  S3b (b) relabelled as non-declines | S3 (b, c) relabelled as non-declines (worst case) | S4 = S1 and S2
PR-AUC is also reported relative to the prevalence of the scenario (PR-AUC / prevalence; 1 = random) next to lift@10%. All intervals: clinician-cluster bootstrap (whole clinicians redrawn; same resamples for all models within a scenario).
Parts: (1) scenarios x models, all rows and first-origin rows only; (2) recall of the global top 10% by category and by the state of the clinician at the origin (declines before
activity has visibly fallen); (3) ranking quality by clinician size; (4) share of events and of lost claim volume captured by a fixed budget (top 10%) when only some declines count.
"""
import duckdb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from src.eval_report import Boot, volume_table
from src.paths import tuned_model
from src.target_eda import C

MODELS = {"naive rule": "B0 naive rule (-trend_3_12)", "logistic regression": "REF logistic L2 (notebook 02)", "original XGBoost": "S2 xgboost A", "tuned XGBoost": None}   # None = tuned model of the run (src/paths.py: tuned_model)
LABELS = ["50-100", "100-500", "500-1000", "> 1000"]
S_ALL = ["S0 original label", "S1 robust-baseline rows only", "S2b declines (b) removed", "S2 declines (b, c) removed", "S3b (b) relabelled as non-declines",
         "S3 (b, c) relabelled as non-declines", "S4 robust rows and declines (b, c) removed"]
S_FIRST = ["S0 original label", "S2b declines (b) removed", "S2 declines (b, c) removed", "S3 (b, c) relabelled as non-declines"]


def load(cat_path, scores_dir, panel_path, split="test"):
    d = pd.read_parquet(cat_path)
    d["month"] = pd.to_datetime(d.month)
    d = d[d.split == split].reset_index(drop=True)
    r = duckdb.connect().execute(f"SELECT provider_id, month, cl_total / NULLIF(cl_mean_12, 0) AS r_t FROM read_parquet('{panel_path}')").df()
    r["month"] = pd.to_datetime(r.month)
    d = d.merge(r, on=["provider_id", "month"], how="left")
    for lab, stem in MODELS.items():
        stem = stem or tuned_model(scores_dir.name)
        sc = pd.read_parquet(scores_dir / f"{stem}.parquet", columns=["provider_id", "month", "score"])
        sc["month"] = pd.to_datetime(sc.month)
        d = d.merge(sc.rename(columns={"score": f"s_{lab}"}), on=["provider_id", "month"], how="left")
        assert d[f"s_{lab}"].notna().all(), f"unscored rows for {lab}"
    d["y"] = d.y.astype(int)
    return d


def scenario_sets(d):
    y = d.y.values
    cat = d.cat.values
    amb = (y == 1) & np.isin(cat, ["b", "c"])
    affb = (y == 1) & (cat == "b")
    robust = (~d.c1_exposure.values) & (~d.c0_no_cells.values)
    ones = np.ones(len(d), bool)
    return {S_ALL[0]: (ones, y), S_ALL[1]: (robust, y), S_ALL[2]: (~affb, y), S_ALL[3]: (~amb, y), S_ALL[4]: (ones, np.where(affb, 0, y)),
            S_ALL[5]: (ones, np.where(amb, 0, y)), S_ALL[6]: (robust & ~amb, y)}


def _stats(y, p):
    if y.sum() == 0 or y.sum() == len(y):
        return np.nan, np.nan
    m = max(int(len(y) * 0.10), 1)
    return average_precision_score(y, p), y[np.argsort(-p, kind="mergesort")[:m]].mean() / y.mean()


def _row(extra, y, p, boot):
    ap, lift = _stats(y, p)
    bs = np.array([_stats(y[i], p[i]) for i in boot.idx])
    (alo, llo), (ahi, lhi) = np.nanpercentile(bs, 2.5, axis=0), np.nanpercentile(bs, 97.5, axis=0)
    prev = y.mean()
    return {**extra, "rows": len(y), "positives": int(y.sum()), "prevalence": prev, "PR-AUC": ap, "PR-AUC lo": alo, "PR-AUC hi": ahi, "PR-AUC / prevalence": ap / prev,
            "rel lo": alo / prev, "rel hi": ahi / prev, "lift@10%": lift, "lift lo": llo, "lift hi": lhi}


def evaluate(d, n_boot=100, seed=42):
    sets = scenario_sets(d)
    rows = []
    for scope, smask, names in (("all rows", np.ones(len(d), bool), S_ALL), ("first-origin rows", d.onset.values, S_FIRST)):
        for sname in names:
            m, yy = sets[sname]
            mm = m & smask
            sub = d[mm]
            y = yy[mm]
            boot = Boot(sub.provider_id.values, n_boot, seed)
            for lab in MODELS:
                rows.append(_row({"scope": scope, "scenario": sname, "model": lab}, y, sub[f"s_{lab}"].values.astype(float), boot))
    return pd.DataFrame(rows)


def recall_tables(d):
    pos = d.y.values == 1
    cat = d.cat.values
    first = d.onset.values
    r = d.r_t.values
    bucket = np.select([r < 0.5, r < 0.8], ["month t below 50% of baseline", "month t 50-80%"], default="month t at or above 80%")
    rows = []
    for lab in MODELS:
        p = d[f"s_{lab}"].values.astype(float)
        flag = np.zeros(len(d), bool)
        flag[np.argsort(-p, kind="mergesort")[:int(len(d) * 0.10)]] = True
        for scope, base in (("all decline rows", pos), ("first-origin decline rows", pos & first)):
            rows.append({"model": lab, "declines": scope, "subset": "all categories", "n": int(base.sum()), "recall@top10%": flag[base].mean()})
            for c, name in (("a", "(a) observed"), ("b", "(b) potentially reporting-affected"), ("c", "(c) unresolved")):
                m = base & (cat == c)
                rows.append({"model": lab, "declines": scope, "subset": name, "n": int(m.sum()), "recall@top10%": flag[m].mean() if m.any() else np.nan})
        for b in ("month t at or above 80%", "month t 50-80%", "month t below 50% of baseline"):
            for cname, cm in (("all categories", np.ones(len(d), bool)), ("(a) observed only", cat == "a")):
                m = pos & first & (bucket == b) & cm
                rows.append({"model": lab, "declines": "first-origin decline rows", "subset": f"{b}; {cname}", "n": int(m.sum()), "recall@top10%": flag[m].mean() if m.any() else np.nan})
    return pd.DataFrame(rows)


def by_size(d, n_boot=100, seed=42):
    sets = scenario_sets(d)
    rows = []
    for sname in (S_ALL[0], S_ALL[3], S_ALL[5]):
        m, yy = sets[sname]
        for b in LABELS:
            mm = m & (d.band.astype(str).values == b)
            sub = d[mm]
            y = yy[mm]
            boot = Boot(sub.provider_id.values, n_boot, seed)
            for lab in MODELS:
                rows.append(_row({"scenario": sname, "baseline size": b, "model": lab}, y, sub[f"s_{lab}"].values.astype(float), boot))
    return pd.DataFrame(rows)


def volume_budget(d, boot, split_label="test"):
    scores = {lab: d[f"s_{lab}"].values.astype(float) for lab in MODELS}
    scores["size only (baseline claim lines)"] = d.cl_mean_12.values.astype(float)
    y, cat = d.y.values, d.cat.values
    sets = {"all declines (S0)": np.ones(len(d), bool), "declines (b) removed": ~((y == 1) & (cat == "b")), "observed declines only (a)": ~((y == 1) & np.isin(cat, ["b", "c"]))}
    out = []
    for name, mask in sets.items():
        t = volume_table(d, scores, boot, mask=mask)
        t.insert(0, "declines counted", name)
        out.append(t)
    return pd.concat(out, ignore_index=True)


def plot_sensitivity(ev, rc, sz, path):
    fig, ax = plt.subplots(2, 2, figsize=(14, 8.4))
    cols = {"naive rule": C["grey"], "logistic regression": C["blue"], "original XGBoost": C["orange"], "tuned XGBoost": C["aqua"]}
    e = ev[ev.scope == "all rows"]
    for a, (m_, lo, hi, ttl) in zip(ax[0], (("lift@10%", "lift lo", "lift hi", "lift@10% by outcome scenario"), ("PR-AUC / prevalence", "rel lo", "rel hi", "PR-AUC relative to prevalence (1 = random)"))):
        for j, lab in enumerate(MODELS):
            x = e[e.model == lab].set_index("scenario").reindex(S_ALL)
            yy = np.arange(len(S_ALL))[::-1] + (j - 1.5) * 0.17
            err = np.vstack([(x[m_] - x[lo]).clip(lower=0), (x[hi] - x[m_]).clip(lower=0)])
            a.errorbar(x[m_], yy, xerr=err, fmt="o", ms=4, color=cols[lab], capsize=2, lw=1, label=lab)
        a.set(yticks=np.arange(len(S_ALL))[::-1], yticklabels=[s.replace(" (", chr(10) + "(") for s in S_ALL], title=ttl, xlabel=m_)
        a.tick_params(axis="y", labelsize=7)
    ax[0, 0].legend(fontsize=7, loc="lower right")
    a = ax[1, 0]
    r = rc[(rc.model == "tuned XGBoost") & (rc.subset.isin(["all categories", "(a) observed", "(b) potentially reporting-affected", "(c) unresolved"]))]
    subs = ["all categories", "(a) observed", "(b) potentially reporting-affected", "(c) unresolved"]
    w = 0.38
    for k, (scope, col) in enumerate((("all decline rows", C["blue"]), ("first-origin decline rows", C["orange"]))):
        x = r[r.declines == scope].set_index("subset").reindex(subs)
        a.bar(np.arange(4) + (k - 0.5) * w, x["recall@top10%"] * 100, width=w, color=col, label=scope)
    a.axhline(10, color="#444", ls=":", lw=1)
    a.set(xticks=range(4), xticklabels=["all", "(a) observed", "(b) reporting-\naffected", "(c) unresolved"], ylabel="% of declines in the top 10% of scores", title="tuned XGBoost: recall of the top 10% by outcome category")
    a.legend(fontsize=8)
    a = ax[1, 1]
    for k, (sname, ls) in enumerate(((S_ALL[0], "-"), (S_ALL[3], "--"), (S_ALL[5], ":"))):
        x = sz[(sz.model == "tuned XGBoost") & (sz.scenario == sname)].set_index("baseline size").reindex(LABELS)
        a.errorbar(np.arange(4) + (k - 1) * 0.08, x["lift@10%"], yerr=np.vstack([(x["lift@10%"] - x["lift lo"]).clip(lower=0), (x["lift hi"] - x["lift@10%"]).clip(lower=0)]),
                   fmt="o", ls=ls, color=C["aqua"], capsize=2, label=sname)
    a.set(xticks=range(4), xticklabels=LABELS, xlabel="baseline claim lines per month", ylabel="lift@10% within the size group", title="tuned XGBoost: ranking quality by clinician size")
    a.legend(fontsize=7)
    fig.text(0.01, -0.01, "Test rows, stored scores, 5% sample; clinician-cluster bootstrap intervals. Scenarios: see notebook 27 (b = potentially reporting-affected, c = unresolved).", fontsize=8, color="#444")
    fig.tight_layout()
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
