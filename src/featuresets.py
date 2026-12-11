"""Feature-set screening functions (also used by notebooks 22 and 48).

Runs:
  - forward:      best set (B + hist + group + code) + one family
  - leave-one-out: full set minus one family (detects families that only matter in combination)
  - combinations:  best set + all 5 external families (nppes, peer, context, county, ctx); best set + 3 extra own-history families (comp, price, sprice); full set
  - synergy:       joint gain minus the sum of the single gains (paired bootstrap CI)
  - seed noise:    the reference refitted with other seeds
All runs: the same rows (nppes_ok and county_ok, as notebook 17), XGBoost with the default hyperparameters; key runs also with the tuned
parameters of notebook 18 (no new search). Family dac is not included.
Uses src/feature_map.py (loading, design matrix) and src/imbalance.py (metrics, XGBoost, bootstrap) without changing them.
"""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from src import feature_map as fmap
from src import imbalance as imb

FAMS_ALL = ["nppes", "peer", "context", "comp", "hist", "group", "code", "county", "ctx", "price", "sprice"]
REF = ["hist", "group", "code"]
EXT5 = ["nppes", "peer", "context", "county", "ctx"]
OWN3 = ["comp", "price", "sprice"]
TUNED_KEYS = ("learning_rate", "subsample", "colsample_bytree", "reg_lambda", "max_depth", "min_child_weight", "n_estimators")


def build_runs(present):
    """name -> families beyond A and B."""
    P = lambda f: [x for x in f if x in present]
    ref, full = P(REF), P(FAMS_ALL)
    runs = {"B": [], "ref": ref}
    for f in P(EXT5 + OWN3):
        runs[f"ref+{f}"] = ref + [f]
    runs["ref+ext5"] = ref + P(EXT5)
    runs["ref+own3"] = ref + P(OWN3)
    runs["full"] = full
    for f in full:
        runs[f"full-{f}"] = [x for x in full if x != f]
    return runs


def key(name, config="default", seed=None):
    return f"{name} | {config}" + (f" | seed {seed}" if seed else "")


def _arrays(boot, y, p):
    ap = np.array([average_precision_score(y[i], p[i]) for i in boot.idx])
    lift = np.array([imb._top(y[i], p[i], 0.10)[2] for i in boot.idx])
    return ap, lift


def _ci(v):
    lo, hi = np.percentile(v, [2.5, 97.5])
    return float(lo), float(hi)


def _verdict(lo, hi):
    return "gain beyond CI" if lo > 0 else ("loss beyond CI" if hi < 0 else "within noise")


def run_seed_check(model_path, suffix, params_path, out_dir, seeds, n_boot, boot_seed, log=print):
    """Is the gain of the five external families (nppes, peer, context, county, ctx) over the best set (B + hist + group + code) robust against fit noise?
    Both sets refitted with every seed, tuned parameters and default parameters. Reported: per-seed test / validation PR-AUC and the paired difference per seed
    (mean, sd, t-interval over seeds); and the seed-averaged scores of each set compared by paired clinician bootstrap (averaging removes most fit noise)."""
    from scipy import stats
    out_dir.mkdir(parents=True, exist_ok=True)
    df, missing = fmap.load_table(model_path, suffix, log=log)
    present = [f for f in FAMS_ALL if f not in missing]
    ana = df[df.analysis].reset_index(drop=True)
    tr, va, te = fmap.splits(fmap.tree_frame(ana))
    ref = [f for f in REF if f in present]
    sets = {"ref": ref, "ref+ext5": ref + [f for f in EXT5 if f in present]}
    D = fmap.Design(tr, *fmap.tree_lists(*fmap.run_features(["A", "B"] + sets["ref+ext5"])))
    Xtr, Xva, Xte = (D.transform(d) for d in (tr, va, te))
    ytr, yva, yte = tr["y"].values, va["y"].values, te["y"].values
    pj = json.loads(Path(params_path).read_text())
    tp, ratio = {k: pj[k] for k in TUNED_KEYS}, int(pj["tuning_ratio"])
    boot = imb.Bootstrap(te, n_boot, boot_seed)
    log(f"analysis rows {len(ana):,}; sets {sets}; seeds {seeds}; matrices {D.width} columns")
    S, rows = {}, []
    for config in ("tuned", "default"):
        for name, fams in sets.items():
            n, c = fmap.tree_lists(*fmap.run_features(["A", "B"] + fams))
            J = D.cols(n + c)
            for sd in seeds:
                t0 = time.time()
                if config == "default":
                    m = imb.fit_tree("xgboost", {}, Xtr[:, J], ytr, Xva[:, J], yva, 1.0, sd)
                else:
                    idx = imb.undersample(ytr, ratio, sd)
                    m = imb.fit_tree("xgboost", tp, Xtr[np.ix_(idx, J)], ytr[idx], Xva[:, J], yva, 1.0, sd)
                pv, pt = imb.predict(m, Xva[:, J]), imb.predict(m, Xte[:, J])
                S[(config, name, sd)] = (pv, pt)
                met = imb.metrics(te, pt)
                rows.append({"config": config, "set": name, "seed": sd, "n_features": len(n) + len(c), "trees": int(m.n_used_),
                             "val_PR_AUC": average_precision_score(yva, pv), "test_PR_AUC": met["PR_AUC"], "lift@10%": met["lift@10%"]})
                log(f"{config} {name} seed {sd}: val {rows[-1]['val_PR_AUC']:.4f} test {met['PR_AUC']:.4f} lift {met['lift@10%']:.2f}, {int(m.n_used_)} trees, {time.time() - t0:.0f}s")
    res = pd.DataFrame(rows)
    d_rows, a_rows = [], []
    for config in ("tuned", "default"):
        r0, r1 = (res[(res.config == config) & (res.set == s)].set_index("seed") for s in ("ref", "ref+ext5"))
        for split, col in (("test", "test_PR_AUC"), ("val", "val_PR_AUC")):
            d = (r1[col] - r0[col]).values
            tc = stats.t.ppf(0.975, len(d) - 1)
            half = tc * d.std(ddof=1) / np.sqrt(len(d))
            d_rows.append({"config": config, "split": split, "mean diff (ref+ext5 - ref)": d.mean(), "sd over seeds": d.std(ddof=1),
                           "seeds with positive diff": f"{int((d > 0).sum())} of {len(d)}", "95% t-interval of the mean": f"[{d.mean() - half:.4f}, {d.mean() + half:.4f}]",
                           "reading": "robust gain" if d.mean() - half > 0 else ("robust loss" if d.mean() + half < 0 else "not distinguishable from zero")})
        avg = {s: tuple(np.mean([S[(config, s, sd)][i] for sd in seeds], axis=0) for i in (0, 1)) for s in sets}
        ap, lift, pr = {}, {}, {}
        for s in sets:
            ap[s], lift[s] = _arrays(boot, yte, avg[s][1])
            pr[s] = average_precision_score(yte, avg[s][1])
        da, dl = ap["ref+ext5"] - ap["ref"], lift["ref+ext5"] - lift["ref"]
        lo, hi = _ci(da)
        llo, lhi = _ci(dl)
        a_rows.append({"config": config, "test PR-AUC ref (seed-averaged)": pr["ref"], "test PR-AUC ref+ext5 (seed-averaged)": pr["ref+ext5"],
                       "d_test_PR_AUC": pr["ref+ext5"] - pr["ref"], "d_test_ci": f"[{lo:.4f}, {hi:.4f}]", "d_lift@10%_ci": f"[{llo:.2f}, {lhi:.2f}]",
                       "d_val_PR_AUC": average_precision_score(yva, avg["ref+ext5"][0]) - average_precision_score(yva, avg["ref"][0]), "verdict (test)": _verdict(lo, hi)})
    diffs, avgs = pd.DataFrame(d_rows), pd.DataFrame(a_rows)
    noise = res.groupby(["config", "set"]).agg(mean_test_PR_AUC=("test_PR_AUC", "mean"), sd_test_PR_AUC=("test_PR_AUC", "std"),
                                               min_test=("test_PR_AUC", "min"), max_test=("test_PR_AUC", "max"), mean_val_PR_AUC=("val_PR_AUC", "mean"))
    res.to_csv(out_dir / "seedcheck_runs.csv", index=False)
    diffs.to_csv(out_dir / "seedcheck_diffs.csv", index=False)
    avgs.to_csv(out_dir / "seedcheck_seed_averaged.csv", index=False)
    return res, diffs, avgs, noise


def run_screening(model_path, suffix, params_path, out_dir, seed, n_boot, seed_repeats, tuned_runs, log=print):
    out_dir.mkdir(parents=True, exist_ok=True)
    df, missing = fmap.load_table(model_path, suffix, log=log)
    present = [f for f in FAMS_ALL if f not in missing]
    ana = df[df.analysis].reset_index(drop=True)
    info = ana.groupby("split").agg(rows=("y", "size"), positives=("y", "sum"), prevalence=("y", "mean"), clinicians=("provider_id", "nunique"))
    log(f"analysis rows {len(ana):,} of {len(df):,}; families present: {present}; missing: {missing}")
    tr, va, te = fmap.splits(fmap.tree_frame(ana))
    runs = build_runs(present)
    D = fmap.Design(tr, *fmap.tree_lists(*fmap.run_features(["A", "B"] + present)))
    Xtr, Xva, Xte = (D.transform(d) for d in (tr, va, te))
    ytr, yva, yte = tr["y"].values, va["y"].values, te["y"].values
    pj = json.loads(Path(params_path).read_text())
    tp, ratio = {k: pj[k] for k in TUNED_KEYS}, int(pj["tuning_ratio"])
    boot = imb.Bootstrap(te, n_boot, seed)
    log(f"matrices: {D.width} columns; tuned parameters {tp}, undersampling 1:{ratio}")

    rows, AP, LIFT, PR = [], {}, {}, {}

    def one(name, fams, config, sd):
        n, c = fmap.tree_lists(*fmap.run_features(["A", "B"] + fams))
        J = D.cols(n + c)
        t0 = time.time()
        if config == "default":
            m = imb.fit_tree("xgboost", {}, Xtr[:, J], ytr, Xva[:, J], yva, 1.0, sd)
        else:
            idx = imb.undersample(ytr, ratio, sd)
            m = imb.fit_tree("xgboost", tp, Xtr[np.ix_(idx, J)], ytr[idx], Xva[:, J], yva, 1.0, sd)
        pv, pt = imb.predict(m, Xva[:, J]), imb.predict(m, Xte[:, J])
        k = key(name, config, sd if sd != seed else None)
        ap, lift = _arrays(boot, yte, pt)
        met = imb.metrics(te, pt)
        AP[k], LIFT[k], PR[k] = ap, lift, met["PR_AUC"]
        rows.append({"run": k, "families beyond B": "+".join(fams) or "-", "config": config, "seed": sd, "n_features": len(n) + len(c), "trees": int(m.n_used_),
                     "val_PR_AUC": average_precision_score(yva, pv), "test_PR_AUC": met["PR_AUC"], "PR_AUC_ci": "[{:.4f}, {:.4f}]".format(*_ci(ap)),
                     "lift@10%": met["lift@10%"], "lift_ci": "[{:.2f}, {:.2f}]".format(*_ci(lift)), "ROC_AUC": met["ROC_AUC"], "fit_s": time.time() - t0})
        log(f"{k}: val {rows[-1]['val_PR_AUC']:.4f} test {met['PR_AUC']:.4f} lift {met['lift@10%']:.2f}, {int(m.n_used_)} trees, {rows[-1]['fit_s']:.0f}s")

    for name, fams in runs.items():
        one(name, fams, "default", seed)
        if name in tuned_runs:
            one(name, fams, "tuned", seed)
    for sd in seed_repeats:
        one("ref", runs["ref"], "default", sd)
    res = pd.DataFrame(rows)

    # paired gains
    pairs = []
    for name in runs:
        if name == "ref":
            continue
        pairs.append((key(name), key("full") if name.startswith("full-") else key("ref")))
    pairs += [(key("ref", "default", s), key("ref")) for s in seed_repeats]
    pairs += [(key(n, "tuned"), key("ref", "tuned")) for n in tuned_runs if n != "ref"]
    g = []
    for a, b in pairs:
        da, dl = AP[a] - AP[b], LIFT[a] - LIFT[b]
        lo, hi = _ci(da)
        llo, lhi = _ci(dl)
        g.append({"run": a, "vs": b, "d_PR_AUC": PR[a] - PR[b], "d_PR_AUC_ci": f"[{lo:.4f}, {hi:.4f}]", "d_lift@10%_ci": f"[{llo:.2f}, {lhi:.2f}]", "verdict": _verdict(lo, hi)})
    gains = pd.DataFrame(g)

    # synergy: joint gain minus the sum of the single gains
    syn = []

    def inter(label, joint, singles, base, config="default"):
        kj, kb = key(joint, config), key(base, config)
        ks = [key(s, config) for s in singles]
        d = (AP[kj] - AP[kb]) - sum(AP[k] - AP[kb] for k in ks)
        pt = (PR[kj] - PR[kb]) - sum(PR[k] - PR[kb] for k in ks)
        lo, hi = _ci(d)
        syn.append({"group": label, "config": config, "joint gain": PR[kj] - PR[kb], "sum of single gains": sum(PR[k] - PR[kb] for k in ks),
                    "interaction (joint - sum)": pt, "interaction_ci": f"[{lo:.4f}, {hi:.4f}]",
                    "reading": "complementary (super-additive)" if lo > 0 else ("redundant (sub-additive)" if hi < 0 else "additive within noise")})

    e5, o3 = [f for f in EXT5 if f in present], [f for f in OWN3 if f in present]
    if e5:
        inter("external families (" + ", ".join(e5) + ")", "ref+ext5", [f"ref+{f}" for f in e5], "ref")
    if o3:
        inter("extra own-history families (" + ", ".join(o3) + ")", "ref+own3", [f"ref+{f}" for f in o3], "ref")
    if e5 and o3:                                         # full - ref = (ext5 - ref) + (own3 - ref) + interaction between the two blocks
        for cfg in ("default", "tuned"):
            if key("full", cfg) in AP and key("ref+ext5", cfg) in AP and key("ref+own3", cfg) in AP:
                kf, k5, k3, kr = (key(n, cfg) for n in ("full", "ref+ext5", "ref+own3", "ref"))
                d = AP[kf] - AP[k5] - AP[k3] + AP[kr]
                lo, hi = _ci(d)
                syn.append({"group": "external block x own-history block", "config": cfg, "joint gain": PR[kf] - PR[kr],
                            "sum of single gains": (PR[k5] - PR[kr]) + (PR[k3] - PR[kr]), "interaction (joint - sum)": PR[kf] - PR[k5] - PR[k3] + PR[kr],
                            "interaction_ci": f"[{lo:.4f}, {hi:.4f}]",
                            "reading": "complementary (super-additive)" if lo > 0 else ("redundant (sub-additive)" if hi < 0 else "additive within noise")})
    syn = pd.DataFrame(syn)
    seeds = [PR[key("ref")]] + [PR[key("ref", "default", s)] for s in seed_repeats]
    noise = f"seed noise of the reference (test PR-AUC over seeds {[seed] + list(seed_repeats)}): min {min(seeds):.4f}, max {max(seeds):.4f}, range {max(seeds) - min(seeds):.4f}"
    res.to_csv(out_dir / "screening_results.csv", index=False)
    gains.to_csv(out_dir / "screening_gains.csv", index=False)
    syn.to_csv(out_dir / "screening_synergy.csv", index=False)
    return res, gains, syn, info, noise
