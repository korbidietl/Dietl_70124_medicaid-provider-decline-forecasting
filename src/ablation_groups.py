"""Ablation of the external data by group (notebook 14) and availability of every external feature at the prediction date.

The five external families are grouped as follows:
  provider characteristics   nppes   (entity type, taxonomy family, NPI age, ...)
  geography                  county, ctx   (county deprivation / vulnerability / density; HPSA, MUA, health-center sites, community resilience)
  peer utilization trends    peer    (trend of comparable clinicians: same specialty, same state; own trend minus peer trend)
  state enrollment context   context (state-month Medicaid / CHIP enrollment dynamics, lagged 2 months)   [other]
Own history (A + B + hist + group + code = 'ref') is always in the model. All runs: same rows (nppes_ok and county_ok), tuned XGBoost (parameters of notebook 11, negatives
undersampled 1:10), several seeds; scores of the seeds are averaged before the paired clinician bootstrap.
  add-one      ref + one group                 compared with ref
  leave-one-out all external minus one group     compared with ref + all external
  availability ref + the externals that are as of t (peer, context) / ref + the snapshot externals (nppes, county, ctx)    compared with ref
Availability of every external feature at the prediction date: taken from the leakage check of src/feature_catalog.py (availability_table).
"""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from src import feature_map as fmap
from src import imbalance as imb
from src.featuresets import EXT5, REF, TUNED_KEYS, _arrays, _ci, _verdict

GROUPS = {"provider characteristics (nppes)": ["nppes"], "geography (county, ctx)": ["county", "ctx"],
          "peer utilization trends (peer)": ["peer"], "state enrollment context (context)": ["context"]}


def build_configs(present):
    ref = [f for f in REF if f in present]
    allext = [f for f in EXT5 if f in present]
    ext = {g: [f for f in fams if f in present] for g, fams in GROUPS.items()}
    cfg = {"ref (own history)": ref, "ref + all external": ref + allext}
    cmp_ = {"ref + all external": "ref (own history)"}
    for g, fams in ext.items():
        cfg[f"ref + {g}"] = ref + fams
        cmp_[f"ref + {g}"] = "ref (own history)"
    for g, fams in ext.items():
        cfg[f"all external - {g}"] = ref + [f for f in allext if f not in fams]
        cmp_[f"all external - {g}"] = "ref + all external"
    asof, snap = [f for f in ("peer", "context") if f in present], [f for f in ("nppes", "county", "ctx") if f in present]
    cfg["ref + externals as of t (peer, context)"] = ref + asof
    cfg["ref + snapshot externals (nppes, county, ctx)"] = ref + snap
    cmp_["ref + externals as of t (peer, context)"] = cmp_["ref + snapshot externals (nppes, county, ctx)"] = "ref (own history)"
    return cfg, cmp_


def run_group_ablation(model_path, suffix, params_path, out_dir, seeds, n_boot, boot_seed, log=print):
    out_dir.mkdir(parents=True, exist_ok=True)
    df, missing = fmap.load_table(model_path, suffix, log=log)
    present = [f for f in REF + EXT5 if f not in missing]
    ana = df[df.analysis].reset_index(drop=True)
    tr, va, te = fmap.splits(fmap.tree_frame(ana))
    cfg, cmp_ = build_configs(present)
    D = fmap.Design(tr, *fmap.tree_lists(*fmap.run_features(["A", "B"] + cfg["ref + all external"])))
    Xtr, Xva, Xte = (D.transform(d) for d in (tr, va, te))
    ytr, yva, yte = tr["y"].values, va["y"].values, te["y"].values
    pj = json.loads(Path(params_path).read_text())
    tp, ratio = {k: pj[k] for k in TUNED_KEYS}, int(pj["tuning_ratio"])
    boot = imb.Bootstrap(te, n_boot, boot_seed)
    log(f"analysis rows {len(ana):,}; {len(cfg)} configurations x {len(seeds)} seeds; matrices {D.width} columns")
    S, rows = {}, []
    for name, fams in cfg.items():
        n, c = fmap.tree_lists(*fmap.run_features(["A", "B"] + fams))
        J = D.cols(n + c)
        for sd in seeds:
            t0 = time.time()
            idx = imb.undersample(ytr, ratio, sd)
            m = imb.fit_tree("xgboost", tp, Xtr[np.ix_(idx, J)], ytr[idx], Xva[:, J], yva, 1.0, sd)
            pv, pt = imb.predict(m, Xva[:, J]), imb.predict(m, Xte[:, J])
            S[(name, sd)] = (pv, pt)
            met = imb.metrics(te, pt)
            rows.append({"configuration": name, "seed": sd, "n_features": len(n) + len(c), "trees": int(m.n_used_), "val_PR_AUC": average_precision_score(yva, pv),
                         "test_PR_AUC": met["PR_AUC"], "lift@10%": met["lift@10%"]})
            log(f"{name} seed {sd}: val {rows[-1]['val_PR_AUC']:.4f} test {met['PR_AUC']:.4f} lift {met['lift@10%']:.2f}, {int(m.n_used_)} trees, {time.time() - t0:.0f}s")
    runs = pd.DataFrame(rows)
    avg, AP, LIFT, PR, PRV = {}, {}, {}, {}, {}
    for name in cfg:
        pv = np.mean([S[(name, sd)][0] for sd in seeds], axis=0)
        pt = np.mean([S[(name, sd)][1] for sd in seeds], axis=0)
        AP[name], LIFT[name] = _arrays(boot, yte, pt)
        PR[name], PRV[name] = average_precision_score(yte, pt), average_precision_score(yva, pv)
    total = PR["ref + all external"] - PR["ref (own history)"]
    out = []
    for name in cfg:
        r = runs[runs.configuration == name]
        row = {"configuration": name, "n_features": int(r.n_features.iloc[0]), "test PR-AUC (seed-averaged)": PR[name], "sd over seeds (single fit)": r.test_PR_AUC.std(ddof=1),
               "val PR-AUC (seed-averaged)": PRV[name]}
        if name in cmp_:
            ref = cmp_[name]
            lo, hi = _ci(AP[name] - AP[ref])
            llo, lhi = _ci(LIFT[name] - LIFT[ref])
            row.update({"compared with": ref, "d test PR-AUC": PR[name] - PR[ref], "d PR-AUC 95% CI": f"[{lo:+.4f}, {hi:+.4f}]", "d lift@10% 95% CI": f"[{llo:+.2f}, {lhi:+.2f}]",
                        "d val PR-AUC": PRV[name] - PRV[ref], "verdict (test PR-AUC)": _verdict(lo, hi)})
            if name.startswith("all external -"):
                row["share of the total gain lost"] = (PR[ref] - PR[name]) / total if total else np.nan
            elif name.startswith("ref + ") and name != "ref + all external":
                row["share of the total gain"] = (PR[name] - PR[ref]) / total if total else np.nan
        out.append(row)
    summ = pd.DataFrame(out)
    runs.to_csv(out_dir / "ablation_groups_runs.csv", index=False)
    summ.to_csv(out_dir / "ablation_groups_summary.csv", index=False)
    return runs, summ


def availability_table():
    """Availability at the prediction date of every external feature, from the leakage check of the feature catalog."""
    from src import feature_catalog as fc
    df = pd.DataFrame(fc.CATALOG)
    df = df[df.family.isin(EXT5)].copy()
    gmap = {f: g for g, fams in GROUPS.items() for f in fams}
    df["group"] = df.family.map(gmap)

    def tier(s):
        s = str(s)
        if s.startswith("OK: only data"):
            return "as of t"
        if s.startswith("OK: state-month"):
            return "as of t, lagged 2 months (final / revised report rows)"
        if s.startswith("OK ("):
            return "values as of t, grouping from a 2026 snapshot (taxonomy, state)"
        if s.startswith("Snapshot"):
            return "static snapshot taken after t"
        if s.startswith("Partly"):
            return "dates as of t, score / site list of today"
        return s[:50]
    df["availability at the prediction date"] = df.leakage_check.map(tier)
    t = df.groupby(["group", "family", "availability at the prediction date"]).agg(features=("feature_name", "size"), examples=("feature_name", lambda v: ", ".join(list(v)[:5]))).reset_index()
    return t
