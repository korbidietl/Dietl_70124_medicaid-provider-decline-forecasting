"""Final combined run (notebook 15): external data + tuned XGBoost + voting + validation-tuned thresholds, with a control without external data.

Two feature sets on the same rows (clinician-months with an NPPES record and a county, as notebook 13):
  ref      = B + hist + group + code
  ref+ext5 = ref + nppes + peer + context + county + ctx
For each set five base learners: XGBoost (best imbalance variant of notebook 11, default parameters), tuned XGBoost (Optuna parameters of notebook 11,
negatives undersampled 1:10), LightGBM (best variant), Random Forest (negatives undersampled 1:10), elastic-net logistic (best grid point of notebook 11);
then voting (mean logit and mean rank) over the five. Every model: PR-AUC, lift, ROC-AUC, Brier and threshold metrics (F1, F2, G-Mean, balanced accuracy,
MCC) at the default threshold 0.5 and at thresholds tuned on validation, with clinician-cluster bootstrap CIs on test; paired gains for the key comparisons.
Scores are stored in data/processed/23_scores. One seed.
"""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from src import feature_map as fmap
from src import featuresets as fs
from src import imbalance as imb
from src import imbalance_ext as ext

KINDS = ("mean-logit", "mean-rank")
BASES = ["xgboost", "tuned xgboost", "lightgbm", "random forest", "elastic net"]


def best_variants(results_csv):
    res = pd.read_csv(results_csv)
    v = res[(res.step == 2) & (res.split == "val") & res.model.str.match(ext.BASE_RE)]
    return {fam: v[v.family == fam].sort_values("PR_AUC", ascending=False).iloc[0].variant for fam in ("xgboost", "lightgbm")}


def variant_cfg(v, neg_pos):
    """variant -> (scale_pos_weight, undersampling ratio)"""
    return {"A": (1.0, None), "B1": (neg_pos, None), "B2": (neg_pos ** 0.5, None), "C1": (1.0, 10), "C2": (1.0, 5)}[v]


def run_final(model_path, suffix, params_path, results_csv, enet_csv, out_dir, score_dir, seed, n_boot, log=print):
    out_dir.mkdir(parents=True, exist_ok=True)
    score_dir.mkdir(parents=True, exist_ok=True)
    df, missing = fmap.load_table(model_path, suffix, log=log)
    present = [f for f in fs.FAMS_ALL if f not in missing]
    ref = [f for f in fs.REF if f in present]
    sets = {"ref": ref, "ref+ext5": ref + [f for f in fs.EXT5 if f in present]}
    ana = df[df.analysis].reset_index(drop=True)
    info = ana.groupby("split").agg(rows=("y", "size"), positives=("y", "sum"), prevalence=("y", "mean"), clinicians=("provider_id", "nunique"))
    tr, va, te = fmap.splits(fmap.tree_frame(ana))
    D = fmap.Design(tr, *fmap.tree_lists(*fmap.run_features(["A", "B"] + sets["ref+ext5"])))
    Xtr, Xva, Xte = (D.transform(d) for d in (tr, va, te))
    ytr, yva, yte = tr["y"].values, va["y"].values, te["y"].values
    neg_pos = (ytr == 0).sum() / ytr.sum()
    pj = json.loads(Path(params_path).read_text())
    tp, tratio = {k: pj[k] for k in fs.TUNED_KEYS}, int(pj["tuning_ratio"])
    variants = best_variants(results_csv)
    enet = pd.read_csv(enet_csv).sort_values("val_PR_AUC", ascending=False).iloc[0]
    boot = imb.Bootstrap(te, n_boot, seed)
    log(f"analysis rows {len(ana):,}; sets {sets}; variants {variants}; neg/pos {neg_pos:.1f}; elastic net C={enet.C} l1_ratio={enet.l1_ratio}")

    models = {}                                           # name -> (val scores, test scores, is probability)
    for tag, fams in sets.items():
        num, cat = fmap.run_features(["A", "B"] + fams)
        n, c = fmap.tree_lists(num, cat)
        J = D.cols(n + c)
        sc, t = {}, imb.Timer()

        def tree(key, family, params, spw, ratio):
            idx = imb.undersample(ytr, ratio, seed) if ratio else np.arange(len(ytr))
            t.lap()
            m = imb.fit_tree(family, params, Xtr[np.ix_(idx, J)], ytr[idx], Xva[:, J], yva, spw, seed)
            sc[key] = {"val": imb.predict(m, Xva[:, J]), "test": imb.predict(m, Xte[:, J])}
            log(f"[{tag}] {key}: val PR-AUC {average_precision_score(yva, sc[key]['val']):.4f}, {int(m.n_used_)} trees, {t.lap():.0f}s")

        spw, ratio = variant_cfg(variants["xgboost"], neg_pos)
        tree("xgboost", "xgboost", {}, spw, ratio)
        tree("tuned xgboost", "xgboost", tp, 1.0, tratio)
        spw, ratio = variant_cfg(variants["lightgbm"], neg_pos)
        tree("lightgbm", "lightgbm", {}, spw, ratio)
        t.lap()
        rf = ext._fit_rf(Xtr[:, J], ytr, 10, seed)
        sc["random forest"] = {s: rf.predict_proba(X[:, J])[:, 1] for s, X in (("val", Xva), ("test", Xte))}
        log(f"[{tag}] random forest: val PR-AUC {average_precision_score(yva, sc['random forest']['val']):.4f}, {t.lap():.0f}s")
        cols = num + cat
        prep = imb.enet_prep(num, cat)
        me = imb.fit_enet(prep.fit_transform(tr[cols]), ytr, float(enet.C), float(enet.l1_ratio), 300, seed)
        sc["elastic net"] = {"val": me.predict_proba(prep.transform(va[cols]))[:, 1], "test": me.predict_proba(prep.transform(te[cols]))[:, 1]}
        log(f"[{tag}] elastic net: val PR-AUC {average_precision_score(yva, sc['elastic net']['val']):.4f}, {t.lap():.0f}s")
        for k in BASES:
            models[f"[{tag}] {k}"] = (sc[k]["val"], sc[k]["test"], True)
        for kind in KINDS:
            p = ext._vote(sc, BASES, kind)
            models[f"[{tag}] voting {kind}"] = (p["val"], p["test"], kind == "mean-logit")

    summ, th, AP, LIFT, PR = [], [], {}, {}, {}
    for name, (pv, pt, is_prob) in models.items():
        met = imb.metrics(te, pt, None, is_prob)
        ap, lift = fs._arrays(boot, yte, pt)
        AP[name], LIFT[name], PR[name] = ap, lift, met["PR_AUC"]
        (alo, ahi), (llo, lhi) = fs._ci(ap), fs._ci(lift)
        summ.append({"model": name, "val_PR_AUC": average_precision_score(yva, pv), "test_PR_AUC": met["PR_AUC"], "PR_AUC_ci": f"[{alo:.4f}, {ahi:.4f}]",
                     "lift@10%": met["lift@10%"], "lift_ci": f"[{llo:.2f}, {lhi:.2f}]", "lift@5%": met["lift@5%"], "ROC_AUC": met["ROC_AUC"], "Brier": met["Brier"],
                     "precision@10%": met["precision@10%"], "recall@10%": met["recall@10%"], "vol_recall@10%": met["vol_recall@10%"]})
        rules = {"default 0.5": 0.5, "F1-optimal": ext.thr_fbeta(yva, pv, 1), "F2-optimal": ext.thr_fbeta(yva, pv, 2),
                 "GMean-optimal": ext.thr_gmean(yva, pv), "BA-optimal": ext.thr_ba(yva, pv)}
        if not is_prob:
            rules.pop("default 0.5")
        for rule, thr in rules.items():
            for split, y, p in (("val", yva, pv), ("test", yte, pt)):
                pred = p >= thr
                row = {"model": name, "rule": rule, "split": split, "threshold": thr, "flagged_share": pred.mean(), **ext.rates(*ext.confusion(y, pred))}
                if split == "test":
                    for k, (lo, hi) in ext._boot_rates(boot, y, pred).items():
                        row[f"{k}_ci_low"], row[f"{k}_ci_high"] = lo, hi
                th.append(row)
        pd.concat([va[["provider_id", "month"]].assign(split="val", score=pv), te[["provider_id", "month"]].assign(split="test", score=pt)]).to_parquet(
            score_dir / f"{name.replace('/', '-')}.parquet", index=False)
        log(f"evaluated {name}")
    summ, th = pd.DataFrame(summ), pd.DataFrame(th)

    te_x, te_r = "[ref+ext5] tuned xgboost", "[ref] tuned xgboost"
    ve_x, ve_r = "[ref+ext5] voting mean-logit", "[ref] voting mean-logit"
    pairs = [(te_x, te_r, "data effect, tuned XGBoost"), (ve_x, te_x, "voting vs tuned XGBoost, with data"), (ve_r, te_r, "voting vs tuned XGBoost, without data"),
             (ve_x, ve_r, "data effect, voting"), (ve_x, te_r, "final model (data + voting) vs best single model without data"),
             ("[ref+ext5] voting mean-rank", "[ref+ext5] tuned xgboost", "rank voting vs tuned XGBoost, with data")]
    g = []
    for a, b, label in pairs:
        da, dl = AP[a] - AP[b], LIFT[a] - LIFT[b]
        (lo, hi), (llo, lhi) = fs._ci(da), fs._ci(dl)
        g.append({"comparison": label, "model": a, "vs": b, "d_PR_AUC": PR[a] - PR[b], "d_PR_AUC_ci": f"[{lo:.4f}, {hi:.4f}]", "d_lift@10%_ci": f"[{llo:.2f}, {lhi:.2f}]",
                  "verdict": fs._verdict(lo, hi)})
    gains = pd.DataFrame(g)
    summ.to_csv(out_dir / "final_models.csv", index=False)
    th.to_csv(out_dir / "final_thresholds.csv", index=False)
    gains.to_csv(out_dir / "final_gains.csv", index=False)
    return summ, th, gains, info


def wide(summ, th):
    """One row per model: ranking metrics and threshold metrics (test) with CIs."""
    t = th[th.split == "test"]
    ci = lambda r, k: f"[{r[k + '_ci_low']:.3f}, {r[k + '_ci_high']:.3f}]"
    w = summ.set_index("model")[["test_PR_AUC", "PR_AUC_ci", "lift@10%", "lift_ci", "ROC_AUC", "Brier"]].copy()
    d = t[t.rule == "default 0.5"].set_index("model")
    f = t[t.rule == "F1-optimal"].set_index("model")
    b = t[t.rule == "BA-optimal"].set_index("model")
    w["F1 @0.5"] = d["F1"]
    w["BA @0.5"] = d["BA"]
    w["F1 @F1-opt"] = f["F1"]
    w["F1 CI"] = f.apply(lambda r: ci(r, "F1"), axis=1)
    w["F2 @F2-opt"] = t[t.rule == "F2-optimal"].set_index("model")["F2"]
    w["GMean @GMean-opt"] = t[t.rule == "GMean-optimal"].set_index("model")["GMean"]
    w["BA @BA-opt"] = b["BA"]
    w["BA CI"] = b.apply(lambda r: ci(r, "BA"), axis=1)
    return w
