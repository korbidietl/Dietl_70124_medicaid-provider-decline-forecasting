"""Levels 1-6 completion of the imbalance framework (notebook 20). Reuses src/imbalance.py and src/imbalance_pipeline.py unchanged.

Step 1  threshold analysis of ALL stored models (default 0.5, F1/F2/G-Mean/BA-optimal tuned on validation): F1, F2, BA, G-Mean, MCC + bootstrap CIs
Step 2  Level 3/4: SMOTENC (hybrid with undersampling, and alone), imputed-data control, focal loss, hybrid loss (weighted BCE + focal)
Step 3  Level 6: Random Forest + stacking (time-ordered out-of-fold predictions, logistic-regression meta-learner)

Rules as before: every choice on validation only; scores of every model are stored (data/processed/18_scores/...);
results of the new models go into the same results.csv (rows of a rerun replace their own rows).
"""
import json
import re

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.ensemble import RandomForestClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_curve

from src import imbalance as imb

EPS_FD = 1e-3
BASE_RE = r"^S2 (xgboost|lightgbm) (A|B1|B2|C1|C2)$"


# ---------------------------------------------------------------------------------------------------------------------
# threshold-based metrics
# ---------------------------------------------------------------------------------------------------------------------
def confusion(y, pred):
    tp = int((pred & (y == 1)).sum())
    fp = int((pred & (y == 0)).sum())
    fn = int((~pred & (y == 1)).sum())
    tn = int((~pred & (y == 0)).sum())
    return tp, fp, fn, tn


def rates(tp, fp, fn, tn):
    prec, rec, spec = tp / max(tp + fp, 1), tp / max(tp + fn, 1), tn / max(tn + fp, 1)

    def fbeta(b):
        d = b * b * prec + rec
        return (1 + b * b) * prec * rec / d if d > 0 else 0.0

    den = np.sqrt(float(tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return {"precision": prec, "recall": rec, "specificity": spec, "F1": fbeta(1), "F2": fbeta(2), "BA": 0.5 * (rec + spec),
            "GMean": float(np.sqrt(rec * spec)), "MCC": (tp * tn - fp * fn) / den if den > 0 else 0.0}


def thr_fbeta(y, p, beta):
    prec, rec, thr = precision_recall_curve(y, p)
    f = (1 + beta ** 2) * prec[:-1] * rec[:-1] / np.clip(beta ** 2 * prec[:-1] + rec[:-1], 1e-12, None)
    return float(thr[int(np.nanargmax(f))])


def thr_gmean(y, p):
    fpr, tpr, thr = roc_curve(y, p)
    return float(thr[int(np.argmax(np.sqrt(tpr * (1 - fpr))))])


def thr_ba(y, p):
    fpr, tpr, thr = roc_curve(y, p)
    return float(thr[int(np.argmax(tpr - fpr))])


def _boot_rates(boot, y, pred):
    out = {k: [] for k in ("F1", "F2", "BA", "GMean")}
    for i in boot.idx:
        r = rates(*confusion(y[i], pred[i]))
        for k in out:
            out[k].append(r[k])
    return {k: imb.Bootstrap.ci(np.array(v)) for k, v in out.items()}


def step1_thresholds(ctx):
    """All stored models x 5 threshold rules (thresholds tuned on val, applied to val and test); bootstrap CIs on test."""
    sd = ctx.store.score_dir
    names = sorted(f.stem for f in sd.glob("*.parquet") if not f.name.startswith("._"))
    yv, yt = ctx.spl["val"]["y"].values, ctx.spl["test"]["y"].values
    rows = []
    for name in names:
        sc = ctx.store.load_scores(name)
        pv, pt = sc["val"], sc["test"]
        rules = {"default 0.5": 0.5, "F1-optimal": thr_fbeta(yv, pv, 1), "F2-optimal": thr_fbeta(yv, pv, 2),
                 "GMean-optimal": thr_gmean(yv, pv), "BA-optimal": thr_ba(yv, pv)}
        if name.startswith("B0") or "mean-rank" in name:
            rules.pop("default 0.5")                      # the naive rule and the rank vote are not probabilities
        for rule, t in rules.items():
            for split, y, p in (("val", yv, pv), ("test", yt, pt)):
                pred = p >= t
                row = {"model": name, "rule": rule, "split": split, "threshold": t, "flagged_share": pred.mean(), **rates(*confusion(y, pred))}
                if split == "test":
                    for k, (lo, hi) in _boot_rates(ctx.boots["test"], y, pred).items():
                        row[f"{k}_ci_low"], row[f"{k}_ci_high"] = lo, hi
                rows.append(row)
        ctx.log(f"thresholds: {name}")
    res = pd.DataFrame(rows)
    res.to_csv(ctx.cfg["out_dir"] / "threshold_metrics.csv", index=False)
    return res


def threshold_tables(res):
    t = res[res.split == "test"]
    d = t[t.rule == "default 0.5"].set_index("model")
    a = pd.DataFrame({"F1": d.F1, "F1 95% CI": d.apply(lambda r: f"[{r.F1_ci_low:.3f}, {r.F1_ci_high:.3f}]", axis=1), "F2": d.F2, "BA": d.BA,
                      "GMean": d.GMean, "recall": d.recall, "precision": d.precision, "flagged share": d.flagged_share})
    b = {}
    for rule, m in (("F1-optimal", "F1"), ("F2-optimal", "F2"), ("GMean-optimal", "GMean"), ("BA-optimal", "BA")):
        b[f"{m} @ {rule}"] = t[t.rule == rule].set_index("model")[m]
    return a, pd.DataFrame(b)


# ---------------------------------------------------------------------------------------------------------------------
# custom losses for XGBoost (focal, hybrid)
# ---------------------------------------------------------------------------------------------------------------------
def _focal_grad(z, y, gamma, alpha):
    """d loss / d z of the focal loss -alpha_t (1-p_t)^gamma log(p_t); alpha weights the positive class, 1-alpha the negative class."""
    p = np.clip(expit(z), 1e-7, 1 - 1e-7)
    g1 = alpha * (gamma * p * (1 - p) ** gamma * np.log(p) - (1 - p) ** (gamma + 1))
    g0 = (1 - alpha) * (p ** (gamma + 1) - gamma * p ** gamma * (1 - p) * np.log(1 - p))
    return np.where(y == 1, g1, g0)


def _bce_grad_hess(z, y, w_pos):
    p = expit(z)
    w = np.where(y == 1, w_pos, 1.0)
    return w * (p - y), w * p * (1 - p)


def loss_grad_hess(z, y, kind, gamma, alpha, w_pos, lam, hess_mode="fd"):
    """kind 'focal': focal loss; kind 'hybrid': lam * weighted BCE (positive weight w_pos) + (1 - lam) * focal loss.
    hess_mode 'fd': focal Hessian as central finite difference of the gradient, clipped to a small positive value (focal loss is not convex).
    hess_mode 'bce': stable surrogate, class-weighted BCE Hessian alpha_t * p * (1 - p) (exact focal gradient, Newton-like scale of BCE)."""
    z, y = np.asarray(z, dtype=np.float64), np.asarray(y, dtype=np.float64)      # float64: log(1 - p) must not hit log(0) in float32
    gf = _focal_grad(z, y, gamma, alpha)
    if hess_mode == "bce":
        p = expit(z)
        hf = np.clip(np.where(y == 1, alpha, 1 - alpha) * p * (1 - p), 1e-6, None)
    else:
        hf = np.clip((_focal_grad(z + EPS_FD, y, gamma, alpha) - _focal_grad(z - EPS_FD, y, gamma, alpha)) / (2 * EPS_FD), 1e-6, None)
    if kind == "focal":
        return gf, hf
    gb, hb = _bce_grad_hess(z, y, w_pos)
    return lam * gb + (1 - lam) * gf, lam * hb + (1 - lam) * hf


def fit_xgb_custom(Xtr, ytr, Xva, yva, spec, w_pos, seed, base_p, history=None):
    """XGBoost booster with a custom objective; starts at the base rate (base_margin), early stopping on validation PR-AUC.
    history (list, optional): receives the validation PR-AUC of every boosting round (to see whether training works at all)."""
    import xgboost as xgb
    z0 = float(logit(base_p))
    dtr = xgb.DMatrix(Xtr, label=ytr, base_margin=np.full(len(ytr), z0, dtype=np.float32))
    dva = xgb.DMatrix(Xva, label=yva, base_margin=np.full(len(yva), z0, dtype=np.float32))

    def obj(preds, d):
        return loss_grad_hess(preds, d.get_label(), spec["kind"], spec["gamma"], spec["alpha"], w_pos, spec.get("lam", 1.0), spec.get("hess", "fd"))

    params = {"tree_method": "hist", "learning_rate": 0.05, "max_depth": 4, "min_child_weight": spec["mcw"], "subsample": 0.8,
              "colsample_bytree": 0.8, "eval_metric": "aucpr", "seed": seed}
    er = {}
    booster = xgb.train(params, dtr, num_boost_round=2000, obj=obj, evals=[(dva, "val")], early_stopping_rounds=imb.EARLY_STOP,
                        verbose_eval=False, evals_result=er)
    if history is not None:
        history.extend(er["val"]["aucpr"])
    return booster


def predict_custom(booster, X, base_p):
    import xgboost as xgb
    d = xgb.DMatrix(X, base_margin=np.full(len(X), float(logit(base_p)), dtype=np.float32))
    return expit(booster.predict(d, iteration_range=(0, booster.best_iteration + 1), output_margin=True))


# ---------------------------------------------------------------------------------------------------------------------
# step 2: SMOTENC, imputed control, focal / hybrid loss
# ---------------------------------------------------------------------------------------------------------------------
def _record(ctx, name, step, pv, pt, info, calibrate=True):
    rows = imb.evaluate_model(ctx.store, ctx.boots, name, step, pv, pt, info={**info, "calibrated": False})
    if calibrate:
        iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(pv, ctx.tm.y["val"])
        rows += imb.evaluate_model(ctx.store, ctx.boots, name + " +isotonic", step, iso.predict(pv), iso.predict(pt),
                                   info={**info, "calibrated": True, "note": "isotonic fitted on val: val metrics in-sample"})
    return rows


def step2_resampling_and_loss(ctx):
    c, tm, log = ctx.cfg, ctx.tm, ctx.log
    ytr, yva = tm.y["train"], tm.y["val"]
    t = imb.Timer()
    # imputed matrices for SMOTE (median of train + missing indicator for every column with missing values in train)
    X0 = {s: tm.X[s] for s in ("train", "val", "test")}
    med = np.nan_to_num(np.nanmedian(X0["train"], axis=0)).astype(np.float32)      # float32: keeps the imputed copies small
    nan_cols = np.flatnonzero(np.isnan(X0["train"]).any(axis=0))

    def impute(X):
        return np.hstack([np.where(np.isnan(X), med, X), np.isnan(X[:, nan_cols]).astype(np.float32)]).astype(np.float32)

    Xtr, Xva, Xte = impute(X0["train"]), impute(X0["val"]), impute(X0["test"])
    ind_cols = np.arange(X0["train"].shape[1], Xtr.shape[1])
    groups = [np.asarray(tm.design.idx[cc]) for cc in tm.design.cat]
    cat_mask = np.zeros(Xtr.shape[1], dtype=bool)
    for g in groups:
        cat_mask[g] = True
    log(f"imputed matrix: {Xtr.shape[1]} columns ({len(nan_cols)} missing indicators, {len(groups)} categorical groups)")

    def smote(X, y):
        from imblearn.over_sampling import SMOTENC
        n0 = len(y)
        sm = SMOTENC(categorical_features=np.flatnonzero(cat_mask).tolist(), sampling_strategy=c["smote_to"], k_neighbors=5, random_state=c["seed"])
        Xr, yr = sm.fit_resample(X, y)
        assert np.allclose(np.asarray(Xr[:1000], dtype=np.float32), X[:1000]), "SMOTENC changed the order of the original rows"
        Xn = np.array(Xr[n0:], dtype=np.float32)
        for g in groups:                                   # one-hot groups: keep exactly one active level per synthetic row
            arg = Xn[:, g].argmax(axis=1)
            Xn[:, g] = 0.0
            Xn[np.arange(len(Xn)), g[arg]] = 1.0
        Xn[:, ind_cols] = (Xn[:, ind_cols] >= 0.5).astype(np.float32)
        return np.vstack([X, Xn]).astype(np.float32), np.concatenate([y, np.asarray(yr[n0:])])

    def run_tree(name, X, y, desc, extra):
        t.lap()
        m = imb.fit_tree("xgboost", {}, X, y, Xva, yva, 1.0, c["seed"])
        sec = t.lap()
        pv, pt = imb.predict(m, Xva), imb.predict(m, Xte)
        info = {"family": "xgboost", "variant": name.split()[2], "imbalance": desc, "rows_used": len(y), "positives_used": int(y.sum()),
                "train_time_s": sec, "params": imb.dumps({"n_trees": int(m.n_used_), **extra})}
        ctx.store.write_rows(_record(ctx, name, 2, pv, pt, info))
        log(f"{name}: val PR-AUC {average_precision_score(yva, pv):.4f}, {int(m.n_used_)} trees, {sec:.0f}s")

    run_tree("S2x xgboost A-imputed", Xtr, ytr, "no weighting, median-imputed matrix (control for SMOTE)", {})
    idx = imb.undersample(ytr, c["smote_under"], c["seed"])
    Xs, ys = smote(Xtr[idx], ytr[idx])
    run_tree("S2x xgboost D1 smote", Xs, ys, f"undersample negatives to 1:{c['smote_under']}, then SMOTENC to 1:{round(1 / c['smote_to'])}",
             {"smote_to": c["smote_to"], "under": c["smote_under"]})
    del Xs, ys
    Xs, ys = smote(Xtr, ytr)
    run_tree("S2x xgboost D2 smote", Xs, ys, f"SMOTENC on the full training data to 1:{round(1 / c['smote_to'])}", {"smote_to": c["smote_to"]})
    del Xs, ys
    # focal / hybrid loss on the full training data, NaN-native matrix, start at the base rate
    base_p = float(ytr.mean())
    w_pos = ctx.neg_pos ** 0.5
    for name, spec in c["focal"].items():
        spec = dict(spec)
        if spec["alpha"] is None:
            spec["alpha"] = w_pos / (1 + w_pos)
        t.lap()
        bst = fit_xgb_custom(X0["train"], ytr, X0["val"], yva, spec, w_pos, c["seed"], base_p)
        sec = t.lap()
        pv, pt = predict_custom(bst, X0["val"], base_p), predict_custom(bst, X0["test"], base_p)
        info = {"family": "xgboost", "variant": name.split()[2], "imbalance": f"custom loss: {spec['kind']}", "rows_used": len(ytr),
                "positives_used": int(ytr.sum()), "train_time_s": sec,
                "params": imb.dumps({"n_trees": int(bst.best_iteration + 1), **{k: v for k, v in spec.items()}, "w_pos": w_pos})}
        ctx.store.write_rows(_record(ctx, name, 2, pv, pt, info))
        log(f"{name}: val PR-AUC {average_precision_score(yva, pv):.4f}, {bst.best_iteration + 1} trees, {sec:.0f}s")
    res = ctx.store.results()
    return res[res.model.str.startswith("S2x")]


# ---------------------------------------------------------------------------------------------------------------------
# step 3: Random Forest + stacking with time-ordered out-of-fold predictions
# ---------------------------------------------------------------------------------------------------------------------
def _best_bases(ctx):
    """Best variant (val PR-AUC, uncalibrated) of XGBoost and LightGBM among the plain imbalance variants of step 2."""
    res = ctx.store.results()
    v = res[(res.step == 2) & (res.split == "val") & res.model.str.match(BASE_RE)]
    out = {}
    for fam in ("xgboost", "lightgbm"):
        r = v[v.family == fam].sort_values("PR_AUC", ascending=False).iloc[0]
        p = json.loads(r.params)
        out[fam] = {"model": r.model, "variant": r.variant, "n_trees": int(p["n_trees"]), "spw": float(p["scale_pos_weight"])}
    return out


def _fit_fixed(fam, X, y, n_trees, spw, seed):
    """Fixed number of trees (taken from the full-train fit; no early stopping inside the folds)."""
    if fam == "xgboost":
        from xgboost import XGBClassifier
        return XGBClassifier(**{**imb.XGB_DEFAULT, "n_estimators": n_trees}, scale_pos_weight=spw, tree_method="hist", n_jobs=-1,
                             random_state=seed).fit(X, y)
    import lightgbm as lgb
    return lgb.LGBMClassifier(**{**imb.LGB_DEFAULT, "n_estimators": n_trees}, scale_pos_weight=spw, random_state=seed, n_jobs=-1,
                              verbose=-1).fit(X, y)


def _fit_rf(X, y, ratio, seed):
    idx = imb.undersample(y, ratio, seed)
    return RandomForestClassifier(n_estimators=300, min_samples_leaf=50, max_features="sqrt", n_jobs=-1, random_state=seed).fit(X[idx], y[idx])


def step3_stacking(ctx):
    c, tm, spl, store, log, seed = ctx.cfg, ctx.tm, ctx.spl, ctx.store, ctx.log, ctx.cfg["seed"]
    bases = _best_bases(ctx)
    log(f"base learners: {bases}")
    enet = pd.read_csv(c["out_dir"] / "step1_enet_grid.csv").sort_values("val_PR_AUC", ascending=False).iloc[0]
    train, ytr = spl["train"], tm.y["train"]
    ratio = {"C1": c["under"]["C1"], "C2": c["under"]["C2"]}
    names = ["xgboost", "lightgbm", "random forest", "elastic net"]
    oof = {n: np.full(len(ytr), np.nan) for n in names}
    for (s, e) in c["stack_blocks"]:
        s, e = pd.Timestamp(s), pd.Timestamp(e)
        rows = np.flatnonzero((train["month"] <= s - pd.DateOffset(months=c["stack_embargo"])).values)
        te = np.flatnonzero(((train["month"] >= s) & (train["month"] <= e)).values)
        log(f"fold {s:%Y-%m}..{e:%Y-%m}: train {len(rows):,} rows (origins <= {s - pd.DateOffset(months=c['stack_embargo']):%Y-%m}), predict {len(te):,}")
        for fam in ("xgboost", "lightgbm"):
            b = bases[fam]
            r = rows[imb.undersample(ytr[rows], ratio[b["variant"]], seed)] if b["variant"] in ratio else rows
            m = _fit_fixed(fam, tm.X["train"][r], ytr[r], b["n_trees"], b["spw"], seed)
            oof[fam][te] = m.predict_proba(tm.X["train"][te])[:, 1]
        oof["random forest"][te] = _fit_rf(tm.X["train"][rows], ytr[rows], c["rf_under"], seed).predict_proba(tm.X["train"][te])[:, 1]
        cols = ctx.num + ctx.cat
        prep = imb.enet_prep(ctx.num, ctx.cat)
        Xe = prep.fit_transform(train.iloc[rows][cols])
        me = imb.fit_enet(Xe, ytr[rows], float(enet.C), float(enet.l1_ratio), c["enet_max_iter"], seed)
        oof["elastic net"][te] = me.predict_proba(prep.transform(train.iloc[te][cols]))[:, 1]
        log("fold done")
    ok = ~np.isnan(oof["xgboost"])
    oof_tab = pd.DataFrame({n: {"oof_rows": int(ok.sum()), "oof_PR_AUC": average_precision_score(ytr[ok], oof[n][ok])} for n in names}).T
    # final base scores on validation / test (base learners fitted on the full training period)
    sc = {"xgboost": store.load_scores(bases["xgboost"]["model"]), "lightgbm": store.load_scores(bases["lightgbm"]["model"]),
          "elastic net": store.load_scores("B1 elastic-net logistic")}
    t = imb.Timer()
    t.lap()
    rf = _fit_rf(tm.X["train"], ytr, c["rf_under"], seed)
    sec = t.lap()
    sc["random forest"] = {s: rf.predict_proba(tm.X[s])[:, 1] for s in ("val", "test")}
    rows_out = imb.evaluate_model(store, ctx.boots, "S4 random forest", 4, sc["random forest"]["val"], sc["random forest"]["test"],
                                  info={"family": "random forest", "rows_used": int(len(imb.undersample(ytr, c["rf_under"], seed))),
                                        "train_time_s": sec, "params": imb.dumps({"n_estimators": 300, "min_samples_leaf": 50, "undersample": c["rf_under"]})})
    clip = lambda p: logit(np.clip(p, 1e-6, 1 - 1e-6))
    meta = LogisticRegression(C=1.0, max_iter=2000).fit(np.column_stack([clip(oof[n][ok]) for n in names]), ytr[ok])
    coef = pd.DataFrame({"base learner": names, "meta coefficient (logit scale)": meta.coef_[0]})
    coef.loc[len(coef)] = ["intercept", float(meta.intercept_[0])]
    pm = {s: meta.predict_proba(np.column_stack([clip(sc[n][s]) for n in names]))[:, 1] for s in ("val", "test")}
    rows_out += imb.evaluate_model(store, ctx.boots, "S4 stacking (LR meta)", 4, pm["val"], pm["test"],
                                   info={"family": "stacking", "params": imb.dumps({"bases": ", ".join(f"{k}: {v['model']}" for k, v in bases.items()),
                                                                                  "folds": len(c["stack_blocks"]), "oof_rows": int(ok.sum())})})
    store.write_rows(rows_out)
    # gain of the stack over the best single base learner (chosen by validation PR-AUC), paired bootstrap
    yv = ctx.spl["val"]["y"].values
    best = max(names, key=lambda n: average_precision_score(yv, sc[n]["val"]))
    g = []
    for split in ("val", "test"):
        y = ctx.spl[split]["y"].values
        (a_lo, a_hi), (l_lo, l_hi) = imb.paired_gain(ctx.boots[split], pm[split], sc[best][split])
        d_ap = average_precision_score(y, pm[split]) - average_precision_score(y, sc[best][split])
        d_l = imb._top(y, pm[split], 0.1)[2] - imb._top(y, sc[best][split], 0.1)[2]
        g.append({"from": f"best base: {best}", "to": "S4 stacking (LR meta)", "split": split, "d_PR_AUC": d_ap, "d_PR_AUC_ci": f"[{a_lo:.4f}, {a_hi:.4f}]",
                  "d_lift@10%": d_l, "d_lift@10%_ci": f"[{l_lo:.2f}, {l_hi:.2f}]",
                  "verdict": "gain beyond CI" if a_lo > 0 else ("loss beyond CI" if a_hi < 0 else "within noise")})
    gains = pd.DataFrame(g)
    gains.to_csv(c["out_dir"] / "step3_stack_gains.csv", index=False)
    coef.to_csv(c["out_dir"] / "step3_stack_meta_coefficients.csv", index=False)
    oof_tab.to_csv(c["out_dir"] / "step3_oof_base_quality.csv")
    return gains, coef, oof_tab


# ---------------------------------------------------------------------------------------------------------------------
# step 4: focal loss with a stable Hessian (rerun of the two invalid focal fits of step 2); step 5: voting
# ---------------------------------------------------------------------------------------------------------------------
def step4_focal_stable(ctx):
    """Focal loss with the exact focal gradient but the class-weighted BCE Hessian (hess 'bce'); validation PR-AUC of every round is stored
    (val_aucpr_first / val_aucpr_best / rounds_run in the params column) so that a degenerate fit is visible."""
    c, tm, log = ctx.cfg, ctx.tm, ctx.log
    ytr, yva = tm.y["train"], tm.y["val"]
    base_p, w_pos, t = float(ytr.mean()), ctx.neg_pos ** 0.5, imb.Timer()
    for name, spec in c["focal_stable"].items():
        spec = dict(spec)
        if spec["alpha"] is None:
            spec["alpha"] = w_pos / (1 + w_pos)
        hist = []
        t.lap()
        bst = fit_xgb_custom(tm.X["train"], ytr, tm.X["val"], yva, spec, w_pos, c["seed"], base_p, history=hist)
        sec = t.lap()
        n_trees = int(bst.best_iteration + 1)
        pv, pt = predict_custom(bst, tm.X["val"], base_p), predict_custom(bst, tm.X["test"], base_p)
        info = {"family": "xgboost", "variant": name.split()[2], "imbalance": f"custom loss: {spec['kind']} (stable Hessian)", "rows_used": len(ytr),
                "positives_used": int(ytr.sum()), "train_time_s": sec,
                "params": imb.dumps({"n_trees": n_trees, **spec, "w_pos": w_pos, "val_aucpr_first": float(hist[0]), "val_aucpr_best": float(max(hist)),
                                     "rounds_run": len(hist)})}
        ctx.store.write_rows(_record(ctx, name, 2, pv, pt, info))
        log(f"{name}: val PR-AUC {average_precision_score(yva, pv):.4f}, {n_trees} trees of {len(hist)} rounds (val aucpr first round {hist[0]:.4f}, best {max(hist):.4f}), {sec:.0f}s")
        if n_trees < 10:
            log(f"WARNING: {name} stopped after {n_trees} trees: still degenerate")
    res = ctx.store.results()
    return res[res.model.str.startswith("S2x xgboost F") & res.model.str.contains("stable")]


def step5_voting(ctx):
    """Soft voting over the four base learners of the stack (needs step 3): mean of the logits and mean of the ranks. No training, no meta-learner."""
    from scipy.stats import rankdata
    store = ctx.store
    bases = _best_bases(ctx)
    names = {"xgboost": bases["xgboost"]["model"], "lightgbm": bases["lightgbm"]["model"], "random forest": "S4 random forest",
             "elastic net": "B1 elastic-net logistic"}
    assert all(store.has_scores(n) for n in names.values()), "scores missing: run step 3 first (Random Forest)"
    sc = {k: store.load_scores(n) for k, n in names.items()}
    clip = lambda p: logit(np.clip(p, 1e-6, 1 - 1e-6))
    vote = {"mean-logit": {s: expit(np.mean([clip(sc[k][s]) for k in sc], axis=0)) for s in ("val", "test")},
            "mean-rank": {s: np.mean([rankdata(sc[k][s]) / len(sc[k][s]) for k in sc], axis=0) for s in ("val", "test")}}
    rows = []
    for v, p in vote.items():
        rows += imb.evaluate_model(store, ctx.boots, f"S4 voting {v} (4 bases)", 5, p["val"], p["test"], is_prob=(v == "mean-logit"),
                                   info={"family": "voting", "params": imb.dumps({"bases": ", ".join(names.values())})})
    store.write_rows(rows)
    yv = ctx.spl["val"]["y"].values
    best = max(sc, key=lambda k: average_precision_score(yv, sc[k]["val"]))
    refs = {f"best base: {best}": sc[best]}
    if store.has_scores("S4 stacking (LR meta)"):
        refs["S4 stacking (LR meta)"] = store.load_scores("S4 stacking (LR meta)")
    g = []
    for v, p in vote.items():
        for rname, r in refs.items():
            for split in ("val", "test"):
                y = ctx.spl[split]["y"].values
                (a_lo, a_hi), (l_lo, l_hi) = imb.paired_gain(ctx.boots[split], p[split], r[split])
                g.append({"from": rname, "to": f"S4 voting {v}", "split": split,
                          "d_PR_AUC": average_precision_score(y, p[split]) - average_precision_score(y, r[split]), "d_PR_AUC_ci": f"[{a_lo:.4f}, {a_hi:.4f}]",
                          "d_lift@10%": imb._top(y, p[split], 0.1)[2] - imb._top(y, r[split], 0.1)[2], "d_lift@10%_ci": f"[{l_lo:.2f}, {l_hi:.2f}]",
                          "verdict": "gain beyond CI" if a_lo > 0 else ("loss beyond CI" if a_hi < 0 else "within noise")})
    gains = pd.DataFrame(g)
    gains.to_csv(ctx.cfg["out_dir"] / "step5_voting_gains.csv", index=False)
    return gains


# ---------------------------------------------------------------------------------------------------------------------
# step 6: voting that includes the tuned XGBoost
# ---------------------------------------------------------------------------------------------------------------------
def _vote(sc, keys, kind):
    from scipy.stats import rankdata
    clip = lambda p: logit(np.clip(p, 1e-6, 1 - 1e-6))
    if kind == "mean-logit":
        return {s: expit(np.mean([clip(sc[k][s]) for k in keys], axis=0)) for s in ("val", "test")}
    return {s: np.mean([rankdata(sc[k][s]) / len(sc[k][s]) for k in keys], axis=0) for s in ("val", "test")}


def step6_voting_tuned(ctx):
    """Voting with the tuned XGBoost (step 3 of notebook 18): (a) it replaces the untuned XGBoost in the four-base vote, (b) it is added as a fifth base.
    Both as mean logit and mean rank; paired gains vs the tuned XGBoost alone and vs the four-base vote of step 5 (same kind)."""
    c, store = ctx.cfg, ctx.store
    bases = _best_bases(ctx)
    w = json.loads((c["out_dir"] / "step2_winner.json").read_text())
    tuned = f"S3 tuned {w['family']} {w['variant']}"
    names = {"xgboost": bases["xgboost"]["model"], "tuned xgboost": tuned, "lightgbm": bases["lightgbm"]["model"],
             "random forest": "S4 random forest", "elastic net": "B1 elastic-net logistic"}
    assert all(store.has_scores(n) for n in names.values()), "scores missing: run notebook 18 (step 3) and notebook 20 step 3 first"
    sc = {k: store.load_scores(n) for k, n in names.items()}
    sets = {"tuned XGB replaces XGB": ["tuned xgboost", "lightgbm", "random forest", "elastic net"],
            "5 bases incl. tuned XGB": ["xgboost", "tuned xgboost", "lightgbm", "random forest", "elastic net"]}
    rows, votes = [], {}
    for label, keys in sets.items():
        for kind in ("mean-logit", "mean-rank"):
            p = _vote(sc, keys, kind)
            name = f"S4 voting {kind} ({label})"
            votes[name] = (kind, p)
            rows += imb.evaluate_model(store, ctx.boots, name, 6, p["val"], p["test"], is_prob=(kind == "mean-logit"),
                                       info={"family": "voting", "params": imb.dumps({"bases": ", ".join(names[k] for k in keys)})})
    store.write_rows(rows)
    g = []
    for name, (kind, p) in votes.items():
        refs = {f"{tuned} alone": sc["tuned xgboost"]}
        old = f"S4 voting {kind} (4 bases)"
        if store.has_scores(old):
            refs[old] = store.load_scores(old)
        for rname, r in refs.items():
            for split in ("val", "test"):
                y = ctx.spl[split]["y"].values
                (a_lo, a_hi), (l_lo, l_hi) = imb.paired_gain(ctx.boots[split], p[split], r[split])
                g.append({"from": rname, "to": name, "split": split,
                          "d_PR_AUC": average_precision_score(y, p[split]) - average_precision_score(y, r[split]), "d_PR_AUC_ci": f"[{a_lo:.4f}, {a_hi:.4f}]",
                          "d_lift@10%": imb._top(y, p[split], 0.1)[2] - imb._top(y, r[split], 0.1)[2], "d_lift@10%_ci": f"[{l_lo:.2f}, {l_hi:.2f}]",
                          "verdict": "gain beyond CI" if a_lo > 0 else ("loss beyond CI" if a_hi < 0 else "within noise")})
    gains = pd.DataFrame(g)
    gains.to_csv(c["out_dir"] / "step6_voting_tuned_gains.csv", index=False)
    return gains


# ---------------------------------------------------------------------------------------------------------------------
def write_protocol(ctx):
    c = ctx.cfg
    L = ["# Protocol addendum: levels 3-6 completed (notebook 20)", "",
         "Same data, split, seed, metric function (src/imbalance.py) and bootstrap resamples as notebook 18. Validation is used for every choice.", "",
         "## Step 1: threshold analysis of all stored models",
         "- thresholds tuned on validation: F1-optimal, F2-optimal, G-Mean-optimal (sqrt(recall x specificity)), balanced-accuracy-optimal; plus the default threshold 0.5 "
         "(not for the naive rule). Applied unchanged to test. 95% CIs for F1, F2, BA, G-Mean by clinician-cluster bootstrap.", "",
         "## Step 2: resampling and loss shaping (XGBoost, default hyperparameters, early stopping on validation PR-AUC)",
         f"- imputed control: no resampling, matrix median-imputed (train medians) with a missing indicator per column that has missing values in train",
         f"- D1: undersample negatives to 1:{c['smote_under']}, then SMOTENC to 1:{round(1 / c['smote_to'])} (positive:negative); D2: SMOTENC to 1:{round(1 / c['smote_to'])} on the full training data. "
         "SMOTENC (k = 5) with the one-hot groups of the categorical features as categorical columns; after generation exactly one level per group is kept and "
         "missing indicators are rounded; synthetic rows only in training data.",
         "- focal loss (gamma = 2, alpha = 0.5), weighted focal loss (gamma = 2, alpha = w/(1+w), w = sqrt(neg/pos)), hybrid loss = 0.5 x weighted BCE "
         "(positive weight sqrt(neg/pos)) + 0.5 x focal loss. Custom XGBoost objective; Hessian of the focal part by central finite difference, clipped at 1e-6; "
         "boosting starts at the base rate (base_margin); min_child_weight set per variant because focal Hessians are small. Full training data, NaN-native.", "",
         "## Step 3: Random Forest and stacking (level 6)",
         f"- base learners: best XGBoost and best LightGBM variant of step 2 (by validation PR-AUC), Random Forest (300 trees, min_samples_leaf 50, negatives undersampled to 1:{c['rf_under']}), "
         "elastic net (best grid point of step 1). Meta-learner: logistic regression on the logits of the base predictions.",
         f"- out-of-fold predictions strictly time-ordered: blocks {c['stack_blocks']}; every block is predicted by base learners fitted only on origins at least "
         f"{c['stack_embargo']} months earlier (embargo = label horizon); the number of trees is fixed to the full-train fit (no early stopping in folds).",
         "", "## Step 4: focal loss with a stable Hessian (rerun)",
         "- focal fits of step 2: rows without the suffix 'stable' in results.csv. "
         "Step 4 uses the exact focal gradient with the class-weighted BCE Hessian alpha_t * p * (1 - p), min_child_weight 1; F1b gamma 2 / alpha 0.5, "
         "F2b gamma 2 / alpha = w/(1+w) (w = sqrt(neg/pos)), F3b gamma 1 / alpha 0.5. The validation PR-AUC of the first round, the best round and the number "
         "of rounds are stored in the params column.", "",
         "## Step 5: voting",
         "- soft voting over the four base learners of the stack: mean of the logits (back-transformed) and mean of the within-split ranks. No training; compared "
         "with the best single base learner and with the stack by paired bootstrap.", ""]
    (c["out_dir"] / "protocol_levels_3_6.md").write_text("\n".join(L))
