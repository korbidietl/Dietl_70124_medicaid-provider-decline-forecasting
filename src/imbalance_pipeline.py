"""Steps 0-5 of the extreme-imbalance pipeline (notebook 11). Each step reads what it needs from the stored results / scores,
so steps can be run in separate sessions. Parameters live in notebook 11 (cfg dict)."""
import json

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import average_precision_score, precision_recall_curve

from src import imbalance as imb

SHOW = ["model", "split", "PR_AUC", "PR_AUC_ci_low", "PR_AUC_ci_high", "lift@5%", "lift@10%", "lift@10%_ci_low", "lift@10%_ci_high",
        "precision@10%", "recall@10%", "F1@thr", "MCC@thr", "Brier", "ROC_AUC"]


class Ctx:
    """Everything shared by the steps."""

    def __init__(self, cfg, log=print):
        self.cfg, self.log = cfg, log
        self.df, self.num, self.cat = imb.load_data(cfg["model_path"], cfg["suffix"], cfg["feature_set"], cfg["external"])
        self.spl = {s: self.df[self.df.split == s] for s in ("train", "val", "test")}
        self.store = imb.Store(cfg["out_dir"], cfg["score_dir"], self.df)
        self.boots = {s: imb.Bootstrap(self.spl[s], cfg["n_boot"], cfg["seed"]) for s in ("val", "test")}
        ytr = self.spl["train"]["y"].values
        self.neg_pos = (ytr == 0).sum() / ytr.sum()
        self.info = pd.DataFrame({s: {"rows": len(d), "positives": int(d.y.sum()), "prevalence": round(d.y.mean(), 4),
                                      "clinicians": d.provider_id.nunique(), "first_origin": f"{d.month.min():%Y-%m}",
                                      "last_origin": f"{d.month.max():%Y-%m}"} for s, d in self.spl.items()}).T
        self._tm = None

    @property
    def tm(self):
        if self._tm is None:
            self._tm = imb.TreeMatrices(self.df, self.num, self.cat)
            self.log(f"tree matrices: {self._tm.design.width} columns")
        return self._tm

    def scores(self, name):
        return self.store.load_scores(name)


# ---------------------------------------------------------------------------------------------------------------------
def step0_protocol(ctx, extra=()):
    c = ctx.cfg
    L = ["# Protocol: extreme-imbalance pipeline (notebook 11)", "",
         "Framework: Villanueva-Garcia, Moral-Arce & Garcia Villalba, cumulative pipeline for extreme imbalanced classification.", "",
         "## Data", f"- feature set: {c['fs']} = {len(ctx.num)} numeric/binary + {len(ctx.cat)} categorical features ({', '.join(ctx.cat)})",
         f"- sample: {c['sample_pct']}% of clinicians (hash of the unit id); unit = servicing NPI (billing NPI if none) x origin month",
         c.get("target_text", "- target: y = 1 if mean claim lines t+1..t+6 <= 30% of mean t-11..t and mean t+4..t+6 also <= 30% (sustained 70% drop)"),
         "- eligibility: >= 12 months history, >= 9 active of the last 12 months, active in t, mean >= 50 claim lines/month (t-11..t); "
         "onset gate: mean t-2..t >= 0.8 x mean t-11..t",
         "- split by origin month: train <= 2021-06, validation 2022-01..2022-12, test 2023-07..2024-04 (embargo between: no label overlap)",
         f"- class ratio in train: {ctx.neg_pos:.1f} negatives per positive (sqrt = {ctx.neg_pos ** 0.5:.2f})", "",
         ctx.info.to_markdown(), "",
         "## Parameters",
         f"- seed {c['seed']}",
         "- metrics (src/imbalance.py: metrics): PR-AUC; precision, recall, lift at top 5% and 10%; F1 and MCC at the threshold that maximises F1 "
         "on validation; Brier score and reliability curve; ROC-AUC; vol_recall@10% (share of lost claim volume in the top 10%)",
         f"- 95% CIs: {c['n_boot']} bootstrap resamples of clinicians (all months of a clinician together), identical resamples for every model",
         "- selection (hyperparameters, early stopping, threshold, isotonic calibration, winner): validation only",
         "- trees: missing values kept (native handling), categories one-hot, month_of_year numeric; logistic: signed log, "
         "median imputation + missing indicator, standardisation, one-hot",
         "- reference rows: L2 logistic regression (scores of notebook 10, read from data/processed if the file exists) and XGBoost variant A "
         "(default hyperparameters)", ""]
    L += list(extra)
    (c["out_dir"] / "protocol.md").write_text("\n".join(L))
    ctx.log("protocol.md written")


# ---------------------------------------------------------------------------------------------------------------------
def step1_baselines(ctx):
    c, spl, store = ctx.cfg, ctx.spl, ctx.store
    rows, t = [], imb.Timer()
    p = {s: -spl[s]["trend_3_12"].fillna(1).values for s in ("val", "test")}
    rows += imb.evaluate_model(store, ctx.boots, "B0 naive rule (-trend_3_12)", 1, p["val"], p["test"], is_prob=False,
                               info={"family": "rule", "params": "score = -(mean t-2..t / mean t-11..t)"})
    pred_path = c["processed"] / f"02_pred_{c['fs']}{c['suffix']}.parquet"
    if pred_path.exists():
        pr = pd.read_parquet(pred_path)
        if "p_logistic" in pr:
            pv, pt = (spl[s][["provider_id", "month"]].merge(pr, on=["provider_id", "month"], how="left")["p_logistic"].values
                      for s in ("val", "test"))
            if not (np.isnan(pv).any() or np.isnan(pt).any()):
                rows += imb.evaluate_model(store, ctx.boots, "REF logistic L2 (notebook 02)", 1, pv, pt,
                                           info={"family": "logistic", "params": "L2, C chosen on val"})
    prep = imb.enet_prep(ctx.num, ctx.cat)
    X = {"train": prep.fit_transform(spl["train"][ctx.num + ctx.cat])}
    X.update({s: prep.transform(spl[s][ctx.num + ctx.cat]) for s in ("val", "test")})
    ytr, yva = spl["train"]["y"].values, spl["val"]["y"].values
    grid, models = [], {}
    for C in c["enet_C"]:
        for l1 in c["enet_l1"]:
            t.lap()
            m = imb.fit_enet(X["train"], ytr, C, l1, c["enet_max_iter"], c["seed"])
            sec = t.lap()
            ap = average_precision_score(yva, m.predict_proba(X["val"])[:, 1])
            grid.append({"C": C, "l1_ratio": l1, "val_PR_AUC": ap, "iterations": int(np.max(m.n_iter_)),
                         "converged": int(np.max(m.n_iter_)) < c["enet_max_iter"], "nonzero_coefs": int((m.coef_ != 0).sum()), "fit_s": sec})
            models[(C, l1)] = (m, sec)
            ctx.log(f"elastic net C={C} l1_ratio={l1}: val PR-AUC {ap:.4f} ({sec:.0f}s, {grid[-1]['iterations']} it)")
    grid = pd.DataFrame(grid)
    grid.to_csv(c["out_dir"] / "step1_enet_grid.csv", index=False)
    best = grid.sort_values("val_PR_AUC", ascending=False).iloc[0]
    m, sec = models[(best.C, best.l1_ratio)]
    rows += imb.evaluate_model(store, ctx.boots, "B1 elastic-net logistic", 1, m.predict_proba(X["val"])[:, 1], m.predict_proba(X["test"])[:, 1],
                               info={"family": "logistic", "rows_used": len(ytr), "train_time_s": sec,
                                     "params": imb.dumps({"C": best.C, "l1_ratio": best.l1_ratio, "max_iter": c["enet_max_iter"],
                                                          "converged": bool(best.converged)})})
    res = store.write_rows(rows)
    return res[res.step == 1], grid


# ---------------------------------------------------------------------------------------------------------------------
def _variants(ctx):
    v = {"A": ("no weighting", 1.0, None),
         "B1": ("scale_pos_weight = neg/pos", ctx.neg_pos, None),
         "B2": ("scale_pos_weight = sqrt(neg/pos)", ctx.neg_pos ** 0.5, None)}
    v.update({k: (f"undersample negatives to 1:{r}", 1.0, r) for k, r in ctx.cfg["under"].items()})
    return v


def step2_imbalance(ctx):
    c, tm, store = ctx.cfg, ctx.tm, ctx.store
    rows, t = [], imb.Timer()
    ntr = len(tm.y["train"])
    for fam in c["families"]:
        for v, (desc, spw, ratio) in _variants(ctx).items():
            idx = imb.undersample(tm.y["train"], ratio, c["seed"]) if ratio else np.arange(ntr)
            t.lap()
            m = imb.fit_tree(fam, {}, tm.X["train"][idx], tm.y["train"][idx], tm.X["val"], tm.y["val"], spw, c["seed"])
            sec = t.lap()
            pv, pt = imb.predict(m, tm.X["val"]), imb.predict(m, tm.X["test"])
            name = f"S2 {fam} {v}"
            info = {"family": fam, "variant": v, "imbalance": desc, "rows_used": len(idx), "positives_used": int(tm.y["train"][idx].sum()),
                    "train_time_s": sec, "params": imb.dumps({"n_trees": int(m.n_used_), "scale_pos_weight": spw})}
            rows += imb.evaluate_model(store, ctx.boots, name, 2, pv, pt, info={**info, "calibrated": False})
            if v != "A":
                iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(pv, tm.y["val"])
                rows += imb.evaluate_model(store, ctx.boots, name + " +isotonic", 2, iso.predict(pv), iso.predict(pt),
                                           info={**info, "calibrated": True, "note": "isotonic fitted on val: val metrics in-sample"})
            ctx.log(f"{name}: val PR-AUC {average_precision_score(tm.y['val'], pv):.4f}, {int(m.n_used_)} trees, {sec:.0f}s")
    res = store.write_rows(rows)
    s2 = res[(res.step == 2) & (res.split == "val") & (res.calibrated == False)]   # noqa: E712  (column may hold NaN)
    win = s2.sort_values(["PR_AUC", "lift@10%"], ascending=False).iloc[0]
    winner = {"family": win.family, "variant": win.variant, "model": win.model, "val_PR_AUC": float(win.PR_AUC)}
    (c["out_dir"] / "step2_winner.json").write_text(json.dumps(winner, indent=1))
    tab = res[res.step == 2].pivot_table(index=["family", "variant", "calibrated"], columns="split",
                                         values=["PR_AUC", "lift@10%", "F1@thr", "MCC@thr", "Brier"]).round(4)
    tab.to_csv(c["out_dir"] / "step2_comparison.csv")
    return res[res.step == 2], winner, tab


# ---------------------------------------------------------------------------------------------------------------------
def _space(trial, fam):
    common = dict(learning_rate=trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
                  subsample=trial.suggest_float("subsample", 0.5, 1.0), colsample_bytree=trial.suggest_float("colsample_bytree", 0.4, 1.0),
                  reg_lambda=trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True), n_estimators=3000)
    if fam == "xgboost":
        return dict(common, max_depth=trial.suggest_int("max_depth", 3, 10),
                    min_child_weight=trial.suggest_float("min_child_weight", 1.0, 50.0, log=True))
    return dict(common, num_leaves=trial.suggest_int("num_leaves", 15, 255, log=True), max_depth=trial.suggest_int("max_depth", 3, 12),
                min_child_samples=trial.suggest_int("min_child_samples", 20, 500, log=True),
                min_child_weight=trial.suggest_float("min_child_weight", 1e-3, 10.0, log=True))


def _spw(variant, neg_pos):
    return {"B1": neg_pos, "B2": neg_pos ** 0.5}.get(variant, 1.0)


def step3_tuning(ctx):
    import optuna
    c, tm, store = ctx.cfg, ctx.tm, ctx.store
    winner = json.loads((c["out_dir"] / "step2_winner.json").read_text())
    fam, var = winner["family"], winner["variant"]
    ratio = c["under"].get(var, c["tune_ratio"])                    # tune on undersampled data (the winner's own ratio if it is a C variant)
    idx_t = imb.undersample(tm.y["train"], ratio, c["seed"])
    spw_t = _spw(var, ratio)                                          # class weight recomputed for the tuning data
    Xt, yt = tm.X["train"][idx_t], tm.y["train"][idx_t]
    ctx.log(f"tuning {fam} {var}: {len(idx_t):,} rows (1:{ratio}), scale_pos_weight {spw_t:.2f}, {c['n_trials']} trials")

    def objective(trial):
        m = imb.fit_tree(fam, _space(trial, fam), Xt, yt, tm.X["val"], tm.y["val"], spw_t, c["seed"])
        trial.set_user_attr("n_trees", int(m.n_used_))
        return average_precision_score(tm.y["val"], imb.predict(m, tm.X["val"]))

    def progress(study, trial):
        if (trial.number + 1) % 10 == 0:
            ctx.log(f"trial {trial.number + 1}: best val PR-AUC so far {study.best_value:.4f}")

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=c["seed"]))
    study.optimize(objective, n_trials=c["n_trials"], callbacks=[progress])
    study.trials_dataframe().to_csv(c["out_dir"] / "step3_optuna_trials.csv", index=False)
    best = dict(study.best_params, n_estimators=3000)
    (c["out_dir"] / "step3_best_params.json").write_text(json.dumps({"family": fam, "variant": var, "tuning_ratio": ratio,
                                                                     "best_val_PR_AUC_tuning": study.best_value, **best}, indent=1))
    # refit on the full training period with the winner's own imbalance treatment
    ntr = len(tm.y["train"])
    idx = imb.undersample(tm.y["train"], c["under"][var], c["seed"]) if var in c["under"] else np.arange(ntr)
    spw = _spw(var, ctx.neg_pos)
    t = imb.Timer()
    t.lap()
    m = imb.fit_tree(fam, best, tm.X["train"][idx], tm.y["train"][idx], tm.X["val"], tm.y["val"], spw, c["seed"])
    sec = t.lap()
    pv, pt = imb.predict(m, tm.X["val"]), imb.predict(m, tm.X["test"])
    name = f"S3 tuned {fam} {var}"
    info = {"family": fam, "variant": var, "rows_used": len(idx), "positives_used": int(tm.y["train"][idx].sum()), "train_time_s": sec,
            "params": imb.dumps({**best, "n_trees": int(m.n_used_), "scale_pos_weight": spw})}
    rows = imb.evaluate_model(store, ctx.boots, name, 3, pv, pt, info={**info, "calibrated": False})
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(pv, tm.y["val"])
    rows += imb.evaluate_model(store, ctx.boots, name + " +isotonic", 3, iso.predict(pv), iso.predict(pt),
                               info={**info, "calibrated": True, "note": "isotonic fitted on val: val metrics in-sample"})
    res = store.write_rows(rows)
    imp = importance(ctx, m, fam)
    imp.to_csv(c["out_dir"] / "feature_importance.csv", index=False)
    ctx.log(f"{name}: val PR-AUC {average_precision_score(tm.y['val'], pv):.4f}, {int(m.n_used_)} trees")
    return res[res.step == 3], imp


def importance(ctx, m, fam, n_rep=3, shap_rows=30000):
    """Permutation importance (val PR-AUC drop, mean of n_rep) and mean |SHAP| (val subsample) per feature."""
    tm, seed = ctx.tm, ctx.cfg["seed"]
    X, y = tm.X["val"].copy(), tm.y["val"]
    base = average_precision_score(y, imb.predict(m, X))
    rng = np.random.default_rng(seed)
    rows = []
    for f in tm.features:
        J = tm.design.idx[f]
        saved = X[:, J].copy()
        drops = []
        for _ in range(n_rep):
            X[:, J] = saved[rng.permutation(len(y))]
            drops.append(base - average_precision_score(y, imb.predict(m, X)))
        X[:, J] = saved
        rows.append({"feature": "month_of_year" if f == "month_num" else f, "perm_drop_PR_AUC_val": np.mean(drops), "perm_sd": np.std(drops)})
    sub = X[rng.choice(len(X), min(shap_rows, len(X)), replace=False)]
    if fam == "xgboost":
        import xgboost as xgb
        contrib = m.get_booster().predict(xgb.DMatrix(sub, missing=np.nan), pred_contribs=True, iteration_range=(0, int(m.n_used_)))
    else:
        contrib = m.booster_.predict(sub, pred_contrib=True, num_iteration=int(m.n_used_))
    for r, f in zip(rows, tm.features):
        r["shap_mean_abs"] = float(np.abs(contrib[:, tm.design.idx[f]].sum(axis=1)).mean())
    out = pd.DataFrame(rows).sort_values("perm_drop_PR_AUC_val", ascending=False)
    out["shap_rank"] = out.shap_mean_abs.rank(ascending=False, method="min").astype(int)
    return out


# ---------------------------------------------------------------------------------------------------------------------
def chain(ctx):
    """Final model of each step that exists so far (in order). Step 2/3 use the uncalibrated scores for ranking metrics."""
    out = ["B0 naive rule (-trend_3_12)", "B1 elastic-net logistic"]
    wpath = ctx.cfg["out_dir"] / "step2_winner.json"
    if wpath.exists():
        w = json.loads(wpath.read_text())
        out.append(w["model"])
        bp = ctx.cfg["out_dir"] / "step3_best_params.json"
        if bp.exists():
            out.append(f"S3 tuned {w['family']} {w['variant']}")
    return [m for m in out if ctx.store.has_scores(m)]


def gains(ctx):
    """Gain of each step's final model over the previous one, paired bootstrap CIs, val and test."""
    names = chain(ctx)
    sc = {n: ctx.scores(n) for n in names}
    rows = []
    for prev, new in zip(names, names[1:]):
        for split in ("val", "test"):
            y = ctx.spl[split]["y"].values
            (a_lo, a_hi), (l_lo, l_hi) = imb.paired_gain(ctx.boots[split], sc[new][split], sc[prev][split])
            d_ap = average_precision_score(y, sc[new][split]) - average_precision_score(y, sc[prev][split])
            d_l = imb._top(y, sc[new][split], 0.1)[2] - imb._top(y, sc[prev][split], 0.1)[2]
            rows.append({"from": prev, "to": new, "split": split, "d_PR_AUC": d_ap, "d_PR_AUC_ci": f"[{a_lo:.4f}, {a_hi:.4f}]",
                         "d_lift@10%": d_l, "d_lift@10%_ci": f"[{l_lo:.2f}, {l_hi:.2f}]",
                         "verdict": "gain beyond CI" if a_lo > 0 else ("loss beyond CI" if a_hi < 0 else "within noise")})
    return pd.DataFrame(rows)


def step5_outputs(ctx):
    """Plots (PR curves, lift at top k, calibration) for the final model of each step + gains table."""
    import matplotlib.pyplot as plt
    c = ctx.cfg
    names = chain(ctx)
    res = ctx.store.results()
    cal = [n + " +isotonic" for n in names if ctx.store.has_scores(n + " +isotonic")]
    sc = {n: ctx.scores(n) for n in names + cal}
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    for i, split in enumerate(("val", "test")):
        y = ctx.spl[split]["y"].values
        for n in names:
            prec, rec, _ = precision_recall_curve(y, sc[n][split])
            ax[i].plot(rec, prec, label=f"{n} (AP {average_precision_score(y, sc[n][split]):.3f})")
        ax[i].axhline(y.mean(), color="grey", ls="--", label=f"random ({y.mean():.3f})")
        ax[i].set(xlabel="recall", ylabel="precision", title=f"Precision-recall ({split})", ylim=(0, 0.5))
        ax[i].legend(fontsize=7)
    plt.tight_layout()
    plt.savefig(c["out_dir"] / "pr_curves.png", dpi=130)
    plt.close()
    ks = np.arange(0.01, 0.31, 0.01)
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    for i, split in enumerate(("val", "test")):
        y = ctx.spl[split]["y"].values
        for n in names:
            ax[i].plot(ks * 100, [imb._top(y, sc[n][split], k)[2] for k in ks], label=n)
        ax[i].axhline(1, color="grey", ls="--")
        ax[i].set(xlabel="top k % flagged", ylabel="lift (precision / prevalence)", title=f"Lift at top k ({split})")
        ax[i].legend(fontsize=7)
    plt.tight_layout()
    plt.savefig(c["out_dir"] / "lift_top_k.png", dpi=130)
    plt.close()
    fig, ax = plt.subplots(figsize=(6, 5))
    y = ctx.spl["test"]["y"].values
    for n in [n for n in names if not n.startswith("B0")] + cal:
        mp, fr = imb.reliability(y, sc[n]["test"])
        ax.plot(mp, fr, marker="o", ms=3, label=n)
    lim = max(0.15, float(y.mean()) * 4)
    ax.plot([0, lim], [0, lim], color="grey", ls="--")
    ax.set(xlabel="predicted probability", ylabel="observed decline rate", title="Calibration (test, 10 quantile bins)", xlim=(0, lim), ylim=(0, lim))
    ax.legend(fontsize=6)
    plt.tight_layout()
    plt.savefig(c["out_dir"] / "calibration.png", dpi=130)
    plt.close()
    g = gains(ctx)
    g.to_csv(c["out_dir"] / "step_gains.csv", index=False)
    return g, res


def summary_text(ctx):
    res = ctx.store.results()
    if res.empty:
        return "no results yet"
    sep = "\n\n"
    parts = [f"feature set {ctx.cfg['fs']}, {ctx.cfg['sample_pct']}% sample; neg/pos in train {ctx.neg_pos:.1f}", "**rows**" + sep + ctx.info.to_markdown()]
    cols = [col for col in SHOW if col in res.columns]
    parts.append("**all models**" + sep + res[cols].round(4).to_markdown(index=False))
    g = gains(ctx)
    if len(g):
        parts.append("**gain of each step over the previous one (paired clinician bootstrap)**" + sep + g.round(4).to_markdown(index=False))
    v = res[(res.split == "val") & (res.model != "B0 naive rule (-trend_3_12)")]
    if len(v):
        best = v.sort_values("PR_AUC", ascending=False).iloc[0]
        ratio = best.PR_AUC / best.prevalence
        parts.append(f"best validation PR-AUC: {best.PR_AUC:.4f} ({best.model}) = {ratio:.2f} x the positive rate ({best.prevalence:.4f})"
                     + (" -> BELOW 2x: weak signal; likely reasons: weak features, label noise, suppression of small cells, COVID / "
                        "unwinding periods; do not add complexity" if ratio < 2 else ""))
    return sep.join(parts)
