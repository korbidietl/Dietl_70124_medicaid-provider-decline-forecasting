"""Notebook 34: the full modelling programme on the all-months label (decline of at least 50% in which the clinician keeps billing in every month of t+4..t+6).

Target (binary): y = 1 for outcome class 1 (original conditions AND every one of t+4, t+5, t+6 above zero), y = 0 for class 0 (no decline); rows of class 2 (intermittent decline) and class 3
(complete stop) are NOT in the model table of this label ("clean table"); they are kept in a second table ("excluded table") that is only used for the evaluation in which the model also has to
score them (stops and pauses counted as negatives = lower bound, as positives = generous bound). Everything else (healthy-at-t gate, eligibility, chronological split) is unchanged.

This module holds what is new; the pipeline itself (imbalance steps, levels 3-6, feature-set screening, external ablation) is reused unchanged from src/imbalance*.py, src/featuresets.py and
src/ablation_groups.py and simply pointed at the new model table:
  build_tables          clean / excluded model tables, split and monthly prevalence tables and figure
  run_config_ablation   leave-one-family-out ablation of the OWN features (which history features still matter once stops are excluded) with the same protocol as notebook 14
  importance_compare    permutation / SHAP importance of the tuned model under the new label next to the original label
  select_composite      composite feature set from the learnings (rule on VALIDATION PR-AUC only, documented in the output)
  run_composite         final models (five base learners x three seeds, seed-averaged, mean-logit voting) for ref / composite / ref+ext5, evaluated on clean rows (headline),
                        on first-origin rows, and on all rows with stops and pauses counted as negatives or as positives; alert composition by outcome class; calibration under the prevalence shift
"""
import json
import time
from pathlib import Path

import duckdb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import average_precision_score

from src import ablation_groups as ag
from src import event_study_alt as es
from src import feature_map as fmap
from src import featuresets as fs
from src import final_run as fr
from src import imbalance as imb
from src import imbalance_ext as ext
from src.target_eda import C

DROP = 0.5
KEY = int(round(DROP * 100))
MIN_GAIN = 0.001                     # validation PR-AUC (seed-averaged) a component must add / remove to change the composite: about the noise of one tuned fit (0.001-0.002)
STOP_SIGNALS = ("months_since_zero", "revoked_by_t", "enrl_status_cd", "enrl_medicaid", "enrl_chip")
SPLITS = ("train", "val", "test")


# ---------------------------------------------------------------------------------------------------------------------
# tables
# ---------------------------------------------------------------------------------------------------------------------
def _run(sql, register=None):
    """Execute on a fresh connection; DuckDB 2.0 sometimes raises an intermittent INTERNAL error on parquet scans, so retry once with one thread."""
    last = None
    for threads in (4, 1, 1):
        con = duckdb.connect()
        try:
            con.execute(f"SET threads={threads}")
            for k, v in (register or {}).items():
                con.register(k, v)
            cur = con.execute(sql)
            try:
                return cur.df()
            except Exception:                    # statements without a result set (COPY)
                return None
        except Exception as e:
            last = e
        finally:
            con.close()
    raise last


def build_tables(any_path, panel_path, model_path, out_clean, out_excl, drop=DROP, log=print):
    """Writes the clean table (classes 0 and 1, y = class 1) and the excluded table (classes 2 and 3, y = 0 as placeholder). Both keep every column of the model table and add
    y_orig (original label), cls_am (outcome class 0-3) and prev_am (class of the previous consecutive eligible origin, NULL if none)."""
    key = int(round(drop * 100))
    out = es.outcome_table(panel_path, any_path, drops=(drop,))
    lab = out[["provider_id", "month", f"cls{key}", f"prev{key}"]].rename(columns={f"cls{key}": "cls_am", f"prev{key}": "prev_am"})
    lab["cls_am"] = lab["cls_am"].astype("int8")
    lab["prev_am"] = lab["prev_am"].astype("Int8")
    lab["month"] = pd.to_datetime(lab.month).astype("datetime64[ns]")
    n_model = int(_run(f"SELECT COUNT(*) AS n FROM read_parquet('{model_path}')").n.iloc[0])
    for path, cond, ysql in ((out_clean, "l.cls_am IN (0, 1)", "CAST(l.cls_am = 1 AS INTEGER)"), (out_excl, "l.cls_am IN (2, 3)", "0")):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        _run(f"""COPY (SELECT m.* REPLACE ({ysql} AS y), m.y AS y_orig, l.cls_am, l.prev_am
                       FROM read_parquet('{model_path}') m JOIN lab l ON m.provider_id = l.provider_id AND CAST(m.month AS DATE) = CAST(l.month AS DATE)
                       WHERE {cond}) TO '{path}' (FORMAT PARQUET)""", {"lab": lab})
        log(f"written {Path(path).name}")
    # diagnostics
    q = lambda p: _run(f"SELECT split, CAST(month AS DATE) AS month, cls_am, y_orig, COUNT(*) AS n FROM read_parquet('{p}') WHERE split IN ('train', 'val', 'test') GROUP BY ALL")
    d = pd.concat([q(out_clean), q(out_excl)], ignore_index=True)
    d["month"] = pd.to_datetime(d.month)
    rows = []
    for s in SPLITS:
        g = d[d.split == s]
        c = {k: int(g[g.cls_am == k].n.sum()) for k in (0, 1, 2, 3)}
        rows.append({"split": s, "clean rows (class 0 + 1)": c[0] + c[1], "positives (class 1)": c[1], "prevalence (clean rows)": c[1] / (c[0] + c[1]),
                     "excluded class 2 (intermittent)": c[2], "excluded class 3 (complete stop)": c[3],
                     "prevalence, excluded rows counted as negatives": c[1] / sum(c.values()), "prevalence, original label (classes 1+2+3)": (c[1] + c[2] + c[3]) / sum(c.values())})
    tot = pd.DataFrame(rows)
    d["kind"] = np.where(d.cls_am == 1, "pos", np.where(d.cls_am == 0, "neg", "excl"))
    g = d.pivot_table(index=["split", "month"], columns="kind", values="n", aggfunc="sum", fill_value=0).reset_index()
    for k in ("pos", "neg", "excl"):
        if k not in g:
            g[k] = 0
    g["rows (clean)"] = g["pos"] + g["neg"]
    g = g.rename(columns={"pos": "positives (class 1)", "excl": "excluded rows"}).drop(columns="neg")
    g["prevalence (clean rows)"] = g["positives (class 1)"] / g["rows (clean)"]
    g["prevalence, excluded as negatives"] = g["positives (class 1)"] / (g["rows (clean)"] + g["excluded rows"])
    g["prevalence, original label"] = (g["positives (class 1)"] + g["excluded rows"]) / (g["rows (clean)"] + g["excluded rows"])
    g = g.sort_values("month").reset_index(drop=True)
    n_clean = int(_run(f"SELECT COUNT(*) AS n FROM read_parquet('{out_clean}')").n.iloc[0])
    n_excl = int(_run(f"SELECT COUNT(*) AS n FROM read_parquet('{out_excl}')").n.iloc[0])
    info = {"model table rows": n_model, "clean rows (all splits)": n_clean, "excluded rows (all splits)": n_excl, "rows without an outcome class (dropped)": n_model - n_clean - n_excl}
    return tot, g, info


def plot_prevalence_months(g, path):
    fig, ax = plt.subplots(figsize=(11, 4.2))
    cols = {"train": "#e8eef7", "val": "#fdf1d9", "test": "#e3f2e6"}
    for s in SPLITS:
        d = g[g.split == s]
        ax.axvspan(d.month.min(), d.month.max(), color=cols[s], alpha=0.9, lw=0, label=f"{s}")
    gg = g.sort_values("month")
    ax.plot(gg.month, gg["prevalence, original label"] * 100, color=C["grey"], marker=".", label="original label (classes 1+2+3)")
    ax.plot(gg.month, gg["prevalence, excluded as negatives"] * 100, color=C["orange"], marker=".", label="all-months label, excluded rows counted as negatives")
    ax.plot(gg.month, gg["prevalence (clean rows)"] * 100, color=C["blue"], marker=".", label="all-months label, clean rows (model table)")
    ax.set(ylabel="prevalence per origin month, % of rows", title="Prevalence by origin month (healthy-at-t rows, 5% sample; shading = split)")
    ax.legend(fontsize=7.5, ncol=2)
    fig.tight_layout()
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------------------------------------------------
# feature lists and the generic configuration ablation
# ---------------------------------------------------------------------------------------------------------------------
def feat_lists(families, drop=()):
    num, cat = fmap.run_features(list(families))
    return fmap.tree_lists([f for f in num if f not in drop], [f for f in cat if f not in drop])


REF_NAME = "ref (A + B + hist + group + code)"


def own_configs():
    """name -> (families, dropped feature names). A = history numerics + enrollment flags + type / state / month; B = extra own-history features; hist, group, code = own-history families."""
    ref = ["A", "B"] + list(fs.REF)
    cfg = {REF_NAME: (ref, ()), "ref - stop signals": (ref, STOP_SIGNALS), "ref - B extras": ([f for f in ref if f != "B"], ())}
    for f in fs.REF:
        cfg[f"ref - {f}"] = ([x for x in ref if x != f], ())
    cfg["A + B (no hist, group, code)"] = (["A", "B"], ())
    cfg["A only"] = (["A"], ())
    return cfg


def run_config_ablation(model_path, suffix, params_path, out_dir, configs, cmp_, seeds, n_boot, boot_seed, stem, log=print):
    out_dir.mkdir(parents=True, exist_ok=True)
    df, missing = fmap.load_table(model_path, suffix, log=log)
    ana = df[df.analysis].reset_index(drop=True)
    tr, va, te = fmap.splits(fmap.tree_frame(ana))
    lists = {n: feat_lists(*spec) for n, spec in configs.items()}
    un = list(dict.fromkeys(f for n, _ in lists.values() for f in n))
    uc = list(dict.fromkeys(f for _, c in lists.values() for f in c))
    D = fmap.Design(tr, un, uc)
    Xtr, Xva, Xte = (D.transform(d) for d in (tr, va, te))
    ytr, yva, yte = tr["y"].values, va["y"].values, te["y"].values
    pj = json.loads(Path(params_path).read_text())
    tp, ratio = {k: pj[k] for k in fs.TUNED_KEYS}, int(pj["tuning_ratio"])
    boot = imb.Bootstrap(te, n_boot, boot_seed)
    log(f"analysis rows {len(ana):,} (train {len(tr):,} / val {len(va):,} / test {len(te):,}); positives {int(ytr.sum())} / {int(yva.sum())} / {int(yte.sum())}; {len(configs)} configurations x {len(seeds)} seeds")
    S, rows = {}, []
    for name, (n, c) in lists.items():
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
    AP, LIFT, PR, PRV = {}, {}, {}, {}
    for name in lists:
        pv = np.mean([S[(name, sd)][0] for sd in seeds], axis=0)
        pt = np.mean([S[(name, sd)][1] for sd in seeds], axis=0)
        AP[name], LIFT[name] = fs._arrays(boot, yte, pt)
        PR[name], PRV[name] = average_precision_score(yte, pt), average_precision_score(yva, pv)
    out = []
    for name in lists:
        r = runs[runs.configuration == name]
        row = {"configuration": name, "n_features": int(r.n_features.iloc[0]), "val PR-AUC (seed-averaged)": PRV[name], "test PR-AUC (seed-averaged)": PR[name],
               "sd over seeds (test, single fit)": r.test_PR_AUC.std(ddof=1)}
        if name in cmp_:
            ref = cmp_[name]
            lo, hi = fs._ci(AP[name] - AP[ref])
            llo, lhi = fs._ci(LIFT[name] - LIFT[ref])
            row.update({"compared with": ref, "d val PR-AUC": PRV[name] - PRV[ref], "d test PR-AUC": PR[name] - PR[ref], "d PR-AUC 95% CI": f"[{lo:+.4f}, {hi:+.4f}]",
                        "d lift@10% 95% CI": f"[{llo:+.2f}, {lhi:+.2f}]", "verdict (test PR-AUC)": fs._verdict(lo, hi)})
        out.append(row)
    summ = pd.DataFrame(out)
    runs.to_csv(out_dir / f"{stem}_runs.csv", index=False)
    summ.to_csv(out_dir / f"{stem}_summary.csv", index=False)
    return runs, summ


def importance_compare(new_csv, old_csv, top=15):
    new = pd.read_csv(new_csv)
    old = pd.read_csv(old_csv) if Path(old_csv).exists() else None
    new["rank_perm_new"] = new.perm_drop_PR_AUC_val.rank(ascending=False, method="min").astype(int)
    new = new.rename(columns={"perm_drop_PR_AUC_val": "perm_drop_new", "shap_mean_abs": "shap_new", "shap_rank": "shap_rank_new"})[["feature", "perm_drop_new", "rank_perm_new", "shap_new", "shap_rank_new"]]
    if old is None:
        return new.sort_values("rank_perm_new").head(top)
    old["rank_perm_old"] = old.perm_drop_PR_AUC_val.rank(ascending=False, method="min").astype(int)
    old = old.rename(columns={"perm_drop_PR_AUC_val": "perm_drop_old", "shap_mean_abs": "shap_old", "shap_rank": "shap_rank_old"})[["feature", "perm_drop_old", "rank_perm_old", "shap_old", "shap_rank_old"]]
    m = new.merge(old, on="feature", how="outer")
    m["rank change (old - new; positive = more important now)"] = m.rank_perm_old - m.rank_perm_new
    top_feats = set(m.sort_values("rank_perm_new").head(top).feature) | set(m.sort_values("rank_perm_old").head(top).feature)
    return m[m.feature.isin(top_feats)].sort_values("rank_perm_new").reset_index(drop=True)


# ---------------------------------------------------------------------------------------------------------------------
# composite selection (validation only)
# ---------------------------------------------------------------------------------------------------------------------
def select_composite(ext_summ, own_summ, min_gain=MIN_GAIN):
    """Rule (validation PR-AUC only, seed-averaged): an external group is ADDED if 'ref + group' beats ref by more than min_gain; an own family / signal block is REMOVED if 'ref - X' beats ref by more than
    min_gain. Test numbers are in the table for information, never used."""
    rows, add_fams, drop_fams, drop_feats = [], [], [], []
    for g, fams in ag.GROUPS.items():
        r = ext_summ[ext_summ.configuration == f"ref + {g}"]
        if not len(r):
            continue
        d, dt = float(r["d val PR-AUC"].iloc[0]), float(r["d test PR-AUC"].iloc[0])
        rows.append({"component": g, "action tested": "add to ref", "d val PR-AUC": d, "d test PR-AUC (information only)": dt, "decision": "ADD" if d > min_gain else "do not add"})
        if d > min_gain:
            add_fams += fams
    for name in own_summ.configuration:
        if not name.startswith("ref - "):
            continue
        r = own_summ[own_summ.configuration == name].iloc[0]
        d, dt = float(r["d val PR-AUC"]), float(r["d test PR-AUC"])
        rows.append({"component": name[6:], "action tested": "remove from ref", "d val PR-AUC": d, "d test PR-AUC (information only)": dt, "decision": "REMOVE" if d > min_gain else "keep"})
        if d > min_gain:
            if name == "ref - stop signals":
                drop_feats += list(STOP_SIGNALS)
            elif name == "ref - B extras":
                drop_fams.append("B")
            else:
                drop_fams.append(name[6:])
    fams = [f for f in ["A", "B"] + list(fs.REF) if f not in drop_fams] + add_fams
    sel = {"families": fams, "drop": drop_feats, "min_gain": min_gain, "rule": "validation PR-AUC, seed-averaged, add-one / leave-one-out vs ref"}
    return sel, pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------------------------------
# composite run and evaluation
# ---------------------------------------------------------------------------------------------------------------------
def _extras(path, frame):
    """merge the label columns cls_am / prev_am (not part of fmap.load_table) onto a loaded frame."""
    x = _run(f"SELECT provider_id, CAST(month AS DATE) AS month, cls_am, prev_am FROM read_parquet('{path}')")
    x["month"] = pd.to_datetime(x.month)
    f = frame.copy()
    f["month"] = pd.to_datetime(f.month)
    f = f.merge(x, on=["provider_id", "month"], how="left")
    f["prev_am"] = pd.to_numeric(f.prev_am, errors="coerce").astype(float)
    return f


def _first(prev):
    return ~np.isin(np.asarray(prev, dtype=float), (1, 2, 3))      # previous consecutive eligible origin is class 0 (or there is none): clinician was not already in a decline episode


def _scope_rows(model, scope, y, p, boot):
    ap, lift = boot.stats(p)
    k = max(int(len(y) * 0.10), 1)
    top = y[np.argsort(-p, kind="mergesort")[:k]]
    prev = float(y.mean())
    a, l = imb.Bootstrap.ci(ap), imb.Bootstrap.ci(lift)
    pr = average_precision_score(y, p)
    return ({"model": model, "scope": scope, "rows": len(y), "positives": int(y.sum()), "prevalence": prev, "PR-AUC": pr, "PR-AUC lo": a[0], "PR-AUC hi": a[1], "PR-AUC / prevalence": pr / prev,
             "lift@10%": top.mean() / prev, "lift lo": l[0], "lift hi": l[1], "recall@10%": top.sum() / y.sum()}, ap, lift)


def run_composite(model_path, excl_path, suffix, params_path, results_csv, enet_csv, out_dir, score_dir, selection, seeds, n_boot, boot_seed, log=print):
    out_dir.mkdir(parents=True, exist_ok=True)
    score_dir.mkdir(parents=True, exist_ok=True)
    df, _ = fmap.load_table(model_path, suffix, log=log)
    dfx, _ = fmap.load_table(excl_path, suffix, log=log)
    ana = _extras(model_path, df[df.analysis].reset_index(drop=True))
    anx = _extras(excl_path, dfx[dfx.analysis].reset_index(drop=True))
    sets = {"ref": (["A", "B"] + list(fs.REF), ()), "composite": (selection["families"], tuple(selection["drop"])), "ref+ext5": (["A", "B"] + list(fs.REF) + list(fs.EXT5), ())}
    seen, uniq = {}, {}
    for n, (f, d) in sets.items():
        k = (tuple(f), tuple(d))
        if k in seen:
            log(f"set '{n}' is identical to '{seen[k]}': not fitted twice")
            continue
        seen[k] = n
        uniq[n] = (f, d)
    lists = {n: feat_lists(*spec) for n, spec in uniq.items()}
    un = list(dict.fromkeys(f for nn, _ in lists.values() for f in nn))
    uc = list(dict.fromkeys(f for _, c in lists.values() for f in c))
    tr, va, te = fmap.splits(fmap.tree_frame(ana))
    xva, xte = (fmap.tree_frame(anx[anx.split == s]) for s in ("val", "test"))
    D = fmap.Design(tr, un, uc)
    Xtr, Xva, Xte, Xxv, Xxt = (D.transform(d) for d in (tr, va, te, xva, xte))
    ytr, yva, yte = tr["y"].values, va["y"].values, te["y"].values
    neg_pos = (ytr == 0).sum() / ytr.sum()
    pj = json.loads(Path(params_path).read_text())
    tp, tratio = {k: pj[k] for k in fs.TUNED_KEYS}, int(pj["tuning_ratio"])
    variants = fr.best_variants(results_csv)
    enet = pd.read_csv(enet_csv).sort_values("val_PR_AUC", ascending=False).iloc[0]
    info = pd.DataFrame({"clean rows": [len(tr), len(va), len(te)], "positives": [int(ytr.sum()), int(yva.sum()), int(yte.sum())], "prevalence": [ytr.mean(), yva.mean(), yte.mean()],
                         "excluded rows (class 2 / 3)": [np.nan, len(xva), len(xte)]}, index=["train", "val", "test"])
    log(f"analysis rows: clean {len(ana):,}, excluded {len(anx):,}; sets {list(uniq)}; seeds {seeds}; variants {variants}; neg/pos {neg_pos:.1f}")

    BASES = fr.BASES
    seed_rows, sc = [], {}                                   # sc[(set, base)] = dict of seed-averaged arrays {val, test, xval, xtest}
    for sname, (nn, cc) in lists.items():
        J = D.cols(nn + cc)
        per = {b: [] for b in BASES}
        for sd in seeds:
            t0 = time.time()

            def tree(base, family, params, spw, ratio):
                idx = imb.undersample(ytr, ratio, sd) if ratio else np.arange(len(ytr))
                m = imb.fit_tree(family, params, Xtr[np.ix_(idx, J)], ytr[idx], Xva[:, J], yva, spw, sd)
                per[base].append({"val": imb.predict(m, Xva[:, J]), "test": imb.predict(m, Xte[:, J]), "xval": imb.predict(m, Xxv[:, J]), "xtest": imb.predict(m, Xxt[:, J])})
                seed_rows.append({"set": sname, "model": base, "seed": sd, "trees": int(m.n_used_), "val PR-AUC": average_precision_score(yva, per[base][-1]["val"]),
                                  "test PR-AUC": average_precision_score(yte, per[base][-1]["test"])})
            spw, ratio = fr.variant_cfg(variants["xgboost"], neg_pos)
            tree("xgboost", "xgboost", {}, spw, ratio)
            tree("tuned xgboost", "xgboost", tp, 1.0, tratio)
            spw, ratio = fr.variant_cfg(variants["lightgbm"], neg_pos)
            tree("lightgbm", "lightgbm", {}, spw, ratio)
            rf = ext._fit_rf(Xtr[:, J], ytr, 10, sd)
            per["random forest"].append({k: rf.predict_proba(X[:, J])[:, 1] for k, X in (("val", Xva), ("test", Xte), ("xval", Xxv), ("xtest", Xxt))})
            seed_rows.append({"set": sname, "model": "random forest", "seed": sd, "trees": 300, "val PR-AUC": average_precision_score(yva, per["random forest"][-1]["val"]),
                              "test PR-AUC": average_precision_score(yte, per["random forest"][-1]["test"])})
            if sd == seeds[0]:                              # the elastic net is (near) deterministic: one fit per set
                num_raw, cat_raw = _raw_lists(uniq[sname])
                cols = num_raw + cat_raw
                prep = imb.enet_prep(num_raw, cat_raw)
                me = imb.fit_enet(prep.fit_transform(tr[cols]), ytr, float(enet.C), float(enet.l1_ratio), 300, sd)
                per["elastic net"].append({"val": me.predict_proba(prep.transform(va[cols]))[:, 1], "test": me.predict_proba(prep.transform(te[cols]))[:, 1],
                                           "xval": me.predict_proba(prep.transform(xva[cols]))[:, 1], "xtest": me.predict_proba(prep.transform(xte[cols]))[:, 1]})
                seed_rows.append({"set": sname, "model": "elastic net", "seed": sd, "trees": np.nan, "val PR-AUC": average_precision_score(yva, per["elastic net"][-1]["val"]),
                                  "test PR-AUC": average_precision_score(yte, per["elastic net"][-1]["test"])})
            log(f"[{sname}] seed {sd} done ({time.time() - t0:.0f}s)")
        for b in BASES:
            sc[(sname, b)] = {k: np.mean([r[k] for r in per[b]], axis=0) for k in ("val", "test", "xval", "xtest")}
        clip = lambda p: logit(np.clip(p, 1e-6, 1 - 1e-6))
        sc[(sname, "voting mean-logit")] = {k: expit(np.mean([clip(sc[(sname, b)][k]) for b in BASES], axis=0)) for k in ("val", "test", "xval", "xtest")}
    names = list(sc)

    # evaluation populations (test): clean rows, and clean + excluded rows
    meta_c = te[["provider_id", "cls_am", "prev_am"]].reset_index(drop=True)
    meta_x = xte[["provider_id", "cls_am", "prev_am"]].reset_index(drop=True)
    pool = pd.concat([meta_c, meta_x], ignore_index=True)
    ypool0 = np.concatenate([yte, np.zeros(len(meta_x), int)])
    ypool1 = np.concatenate([yte, np.ones(len(meta_x), int)])
    fc, fp = _first(meta_c.prev_am), _first(pool.prev_am)
    scopes = {"clean rows (headline)": (yte, None, meta_c), "clean rows, first-origin": (yte[fc], fc, meta_c[fc].reset_index(drop=True)),
              "stops and pauses counted as negatives": (ypool0, None, pool), "stops and pauses counted as negatives, first-origin": (ypool0[fp], fp, pool[fp].reset_index(drop=True)),
              "stops and pauses counted as positives": (ypool1, None, pool)}
    boots = {s: imb.Bootstrap(pd.DataFrame({"provider_id": m.provider_id.values, "y": y}), n_boot, boot_seed) for s, (y, _, m) in scopes.items()}
    rows, AP, LIFT, PR = [], {}, {}, {}
    comp_rows, cal_rows = [], []
    for (sname, b) in names:
        s = sc[(sname, b)]
        model = f"[{sname}] {b}"
        for scope, (y, mask, _) in scopes.items():
            p = s["test"] if "clean" in scope and "stops" not in scope else np.concatenate([s["test"], s["xtest"]])
            if mask is not None:
                p = p[mask]
            r, ap, lift = _scope_rows(model, scope, y, p, boots[scope])
            rows.append(r)
            AP[(model, scope)], LIFT[(model, scope)], PR[(model, scope)] = ap, lift, r["PR-AUC"]
        met = imb.metrics(te, s["test"])
        rows[-5].update({"ROC-AUC": met["ROC_AUC"], "Brier": met["Brier"], "vol_recall@10%": met["vol_recall@10%"], "val PR-AUC": average_precision_score(yva, s["val"])})
        # alert composition: top 10% of the pooled test population by outcome class
        p = np.concatenate([s["test"], s["xtest"]])
        top = np.argsort(-p, kind="mergesort")[:int(len(p) * 0.10)]
        cls = pool.cls_am.values
        for k, nm in ((0, "class 0 no decline"), (1, "class 1 decline, continued service (positive)"), (2, "class 2 intermittent decline"), (3, "class 3 complete stop")):
            comp_rows.append({"model": model, "outcome class": nm, "rows in test pool": int((cls == k).sum()), "in top 10% alerts": int((cls[top] == k).sum()),
                              "share of alerts": float((cls[top] == k).mean()), "share of the class captured": float((cls[top] == k).sum() / max((cls == k).sum(), 1))})
        # calibration under the prevalence shift (isotonic fitted on validation, then oracle prior shift to the test prevalence)
        iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(s["val"], yva)
        cal = iso.predict(s["test"])
        pv_, pt_ = float(yva.mean()), float(yte.mean())
        shifted = expit(logit(np.clip(cal, 1e-6, 1 - 1e-6)) + logit(pt_) - logit(pv_))
        bs = lambda q: float(np.mean((np.clip(q, 0, 1) - yte) ** 2))
        cal_rows.append({"model": model, "val prevalence": pv_, "test prevalence": pt_, "mean score, raw (test)": float(s["test"].mean()), "mean score, isotonic on val (test)": float(cal.mean()),
                         "mean score, + oracle prior shift (test)": float(shifted.mean()), "Brier raw": bs(s["test"]), "Brier isotonic": bs(cal), "Brier isotonic + prior shift": bs(shifted),
                         "Brier of the constant val prevalence": bs(np.full(len(yte), pv_))})
        pd.concat([va[["provider_id", "month"]].assign(split="val", score=s["val"]), te[["provider_id", "month"]].assign(split="test", score=s["test"]),
                   xva[["provider_id", "month"]].assign(split="val_excluded", score=s["xval"]), xte[["provider_id", "month"]].assign(split="test_excluded", score=s["xtest"])]).to_parquet(
            score_dir / f"{model.replace('/', '-')}.parquet", index=False)
        log(f"evaluated {model}")
    summ = pd.DataFrame(rows)
    comp, cal_t = pd.DataFrame(comp_rows), pd.DataFrame(cal_rows)
    seed_t = pd.DataFrame(seed_rows)

    pairs = [("[composite] voting mean-logit", "[ref] voting mean-logit", "composite vs ref, voting"), ("[composite] tuned xgboost", "[ref] tuned xgboost", "composite vs ref, tuned XGBoost"),
             ("[ref+ext5] voting mean-logit", "[ref] voting mean-logit", "all external data vs ref, voting"), ("[ref] voting mean-logit", "[ref] tuned xgboost", "voting vs tuned XGBoost, ref"),
             ("[composite] voting mean-logit", "[composite] tuned xgboost", "voting vs tuned XGBoost, composite"), ("[composite] voting mean-logit", "[ref] tuned xgboost", "composite voting vs ref tuned XGBoost")]
    g = []
    for a, b, label in pairs:
        if (a, "clean rows (headline)") not in AP or (b, "clean rows (headline)") not in AP:
            continue
        for scope in ("clean rows (headline)", "clean rows, first-origin", "stops and pauses counted as negatives"):
            da, dl = AP[(a, scope)] - AP[(b, scope)], LIFT[(a, scope)] - LIFT[(b, scope)]
            (lo, hi), (llo, lhi) = fs._ci(da), fs._ci(dl)
            g.append({"comparison": label, "scope": scope, "model": a, "vs": b, "d PR-AUC": PR[(a, scope)] - PR[(b, scope)], "d PR-AUC 95% CI": f"[{lo:+.4f}, {hi:+.4f}]",
                      "d lift@10% 95% CI": f"[{llo:+.2f}, {lhi:+.2f}]", "verdict": fs._verdict(lo, hi)})
    gains = pd.DataFrame(g)
    for name, t in (("final_models", summ), ("final_alert_composition", comp), ("final_calibration", cal_t), ("final_seed_fits", seed_t), ("final_gains", gains), ("final_rows", info)):
        t.to_csv(out_dir / f"{name}.csv", index=name == "final_rows")
    (out_dir / "composite_selection.json").write_text(json.dumps(selection, indent=1))
    return summ, comp, cal_t, seed_t, gains, info


def _raw_lists(spec):
    """numeric / categorical column names (before the month_of_year -> month_num conversion) of a (families, dropped features) set, for the elastic-net preprocessing of notebook 10."""
    fams, drop = spec
    num, cat = fmap.run_features(list(fams))
    return [f for f in num if f not in drop], [f for f in cat if f not in drop]


# ---------------------------------------------------------------------------------------------------------------------
# summaries
# ---------------------------------------------------------------------------------------------------------------------
def compact_results(res):
    """one row per model of the pipeline's results.csv: validation and test PR-AUC / lift, intervals and PR-AUC relative to the prevalence of the split."""
    v, t = (res[res.split == s].drop_duplicates("model").set_index("model") for s in ("val", "test"))
    out = pd.DataFrame({"step": t.step, "val PR-AUC": v.PR_AUC, "val lift@10%": v["lift@10%"], "test PR-AUC": t.PR_AUC,
                        "test PR-AUC CI": t.apply(lambda r: f"[{r.PR_AUC_ci_low:.4f}, {r.PR_AUC_ci_high:.4f}]", axis=1), "test lift@10%": t["lift@10%"],
                        "test lift CI": t.apply(lambda r: f"[{r['lift@10%_ci_low']:.2f}, {r['lift@10%_ci_high']:.2f}]", axis=1), "test PR-AUC / prevalence": t.PR_AUC / t.prevalence})
    return out.sort_values("step", kind="stable").reset_index()
