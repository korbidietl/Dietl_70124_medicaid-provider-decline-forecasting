"""Uniform evaluation of every catalogued feature (notebook 17 -> reports/feature_map/).

Protocol (identical for every feature; parameters are set in notebook 17):
- rows: onset model table of the chosen sample; train / val / test = chronological split of notebook 01 (embargo rows dropped).
  "Analysis rows" = rows with a valid NPPES record and a county (nppes_ok AND county_ok): the row filters of the external families,
  so every model and every ablation sees exactly the same rows. Family `dac` (45-49% coverage) is evaluated on analysis rows AND dac_ok.
- coverage: share non-missing over train+val+test rows of the (unfiltered) model table.
- univariate signal: feature alone -> 20 train-quantile bins (+ a missing bin; categories as their own bins) -> smoothed train decline
  rate per bin = score; PR-AUC and lift@10% of that score on test (and val), compared with the prevalence of the same rows.
- full model: XGBoost (default hyperparameters, early stopping on val) on B + all external families except dac; missing values
  handled natively by XGBoost, categories one-hot.
- permutation importance: drop in test PR-AUC (and lift@10%) when the feature's column(s) are permuted, N_PERM repetitions, 95% CI
  = mean +/- t(0.975, N_PERM-1) * sd / sqrt(N_PERM) (covers permutation noise only, not sampling noise).
- SHAP: XGBoost TreeSHAP (pred_contribs) on a random test subsample; one-hot columns of a category summed before |.|; mean |SHAP| and rank.
- group ablation: each family added to B (external) or B added to A, logistic (notebook 02 preprocessing, C chosen once on val for B)
  and XGBoost; test PR-AUC / lift@10% with paired provider-cluster bootstrap CIs of the difference vs the reference run.
"""
import time
import zlib

import duckdb
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from src.feature_catalog import BEST_FAMILIES, CATALOG
from src.modeling import BIN, CAT, EXTERNAL, NUM_A, NUM_B
from src.paths import PROCESSED

MODEL_FAMILIES = ["nppes", "peer", "context", "comp", "hist", "group", "code", "county", "ctx", "price", "sprice"]   # full model (dac separate)
SEPARATE_ROWS = {"dac": "dac_ok"}                    # families evaluated on analysis rows AND their own ok rows
ANALYSIS_FILTER = ["nppes_ok", "county_ok"]
CONTEXT_REMOVED = ["mc_comp_enrolled", "mc_comp_chg_3m", "mc_comp_chg_12m", "mc_pccm_chg_3m", "mc_mltss_chg_3m", "mc_dq_comp",
                   "dq_share_flag", "dq_share_claims_jump", "dq_share_paid_jump"]
DIAG_FROM_MODEL = ["revoked_in_horizon", "covid_window"]
XGB_PARAMS = dict(n_estimators=1000, learning_rate=0.05, max_depth=4, min_child_weight=5, subsample=0.8, colsample_bytree=0.8,
                  eval_metric="aucpr", early_stopping_rounds=30, tree_method="hist", n_jobs=-1)


# ---------------------------------------------------------------------------------------------------------------------
# feature lists
# ---------------------------------------------------------------------------------------------------------------------
def family_features():
    """family -> (num, cat). A holds NUM_A + BIN (numeric) and CAT; B holds NUM_B."""
    fam = {"A": (NUM_A + BIN, list(CAT)), "B": (list(NUM_B), [])}
    for name, spec in EXTERNAL.items():
        fam[name] = (list(spec["num"]), list(spec["cat"]))
    return fam


def run_features(families):
    num, cat = [], []
    fam = family_features()
    for f in families:
        num += fam[f][0]
        cat += fam[f][1]
    return num, cat


# ---------------------------------------------------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------------------------------------------------
def load_table(model_path, suffix, log=print):
    """All catalogued feature columns + ok flags, unfiltered (left joins), train/val/test rows only."""
    con = duckdb.connect()
    model_cols = set(con.execute(f"DESCRIBE SELECT * FROM read_parquet('{model_path}')").df().column_name)
    sel = ["m.provider_id", "m.month", "m.split", "m.y", "m.ratio_fut_base"]
    sel += [f"m.{c}" for c in NUM_A + NUM_B + BIN + CAT]
    sel += [f"m.{c}" for c in DIAG_FROM_MODEL if c in model_cols]
    joins, missing_families = [], []
    for i, (name, spec) in enumerate(EXTERNAL.items()):
        a = f"f{i}"
        sfx = suffix if spec.get("suffix", True) else ""
        path = PROCESSED / f"{spec.get('file', 'features_' + name)}{sfx}.parquet"
        if not path.exists():
            missing_families.append(name)
            log(f"WARNING: {path.name} missing -> family '{name}' gets n/a")
            continue
        fcols = set(con.execute(f"DESCRIBE SELECT * FROM read_parquet('{path}')").df().column_name)
        on = spec.get("on", "m.provider_id = {f}.provider_id").replace("{f}", a)
        if "main_state" not in model_cols:
            on = on.replace("COALESCE(m.main_state, m.state)", "m.state")
        joins.append(f"LEFT JOIN read_parquet('{path}') {a} ON {on}")
        derived = {c: e.replace("{f}", a) for c, e in spec.get("derived", {}).items()}
        for c in spec["num"] + spec["cat"]:
            sel.append(f"{derived[c]} AS {c}" if c in derived else (f"{a}.{c}" if c in fcols else f"NULL AS {c}"))
        if spec.get("ok"):
            sel.append(f"COALESCE({a}.{spec['ok']}, FALSE) AS {spec['ok']}")
        if name == "context":
            sel += [f"{a}.{c}" if c in fcols else f"NULL AS {c}" for c in CONTEXT_REMOVED]
    sql = f"SELECT {', '.join(sel)} FROM read_parquet('{model_path}') m {' '.join(joins)} WHERE m.split IN ('train', 'val', 'test')"
    df = con.execute(sql).df()
    for ok in ["nppes_ok", "county_ok", "dac_ok"]:
        if ok not in df:
            df[ok] = False
    fam = family_features()
    cats = [c for f in fam.values() for c in f[1]] + ["mc_dq_comp"]
    for c in df.columns:
        if df[c].dtype == bool:
            df[c] = df[c].astype("int8")
    nums = [c for f in fam.values() for c in f[0]] + [c for c in CONTEXT_REMOVED if c != "mc_dq_comp"] + DIAG_FROM_MODEL
    for c in nums:
        if c in df:
            df[c] = pd.to_numeric(df[c], errors="coerce").astype("float32")      # DuckDB HUGEINT / DECIMAL / NULL columns -> float
    cats = [c for c in cats if c in df]
    raw_missing = pd.DataFrame({c + "__raw_missing": df[c].isna() for c in cats}, index=df.index)
    df = pd.concat([df, raw_missing], axis=1)          # one concat instead of many inserts (avoids pandas fragmentation warnings)
    for c in cats:
        df[c] = df[c].astype("string").fillna("missing").astype(str)
    df["analysis"] = df[ANALYSIS_FILTER].all(axis=1)
    return df, missing_families


# ---------------------------------------------------------------------------------------------------------------------
# metrics helpers
# ---------------------------------------------------------------------------------------------------------------------
def lift_at(y, score, k=0.10, rng=None):
    """precision in the top k (random tie-break) / prevalence."""
    y = np.asarray(y)
    tb = (rng or np.random.default_rng(0)).random(len(y))
    order = np.lexsort((tb, -np.asarray(score, dtype=float)))
    n = int(len(y) * k)
    return y[order][:n].mean() / y.mean()


def univariate(tr_x, tr_y, ev_x, ev_y, is_cat, n_bins=20, m=50, seed=0):
    """Binned target-rate score fitted on train, evaluated on ev. Returns PR-AUC, lift@10%, prevalence."""
    p = tr_y.mean()
    if is_cat:
        k_tr, k_ev = pd.Series(tr_x).astype(str).values, pd.Series(ev_x).astype(str).values
    else:
        tr_x, ev_x = np.asarray(tr_x, dtype=float), np.asarray(ev_x, dtype=float)
        fin = tr_x[~np.isnan(tr_x)]
        if len(fin) == 0:
            return np.nan, np.nan, ev_y.mean()
        edges = np.unique(np.quantile(fin, np.linspace(0, 1, n_bins + 1)[1:-1]))
        k_tr = np.where(np.isnan(tr_x), -1, np.searchsorted(edges, tr_x, side="right"))
        k_ev = np.where(np.isnan(ev_x), -1, np.searchsorted(edges, ev_x, side="right"))
    t = pd.DataFrame({"k": k_tr, "y": tr_y}).groupby("k")["y"].agg(["sum", "count"])
    rate = (t["sum"] + m * p) / (t["count"] + m)
    score = pd.Series(k_ev).map(rate).fillna(p).values
    return average_precision_score(ev_y, score), lift_at(ev_y, score, rng=np.random.default_rng(seed)), ev_y.mean()


class Design:
    """Numeric columns as is (NaN kept for XGBoost), categories one-hot with train levels. idx: feature -> matrix columns."""

    def __init__(self, train, num, cat):
        self.num, self.cat = num, cat
        self.levels = {c: sorted(train[c].unique()) for c in cat}
        self.idx, j = {}, 0
        for c in num:
            self.idx[c] = [j]
            j += 1
        for c in cat:
            self.idx[c] = list(range(j, j + len(self.levels[c])))
            j += len(self.levels[c])
        self.width = j

    def transform(self, d):
        X = np.zeros((len(d), self.width), dtype=np.float32)
        X[:, :len(self.num)] = d[self.num].to_numpy(dtype=np.float32, na_value=np.nan)
        for c in self.cat:
            codes = pd.Categorical(d[c], categories=self.levels[c]).codes.astype(np.int64)   # codes are int8 for < 128 levels -> offset overflows
            rows = np.flatnonzero(codes >= 0)
            X[rows, self.idx[c][0] + codes[rows]] = 1.0
        return X

    def cols(self, features):
        return [j for f in features for j in self.idx[f]]


def tree_frame(d):
    """month_of_year numeric for trees."""
    return d.assign(month_num=pd.to_numeric(d["month_of_year"], errors="coerce"))


def tree_lists(num, cat):
    return num + (["month_num"] if "month_of_year" in cat else []), [c for c in cat if c != "month_of_year"]


def fit_xgb(Xtr, ytr, Xva, yva, seed):
    from xgboost import XGBClassifier
    m = XGBClassifier(random_state=seed, **XGB_PARAMS)
    m.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False)
    return m


def xgb_predict(m, X):
    return m.get_booster().inplace_predict(X, iteration_range=(0, m.best_iteration + 1))


def signed_log(x):
    return np.sign(x) * np.log1p(np.abs(x))


def fit_logit(train, num, cat, C):
    prep = ColumnTransformer([
        ("num", make_pipeline(FunctionTransformer(signed_log, feature_names_out="one-to-one"),
                              SimpleImputer(strategy="median", add_indicator=True), StandardScaler()), num),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat)])
    return make_pipeline(prep, LogisticRegression(C=C, max_iter=2000)).fit(train[num + cat], train["y"])


# ---------------------------------------------------------------------------------------------------------------------
# permutation importance + SHAP on one fitted XGBoost model
# ---------------------------------------------------------------------------------------------------------------------
def permutation(model, X, y, groups, n_perm, seed):
    """groups: name -> list of matrix columns (one feature or a whole group, permuted jointly with one row permutation)."""
    base_p = xgb_predict(model, X)
    base_ap, base_lift = average_precision_score(y, base_p), lift_at(y, base_p)
    tcrit = stats.t.ppf(0.975, n_perm - 1) if n_perm > 1 else np.nan
    rows = []
    for name, J in groups.items():
        rng = np.random.default_rng([seed, zlib.crc32(name.encode())])     # own stream per feature -> any row can be recomputed alone
        saved = X[:, J].copy()
        d_ap, d_lift = [], []
        for _ in range(n_perm):
            X[:, J] = saved[rng.permutation(len(y))]
            p = xgb_predict(model, X)
            d_ap.append(base_ap - average_precision_score(y, p))
            d_lift.append(base_lift - lift_at(y, p))
        X[:, J] = saved
        mu, sd = np.mean(d_ap), np.std(d_ap, ddof=1) if n_perm > 1 else np.nan
        rows.append({"name": name, "perm_drop_prauc": mu, "perm_ci_low": mu - tcrit * sd / np.sqrt(n_perm),
                     "perm_ci_high": mu + tcrit * sd / np.sqrt(n_perm), "perm_drop_lift10": np.mean(d_lift)})
    return pd.DataFrame(rows), base_ap, base_lift


def shap_mean_abs(model, X, design, features, n_rows, seed):
    import xgboost as xgb
    rng = np.random.default_rng(seed)
    sub = X[rng.choice(len(X), min(n_rows, len(X)), replace=False)]
    contrib = model.get_booster().predict(xgb.DMatrix(sub, missing=np.nan), pred_contribs=True,
                                          iteration_range=(0, model.best_iteration + 1))
    out = {f: np.abs(contrib[:, design.idx[f]].sum(axis=1)).mean() for f in features}
    s = pd.Series(out, name="shap_mean_abs")
    return s.to_frame().assign(shap_rank=s.rank(ascending=False, method="min").astype(int))


# ---------------------------------------------------------------------------------------------------------------------
# bootstrap for the ablation
# ---------------------------------------------------------------------------------------------------------------------
def bootstrap(test, scores, pairs, n_boot, seed):
    """scores: run -> test score; pairs: (run, reference). Paired provider-cluster bootstrap of PR-AUC / lift@10% and their differences."""
    rng = np.random.default_rng(seed)
    y = test["y"].values
    groups = test.reset_index(drop=True).groupby("provider_id").indices
    ids = np.array(list(groups))
    res = {r: {"ap": [], "lift": []} for r in scores}
    for _ in range(n_boot):
        idx = np.concatenate([groups[i] for i in rng.choice(ids, len(ids))])
        for r, s in scores.items():
            res[r]["ap"].append(average_precision_score(y[idx], s[idx]))
            res[r]["lift"].append(lift_at(y[idx], s[idx], rng=rng))
    ci = lambda v: np.percentile(v, [2.5, 97.5])
    single = {r: {"ap_ci": ci(v["ap"]), "lift_ci": ci(v["lift"])} for r, v in res.items()}
    diff = {}
    for r, ref in pairs:
        da = np.array(res[r]["ap"]) - np.array(res[ref]["ap"])
        dl = np.array(res[r]["lift"]) - np.array(res[ref]["lift"])
        diff[(r, ref)] = {"d_ap_ci": ci(da), "d_lift_ci": ci(dl)}
    return single, diff


# ---------------------------------------------------------------------------------------------------------------------
# catalog checks
# ---------------------------------------------------------------------------------------------------------------------
def check_catalog():
    """Every feature in the registry (src/modeling.py) must be in the catalog with the right family, and names must be unique."""
    cat = pd.DataFrame(CATALOG)
    dup = cat.feature_name[cat.feature_name.duplicated()].tolist()
    reg = {c: f for f, (n, k) in family_features().items() for c in n + k}
    missing = sorted(set(reg) - set(cat.feature_name))
    wrong = sorted(c for c, f in reg.items() if c in set(cat.feature_name) and cat.set_index("feature_name").family[c] != f)
    in_registry = cat.feature_name.isin(reg)
    return {"catalog_rows": len(cat), "registry_features": len(reg), "catalog_rows_in_registry": int(in_registry.sum()),
            "catalog_rows_not_in_registry (removed / diagnostics / old unit)": int((~in_registry).sum()),
            "duplicates": dup, "registry_features_missing_in_catalog": missing, "family_mismatch": wrong}


def assign_status(fm):
    """Best-model features: Keep if the permutation CI (full model) lies above 0, else Keep (provisional).
    Other rows keep their catalog status; evidence_flag marks rows whose new evidence contradicts it."""
    best = fm.family.isin(BEST_FAMILIES)
    pos = fm["perm_ci_low"].astype(float) > 0
    fm.loc[best & pos, "status"] = "Keep"
    fm.loc[best & ~pos, "status"] = "Keep (provisional)"
    fm["evidence_flag"] = ""
    fm.loc[~best & pos & fm.family_gain_ci_low.astype(float).gt(0), "evidence_flag"] = "re-check: positive permutation CI and positive family ablation CI"
    fm.loc[best & ~pos, "evidence_flag"] = "no individual evidence (permutation CI includes 0)"
    return fm


class Timer:
    def __init__(self):
        self.t0 = time.time()

    def __call__(self, msg):
        print(f"[{(time.time() - self.t0) / 60:5.1f} min] {msg}")


# =====================================================================================================================
# Stages called by notebook 17 (kept here so that every number in reports/feature_map/ comes from saved code)
# =====================================================================================================================
NA_REASON = {
    "dac": "n/a: separate row set (dac_ok, 45-49% of rows) -> not in the full model; see Group ablation (dac rows)",
    "diagnostic": "n/a: leakage diagnostic, never a model input",
    "context_removed": "n/a: removed from the model registry (empty in test / no signal); univariate only",
    "comp_billing_unit": "n/a: billing-unit feature, no longer computed (unit = servicing NPI)",
}


def splits(frame):
    return tuple(frame[frame.split == s] for s in ("train", "val", "test"))


def univariate_rows(df, catalog, seed):
    """Stage 1: coverage (all train/val/test rows) + univariate signal (analysis rows; diagnostics on all rows; dac on its rows)."""
    out = []
    for r in catalog:
        f, fam, is_cat = r["feature_name"], r["family"], r["dtype"] == "cat"
        row = {"feature_name": f}
        if f not in df.columns:
            row["univ_note"] = ("n/a: diagnostic computed inside its notebook only, not stored in the model / feature files" if fam == "diagnostic"
                                else NA_REASON.get(fam, "n/a: column not available in the feature files"))
            out.append(row)
            continue
        miss = df[f + "__raw_missing"] if is_cat else df[f].isna()
        row["coverage"] = 1 - miss.mean()
        row["coverage_test"] = 1 - miss[df.split == "test"].mean()
        if fam == "diagnostic":
            base, label = df, "all model rows"
        elif fam in SEPARATE_ROWS:
            base, label = df[df.analysis & df[SEPARATE_ROWS[fam]].astype(bool)], "analysis rows AND " + SEPARATE_ROWS[fam]
        else:
            base, label = df[df.analysis], "analysis rows"
        tr, va, te = splits(base)
        row["univ_rows"] = label
        notes = []
        for name, ev in (("test", te), ("val", va)):
            m_ev = ev[f + "__raw_missing"] if is_cat else ev[f].isna()
            if len(ev) == 0 or m_ev.all():
                notes.append(f"no values in {name}")
                continue
            ap, lift, prev = univariate(tr[f].values, tr["y"].values, ev[f].values, ev["y"].values, is_cat, seed=seed)
            row[f"univ_prauc_{name}"] = ap
            row[f"univ_prevalence_{name}"] = prev
            if name == "test":
                row["univ_lift10_test"] = lift
                row["univ_prauc_ratio_test"] = ap / prev
        row["univ_note"] = "; ".join(notes)
        out.append(row)
    return pd.DataFrame(out)


def full_model(ana, families, n_perm, shap_rows, seed, log=print):
    """Stage 2: XGBoost on B + families (analysis rows); permutation per feature and per group; SHAP."""
    cat = pd.DataFrame(CATALOG).set_index("feature_name")
    tr, va, te = splits(tree_frame(ana))
    tnum, tcat = tree_lists(*run_features(["A", "B"] + families))
    design = Design(tr, tnum, tcat)
    Xtr, Xva, Xte = (design.transform(d) for d in (tr, va, te))
    model = fit_xgb(Xtr, tr["y"].values, Xva, va["y"].values, seed)
    del Xtr, Xva
    log(f"full model: {len(tnum) + len(tcat)} features, {design.width} columns, {model.best_iteration + 1} trees")
    name = lambda c: "month_of_year" if c == "month_num" else c
    feats = tnum + tcat
    perm, base_ap, base_lift = permutation(model, Xte, te["y"].values, {name(c): design.idx[c] for c in feats}, n_perm, seed)
    log("permutation per feature done")
    groups, members = {}, {}
    for c in feats:
        for g in ("feature_group: " + cat.feature_group[name(c)], "family: " + cat.family[name(c)]):
            groups.setdefault(g, []).extend(design.idx[c])
            members.setdefault(g, []).append(name(c))
    gperm, _, _ = permutation(model, Xte, te["y"].values, groups, n_perm, seed)
    gperm["n_features"] = gperm.name.map(lambda g: len(members[g]))
    gperm["features"] = gperm.name.map(lambda g: ", ".join(members[g]))
    log("group permutation done")
    shap = shap_mean_abs(model, Xte, design, feats, shap_rows, seed)
    shap.index = [name(c) for c in shap.index]
    log("SHAP done")
    ctx = dict(model=model, design=design, Xte=Xte, y_te=te["y"].values, base_ap=base_ap, base_lift=base_lift,
               test_n=len(te), test_prev=te["y"].mean(), trees=model.best_iteration + 1, features=[name(c) for c in feats])
    return perm.rename(columns={"name": "feature_name"}), gperm.rename(columns={"name": "group"}), shap, ctx


def ablation(frame, runs, pairs, models, c_grid, n_boot, seed, rows_label, log=print):
    """Stage 3: fit every run (list of families) with each model on the same rows; test metrics + paired bootstrap vs reference."""
    from src.modeling import evaluate
    tr, va, te = splits(frame)
    scores, info = {"naive: recent decline (-trend_3_12)": -te["trend_3_12"].fillna(1).values}, {}
    order = list(family_features())
    if "xgboost" in models:
        trt, vat, tet = splits(tree_frame(frame))
        union = sorted({f for fams in runs.values() for f in fams}, key=order.index)
        D = Design(trt, *tree_lists(*run_features(union)))
        Xtr, Xva, Xte = (D.transform(d) for d in (trt, vat, tet))
        for r, fams in runs.items():
            n, c = tree_lists(*run_features(fams))
            J = D.cols(n + c)
            m = fit_xgb(Xtr[:, J], trt["y"].values, Xva[:, J], vat["y"].values, seed)
            scores[f"{r} | xgboost"] = xgb_predict(m, Xte[:, J])
            info[f"{r} | xgboost"] = f"{m.best_iteration + 1} trees"
            log(f"xgboost {r}")
        del Xtr, Xva, Xte
    if "logistic" in models:
        nB, cB = run_features(["A", "B"])
        val_ap = {C: average_precision_score(va["y"], fit_logit(tr, nB, cB, C).predict_proba(va[nB + cB])[:, 1]) for C in c_grid}
        C = max(val_ap, key=val_ap.get)
        log(f"logistic: C chosen on val for B = {C}")
        for r, fams in runs.items():
            n, c = run_features(fams)
            scores[f"{r} | logistic"] = fit_logit(tr, n, c, C).predict_proba(te[n + c])[:, 1]
            info[f"{r} | logistic"] = f"C={C}"
            log(f"logistic {r}")
    mpairs = [(f"{a} | {m}", f"{b} | {m}") for a, b in pairs for m in models]
    single, diff = bootstrap(te, scores, mpairs, n_boot, seed)
    ref = dict(mpairs)
    rows = []
    for k, s in scores.items():
        e = evaluate(te, s, k, "test")
        run, _, model = k.partition(" | ")
        row = {"rows": rows_label, "run": run, "model": model or "naive", "test_n": len(te), "prevalence": te["y"].mean(),
               "PR_AUC": e["PR_AUC"], "PR_AUC_ci": "[{:.4f}, {:.4f}]".format(*single[k]["ap_ci"]),
               "PR_AUC_over_prevalence": e["PR_AUC"] / te["y"].mean(), "lift@10%": e["lift@10%"],
               "lift@10%_ci": "[{:.2f}, {:.2f}]".format(*single[k]["lift_ci"]), "vol_recall@10%": e.get("vol_recall@10%"),
               "fit": info.get(k, ""), "reference": ref.get(k, "")}
        if k in ref:
            e0 = evaluate(te, scores[ref[k]], ref[k], "test")
            d = diff[(k, ref[k])]
            row.update(d_PR_AUC=e["PR_AUC"] - e0["PR_AUC"], d_PR_AUC_ci_low=d["d_ap_ci"][0], d_PR_AUC_ci_high=d["d_ap_ci"][1],
                       d_lift10=e["lift@10%"] - e0["lift@10%"], d_lift10_ci_low=d["d_lift_ci"][0], d_lift10_ci_high=d["d_lift_ci"][1],
                       verdict="gain (CI > 0)" if d["d_ap_ci"][0] > 0 else "loss (CI < 0)" if d["d_ap_ci"][1] < 0
                       else "no clear difference (CI includes 0)")
        rows.append(row)
    return pd.DataFrame(rows), scores


def family_gain(abl, model="xgboost"):
    """family -> (d_PR_AUC, ci_low, ci_high) of 'B+family' vs B (family B: B vs A)."""
    out = {}
    sub = abl[(abl.model == model) & abl.reference.ne("")]
    for _, r in sub.iterrows():
        fam = r.run.replace(" [dac rows]", "")
        fam = "B" if fam == "B" else fam.replace("B+", "")
        if fam in family_features():
            out[fam] = (r.d_PR_AUC, r.d_PR_AUC_ci_low, r.d_PR_AUC_ci_high)
    return out


MAP_COLUMNS = ["feature_name", "description", "calculation", "feature_group", "data_sources", "insights", "status", "status_reason", "coverage",
               "univ_lift10_test", "perm_drop_prauc", "perm_ci_low", "perm_ci_high", "perm_drop_lift10", "shap_mean_abs", "shap_rank",
               "univ_prauc_test", "univ_prevalence_test", "univ_prauc_ratio_test", "univ_prauc_val", "univ_rows", "coverage_test",
               "family", "family_gain_prauc_xgb", "family_gain_ci_low", "family_gain_ci_high", "evidence_flag", "leakage_check",
               "defined_in", "dtype", "univ_note", "measures_note"]


def assemble(univ, perm, shap, abl, missing_families):
    fm = pd.DataFrame(CATALOG).merge(univ, on="feature_name", how="left")
    fm = fm.merge(perm, on="feature_name", how="left").merge(shap, left_on="feature_name", right_index=True, how="left")
    gain = family_gain(abl) if abl is not None else {}
    for i, c in enumerate(["family_gain_prauc_xgb", "family_gain_ci_low", "family_gain_ci_high"]):
        fm[c] = fm.family.map(lambda f: gain.get(f, (np.nan,) * 3)[i])
    fm = assign_status(fm)
    fm["measures_note"] = ""
    no_model = fm.perm_drop_prauc.isna()
    fm.loc[no_model, "measures_note"] = fm.loc[no_model, "family"].map(
        lambda f: NA_REASON.get(f, "n/a: feature file missing" if f in missing_families else "n/a: not in the full model"))
    sus = (fm.univ_prauc_ratio_test > 3) & ~fm.family.eq("diagnostic")
    fm.loc[sus, "leakage_check"] += "; FLAG: univariate PR-AUC > 3x prevalence - check for leakage"
    for c in MAP_COLUMNS:
        if c not in fm:
            fm[c] = np.nan
    return fm[MAP_COLUMNS]


STATUS_DEFS = [
    ("Keep", "In the reference model (B + hist + group + code) and the permutation-importance CI in the full model lies above 0."),
    ("Keep (provisional)", "In the reference model, and the permutation CI includes 0."),
    ("On hold", "Built and working, deliberately not used yet (reason given)."),
    ("TBD", "Built, but not yet evaluated on the current setup (servicing-NPI unit, floor 50, onset target)."),
    ("Discarded", "Tested and rejected (no gain / no signal), invalid (empty in test) or leakage; reason in status_reason."),
]
METRIC_DEFS = [
    ("coverage", "share of non-missing values over train+val+test rows of the model table (before any row filter); categories: share not originally NULL"),
    ("univ_*", "feature alone: 20 train-quantile bins (+ missing bin; categories = own bins) -> smoothed train decline rate (m = 50) as score; "
               "PR-AUC / lift@10% on test (val) rows; compare with univ_prevalence (= expected PR-AUC of a random score)"),
    ("univ_prauc_ratio_test", "univariate PR-AUC / prevalence; 1 = no signal"),
    ("perm_drop_prauc / perm_ci_*", "full XGBoost model; test PR-AUC minus PR-AUC with the feature's column(s) permuted; mean of N_PERM repetitions; "
                                    "95% CI = t-interval over the repetitions (permutation noise only); correlated features share importance and look smaller"),
    ("perm_drop_lift10", "same, drop in lift@10%"),
    ("shap_mean_abs / shap_rank", "mean |TreeSHAP| (log-odds units) on a random test subsample; one-hot columns of a category summed first"),
    ("family_gain_*", "test PR-AUC of XGBoost 'B + family' minus 'B' (family B: B minus A), paired provider-cluster bootstrap 95% CI"),
    ("lift@10%", "precision among the 10% highest-risk rows / prevalence"),
    ("vol_recall@10%", "share of the lost claim volume of all declines caught in the top 10% (big providers weigh more)"),
]


def write_outputs(out_dir, fm, abl, gperm, notes, other, not_built):
    out_dir.mkdir(parents=True, exist_ok=True)
    fm.to_csv(out_dir / "feature_map.csv", index=False)
    with pd.ExcelWriter(out_dir / "feature_map.xlsx", engine="openpyxl") as xw:
        fm.to_excel(xw, sheet_name="Feature map", index=False)
        (abl if abl is not None else pd.DataFrame({"note": ["ablation not run (RUN_ABLATION = False)"]})).to_excel(xw, sheet_name="Group ablation", index=False)
        if gperm is not None:
            gperm.to_excel(xw, sheet_name="Group permutation", index=False)
        notes.to_excel(xw, sheet_name="Notes", index=False)
        other.to_excel(xw, sheet_name="Other columns", index=False)
        not_built.to_excel(xw, sheet_name="Sources not built", index=False)
        for ws in xw.book.worksheets:
            ws.freeze_panes = "B2"
            for col in ws.columns:
                ws.column_dimensions[col[0].column_letter].width = min(60, max(10, max(len(str(c.value or "")) for c in col[:50]) + 2))
    return out_dir / "feature_map.xlsx"
