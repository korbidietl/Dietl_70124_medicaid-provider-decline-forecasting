"""Does the COVID-window bump in the training labels hurt out-of-sample ranking? (notebook 19)

Same model as notebook 18 (B + hist features, tuned XGBoost of notebook 11, negatives undersampled 1:10, several seeds) fitted on different TRAINING sets of the
ORIGINAL model table; validation (2022) and test (2023-07 ..) rows are identical in every variant, so differences come only from the training data.
Variants
  original         all training origins (reference)
  drop_horizon     training origins Sep 2019 - Jun 2020 removed (label horizon t+1..t+6 reaches the shutdown months Mar-Jun 2020)
  drop_full        training origins Sep 2019 - May 2021 removed (= panel flag covid_window: t-11..t+6 touches Mar-Jun 2020; baseline window also affected)
  indicator        all training origins kept, plus the 0/1 flag covid_window (Sep 2019 - May 2021) as an extra feature; constant 0 in validation / test
Reported: training rows / positives per variant, every fit, paired difference per seed (variant - original), seed-averaged test PR-AUC with a paired
clinician bootstrap (verdict 'within noise' if the 95% interval of the difference contains 0).
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from src import imbalance as imb
from src.featuresets import TUNED_KEYS, _arrays, _ci, _verdict

M = pd.Timestamp
VARIANTS = {
    "original": dict(drop=None, flag=False, label="original"),
    "drop_horizon": dict(drop=(M("2019-09-01"), M("2020-06-01")), flag=False, label="drop origins Sep 2019 - Jun 2020"),
    "drop_full": dict(drop=(M("2019-09-01"), M("2021-05-01")), flag=False, label="drop origins Sep 2019 - May 2021"),
    "indicator": dict(drop=None, flag=True, label="covid_window indicator as feature"),
    # controls: same number of training rows AND positives as the date-based drop, but chosen at random over all training months (new subset per seed)
    "rand_horizon": dict(drop=None, flag=False, rand_like="drop_horizon", label="random subset, size of 'drop Sep 2019 - Jun 2020'"),
    "rand_full": dict(drop=None, flag=False, rand_like="drop_full", label="random subset, size of 'drop Sep 2019 - May 2021'"),
}
PAIRS = [("drop_horizon", "rand_horizon"), ("drop_full", "rand_full")]       # date-based drop vs. random drop of the same size
FLAG_RANGE = (M("2019-09-01"), M("2021-05-01"))


def compare_variants(proc, tag, params_path, seeds, n_boot, seed, log=print):
    pj = json.loads(Path(params_path).read_text())
    tp, ratio = {k: pj[k] for k in TUNED_KEYS}, int(pj["tuning_ratio"])
    df, num, cat = imb.load_data(proc / f"model_table{tag}.parquet", tag, "B", ["hist"])
    tm = imb.TreeMatrices(df, num, cat)
    log(f"{len(df):,} rows, {len(num)} numeric + {len(cat)} categorical features")
    mon = {s: pd.to_datetime(df.loc[df.split == s, "month"]).to_numpy() for s in ("train", "val", "test")}
    flag = {s: ((mon[s] >= np.datetime64(FLAG_RANGE[0])) & (mon[s] <= np.datetime64(FLAG_RANGE[1]))).astype(np.float32)[:, None] for s in mon}
    checks = [f"covid_window flag: {int(flag['train'].sum()):,} of {len(flag['train']):,} training rows, {int(flag['val'].sum())} validation rows, {int(flag['test'].sum())} test rows"]
    assert flag["val"].sum() == 0 and flag["test"].sum() == 0, "validation / test origins must lie outside the COVID window"
    d_val, d_te = (df[df.split == s].reset_index(drop=True) for s in ("val", "test"))
    yva, yte = tm.y["val"], tm.y["test"]
    boot = imb.Bootstrap(d_te, n_boot, seed)
    rows, fits, S = [], [], {}
    in_range = lambda lo, hi: (mon["train"] >= np.datetime64(lo)) & (mon["train"] <= np.datetime64(hi))

    def train_set(spec, sd):
        Xtr, ytr, ftr = tm.X["train"], tm.y["train"], flag["train"]
        if spec["drop"] is not None:
            keep = ~in_range(*spec["drop"])
            Xtr, ytr, ftr = Xtr[keep], ytr[keep], ftr[keep]
        if spec.get("rand_like"):
            kept = ~in_range(*VARIANTS[spec["rand_like"]]["drop"])
            n_pos = int(ytr[kept].sum())
            n_neg = int(kept.sum()) - n_pos
            rng = np.random.default_rng(10_000 + sd)
            pos, neg = np.flatnonzero(ytr == 1), np.flatnonzero(ytr == 0)
            sel = np.sort(np.concatenate([rng.choice(pos, n_pos, replace=False), rng.choice(neg, n_neg, replace=False)]))
            Xtr, ytr, ftr = Xtr[sel], ytr[sel], ftr[sel]
        return Xtr, ytr, ftr

    for name, spec in VARIANTS.items():
        ytr0 = train_set(spec, seeds[0])[1]
        rows.append({"variant": spec["label"], "train rows": len(ytr0), "train positives": int(ytr0.sum()), "positive rate": ytr0.mean()})
        for sd in seeds:
            Xtr, ytr, ftr = train_set(spec, sd)
            Xva, Xte = tm.X["val"], tm.X["test"]
            if spec["flag"]:
                Xtr, Xva, Xte = np.hstack([Xtr, ftr]), np.hstack([Xva, flag["val"]]), np.hstack([Xte, flag["test"]])
            idx = imb.undersample(ytr, ratio, sd)
            m = imb.fit_tree("xgboost", tp, Xtr[idx], ytr[idx], Xva, yva, 1.0, sd)
            pv, pt = imb.predict(m, Xva), imb.predict(m, Xte)
            S[(name, sd)] = pt
            met = imb.metrics(d_te, pt)
            fits.append({"variant": name, "seed": sd, "trees": int(m.n_used_), "val_PR_AUC": average_precision_score(yva, pv),
                         "test_PR_AUC": met["PR_AUC"], "lift@10%": met["lift@10%"], "recall@10%": met["recall@10%"]})
            log(f"{spec['label']} seed {sd}: val {fits[-1]['val_PR_AUC']:.4f} test {met['PR_AUC']:.4f} lift {met['lift@10%']:.2f}, {int(m.n_used_)} trees")
    fits = pd.DataFrame(fits)
    ref = fits[fits.variant == "original"].set_index("seed")
    diffs, avg = [], []
    ap, lift, pr = {}, {}, {}
    for name in VARIANTS:
        pavg = np.mean([S[(name, sd)] for sd in seeds], axis=0)
        ap[name], lift[name] = _arrays(boot, yte, pavg)
        pr[name] = average_precision_score(yte, pavg)
    for name, spec in VARIANTS.items():
        if name == "original":
            continue
        r = fits[fits.variant == name].set_index("seed")
        for col in ("test_PR_AUC", "val_PR_AUC"):
            d = (r[col] - ref[col]).values
            diffs.append({"variant": spec["label"], "split": col[:-7], "mean diff (variant - original)": d.mean(), "sd over seeds": d.std(ddof=1) if len(d) > 1 else np.nan,
                          "seeds with positive diff": f"{int((d > 0).sum())} of {len(d)}"})
        lo, hi = _ci(ap[name] - ap["original"])
        llo, lhi = _ci(lift[name] - lift["original"])
        avg.append({"variant": spec["label"], "test PR-AUC original": pr["original"], "test PR-AUC variant": pr[name], "d_PR_AUC": pr[name] - pr["original"],
                    "d_ci": f"[{lo:.4f}, {hi:.4f}]", "d_lift@10%_ci": f"[{llo:.2f}, {lhi:.2f}]", "verdict": _verdict(lo, hi)})
    match = []
    for a, b in PAIRS:
        lo, hi = _ci(ap[a] - ap[b])
        llo, lhi = _ci(lift[a] - lift[b])
        match.append({"date-based drop": VARIANTS[a]["label"], "random drop, same size": VARIANTS[b]["label"], "test PR-AUC date-based": pr[a], "test PR-AUC random": pr[b],
                      "d_PR_AUC (date - random)": pr[a] - pr[b], "d_ci": f"[{lo:.4f}, {hi:.4f}]", "d_lift@10%_ci": f"[{llo:.2f}, {lhi:.2f}]", "verdict": _verdict(lo, hi)})
    fits["variant"] = fits.variant.map({k: v["label"] for k, v in VARIANTS.items()})
    return {"checks": checks, "rows": pd.DataFrame(rows), "fits": fits, "diffs": pd.DataFrame(diffs), "avg": pd.DataFrame(avg), "match": pd.DataFrame(match)}
