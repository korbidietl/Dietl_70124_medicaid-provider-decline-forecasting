"""Memory-lean large-sample run of the four frozen configurations (design B: train, validation and test come from the same clinicians, chronological split).

Run from the project root:  python -m src.large_model --pct 80 --built 80 --seeds 42 --deadline <epoch> --run-dir runs/large_xxx

Same specification as the 5% run (notebook 15), only the data handling is different so that 60-80% of all clinicians fit into 16 GB of RAM:
  * rows = clinician-months with an NPPES record and a county match (analysis rows), train / val / test origins of the chosen sample (hash(provider_id) % 100 < pct;
    nested samples: tables built at `--built` can be filtered to any smaller pct, peer features keep the definition of the built sample);
  * features: reference = B + hist + group + code; external = + nppes, peer, context, county, ctx (as notebook 15); same one-hot Design as the 5% run (levels from ALL
    training rows) and same preprocessing as feature_map.load_table, but streamed from DuckDB in chunks (float32);
  * XGBoost models train on undersampled rows only (all positives + `ratio` x negatives, the negatives are chosen inside DuckDB by hash, so the full training matrix never
    exists); the early-stopping set is a deterministic random subsample (--es-rows) of the validation rows; validation / test matrices are written once to disk (.npy)
    and scored in chunks;
  * models (priority order): tuned_ref (tuned XGBoost, parameters of the 5% run, not re-tuned), tuned_ext (+ external families), orig_ref (original XGBoost = default
    parameters, variant C1 = undersampling 1:10), enet_ref (elastic-net logistic regression, C / l1 ratio of the 5% grid) trained on the same undersampled rows (capped at
    --lr-rows; deviation from the 5% run, which used all training rows: ranking metrics are insensitive to the intercept shift, thresholds are chosen on the full
    validation set later);
  * what is trained on: logistic loss (XGBoost default objective), early stopping on validation PR-AUC (eval_metric aucpr as in the 5% run), hyperparameters frozen;
  * outputs per model and seed: scores for ALL validation and test rows (.npy aligned with meta_{split}.parquet), the fitted model, timings and peak memory. A preliminary
    headline (PR-AUC, lift@10%, no confidence intervals) is logged only as a sanity check; the full evaluation (bootstrap, thresholds, first-origin, volume) is done later
    from the stored scores (see load_scores).
Exit codes: 0 = all requested models done, 3 = stopped by the time gate, 4 = stopped by the memory pre-check.
"""
import argparse
import json
import sys
import time
from itertools import cycle, islice
from pathlib import Path

import duckdb
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import feature_map as fmap  # noqa: E402
from src import featuresets as fs  # noqa: E402
from src import imbalance as imb  # noqa: E402
from src.modeling import BIN, CAT, EXTERNAL, NUM_A, NUM_B  # noqa: E402
from src.paths import INTERIM, PROCESSED  # noqa: E402
from src.resmon import GB, Tracker  # noqa: E402

ORDER = ["tuned_ref", "tuned_ext", "orig_ref", "enet_ref"]
COST = {"tuned_ref": 1.0, "tuned_ext": 1.5, "orig_ref": 0.6, "enet_ref": 0.8}          # relative cost used by the time gate
ABL5 = ROOT / "reports" / "imbalance_ablation" / "B_hist_group_code_p5"
META = ["provider_id", "month", "y", "bucket", "ratio_fut_base", "cl_mean_12"]


# ---------------------------------------------------------------------------------------------------------------------
# data access (same joins and preprocessing as feature_map.load_table, restricted to what is needed)
# ---------------------------------------------------------------------------------------------------------------------
class Source:
    def __init__(self, built, fams, duck_mem, num_raw, cat_raw, threads=4):
        self.tag = f"_p{built}" if built < 100 else ""
        self.model_path = PROCESSED / f"model_table{self.tag}.parquet"
        self.num_raw, self.cat_raw = num_raw, cat_raw
        self.duck_mem, self.threads = duck_mem, threads
        self._months = {}
        con = self._open()
        self.con = con
        model_cols = set(con.execute(f"DESCRIBE SELECT * FROM read_parquet('{self.model_path}')").df().column_name)
        entries = {"provider_id": "m.provider_id", "month": "m.month", "split": "m.split", "y": "m.y", "bucket": "hash(m.provider_id) % 100"}
        for c in ("ratio_fut_base", "cl_mean_12"):
            if c in model_cols:
                entries[c] = f"m.{c}"
        for c in NUM_A + NUM_B + BIN + CAT:
            entries.setdefault(c, f"m.{c}")
        info, ok = [], {}
        for i, (name, spec) in enumerate(EXTERNAL.items()):
            if name not in fams:
                continue
            a = f"f{i}"
            sfx = self.tag if spec.get("suffix", True) else ""
            path = PROCESSED / f"{spec.get('file', 'features_' + name)}{sfx}.parquet"
            if not path.exists():
                raise FileNotFoundError(f"feature file missing: {path}")
            fcols = set(con.execute(f"DESCRIBE SELECT * FROM read_parquet('{path}')").df().column_name)
            on = spec.get("on", "m.provider_id = {f}.provider_id").replace("{f}", a)
            if "main_state" not in model_cols:
                on = on.replace("COALESCE(m.main_state, m.state)", "m.state")
            derived = {c: e.replace("{f}", a) for c, e in spec.get("derived", {}).items()}
            for c in spec["num"] + spec["cat"]:
                entries[c] = derived[c] if c in derived else (f"{a}.{c}" if c in fcols else "NULL")
            if spec.get("ok"):
                ok[name] = f"COALESCE({a}.{spec['ok']}, FALSE)"
            info.append({"name": name, "alias": a, "path": str(path), "on": on, "has_provider": f"{a}.provider_id" in on, "has_month": f"{a}.month" in on,
                         "provides": set(spec["num"] + spec["cat"])})
        self.entries, self.info = entries, info
        self.analysis = " AND ".join(ok[n] for n in ("nppes", "county"))                      # analysis rows = NPPES record and county present

    def _open(self):
        con = duckdb.connect()
        con.execute(f"SET temp_directory='{INTERIM / 'duckdb_tmp'}'")
        con.execute(f"SET memory_limit='{self.duck_mem}'")
        con.execute(f"SET threads={self.threads}")
        con.execute("SET preserve_insertion_order=false")
        return con

    def reset(self):
        """Close and reopen the DuckDB connection: frees the buffer cache before a memory-heavy model fit (all queries open fresh cursors, nothing is lost)."""
        try:
            self.con.close()
        except Exception:
            pass
        self.con = self._open()

    def frm(self, aliases=None, lo=None, hi=None, months=None):
        """FROM clause with only the feature tables that are needed (plus nppes / county for the analysis filter). Every joined table is filtered to the clinician slice
        [lo, hi) of hash buckets and to the months of the split BEFORE the join, so the build side of each join stays small."""
        parts = [f"FROM read_parquet('{self.model_path}') m"]
        for j in self.info:
            if aliases is not None and j["name"] not in ("nppes", "county") and not (j["provides"] & set(aliases)):
                continue
            conds = []
            if lo is not None and j["has_provider"]:
                conds.append(f"hash(provider_id) % 100 >= {lo} AND hash(provider_id) % 100 < {hi}")
            if months and j["has_month"]:
                conds.append(f"month >= DATE '{months[0]}' AND month <= DATE '{months[1]}'")
            table = f"read_parquet('{j['path']}')" if not conds else f"(SELECT * FROM read_parquet('{j['path']}') WHERE {' AND '.join(conds)})"
            parts.append(f"LEFT JOIN {table} {j['alias']} ON {j['on']}")
        return " ".join(parts)

    def where(self, split, lo, hi):
        return f"m.split = '{split}' AND hash(m.provider_id) % 100 >= {lo} AND hash(m.provider_id) % 100 < {hi} AND {self.analysis}"

    def split_months(self, split):
        if split not in self._months:
            lo, hi = self.con.cursor().execute(f"SELECT min(month), max(month) FROM read_parquet('{self.model_path}') WHERE split = '{split}'").fetchone()
            self._months[split] = (str(lo)[:10], str(hi)[:10])
        return self._months[split]

    @staticmethod
    def slices(pct, width=10):
        return [(lo, min(lo + width, pct)) for lo in range(0, pct, width)]

    def queries(self, aliases, pct, split, extra="", where_extra="", prefix=""):
        """One SQL per clinician slice (10 hash buckets each); the union of the slices is exactly the rows with bucket < pct."""
        months = self.split_months(split)
        for lo, hi in self.slices(pct):
            yield f"{prefix}SELECT {self.sel(aliases, extra)} {self.frm(aliases, lo, hi, months)} WHERE {self.where(split, lo, hi)}{where_extra}"

    def stream_all(self, sqls, chunk):
        for sql in sqls:
            yield from self.stream(sql, chunk)

    def sel(self, aliases=None, extra=""):
        items = self.entries if aliases is None else {k: v for k, v in self.entries.items() if k in aliases}
        numeric = set(self.num_raw)                                    # DECIMAL / HUGEINT / BOOLEAN features -> DOUBLE inside DuckDB (Arrow would hand over Python objects)
        s = ", ".join(f"CAST({e} AS DOUBLE) AS {a}" if a in numeric else f"{e} AS {a}" for a, e in items.items())
        return s + (", " + extra if extra else "")

    def count(self, pct, split):
        n, pos = self.con.cursor().execute(f"SELECT count(*), COALESCE(sum(m.y), 0) {self.frm({'y'})} WHERE {self.where(split, 0, pct)}").fetchone()
        return int(n), int(pos)

    def stream(self, sql, chunk):
        """Stream the result in pandas chunks without materialising it. DuckDB renamed fetch_record_batch -> fetch_arrow_reader (2.x); try both, then fall back to fetch_df_chunk."""
        res = self.con.cursor().execute(sql)
        for name in ("fetch_arrow_reader", "fetch_record_batch"):
            fn = getattr(res, name, None)
            if fn is not None:
                for batch in fn(chunk):
                    yield batch.to_pandas()
                return
        vectors = max(1, chunk // 2048)
        while True:
            df = res.fetch_df_chunk(vectors)
            if len(df) == 0:
                break
            yield df

    def prep(self, df):
        """Same conversions as feature_map.load_table: bool -> int8, numerics -> float32, categories -> text with 'missing' as own level."""
        for c in df.columns:
            if df[c].dtype == bool:
                df[c] = df[c].astype("int8")
        for c in self.num_raw:
            if c in df:
                df[c] = pd.to_numeric(df[c], errors="coerce").astype("float32")
        for c in self.cat_raw:
            if c in df:
                df[c] = df[c].astype("string").fillna("missing").astype(str)
        return df


def hash_expr(tag):
    return f"hash(CAST(m.provider_id AS VARCHAR) || '|' || CAST(m.month AS VARCHAR) || '|{tag}')"


def us_queries(src, pct, ratio, seed, n_pos, n_neg, aliases=None, permille=None):
    """All positives + ratio x positives negatives of the training rows, as one SQL per clinician slice. The negatives (smallest hash over all training rows) are picked on the
    narrow key columns first (only nppes / county joined), so no wide sort is needed; the key selection is identical in every slice query.
    permille: keep only this share (per mille) of the undersampled rows (random by hash), used to cap the logistic regression."""
    k = min(n_neg, ratio * n_pos)
    keys = (f"SELECT kp, km FROM (SELECT m.provider_id AS kp, m.month AS km, row_number() OVER (ORDER BY {hash_expr(f'us{seed}')}) AS rn "
            f"{src.frm({'y'})} WHERE {src.where('train', 0, pct)} AND m.y = 0) WHERE rn <= {k}")
    where_extra = " AND (m.y = 1 OR EXISTS (SELECT 1 FROM kk WHERE kk.kp = m.provider_id AND kk.km = m.month))"
    if permille is not None and permille < 1000:
        where_extra += f" AND {hash_expr(f'lr{seed}')} % 1000 < {permille}"
    return src.queries(aliases, pct, "train", where_extra=where_extra, prefix=f"WITH kk AS ({keys}) "), n_pos + k


def get_levels(src, pct, tcat, chunk):
    sets = {c: set() for c in tcat}
    for df in src.stream_all(src.queries(set(tcat), pct, "train"), chunk):
        df = src.prep(df)
        for c in tcat:
            sets[c] |= set(df[c].unique())
    return {c: sorted(v) for c, v in sets.items()}


def make_design(levels, tnum, tcat):
    """feature_map.Design with the given category levels (Design only reads the unique values of the category columns)."""
    length = max(len(v) for v in levels.values())
    lev = pd.DataFrame({c: list(islice(cycle(levels[c]), length)) for c in tcat})
    return fmap.Design(lev, tnum, tcat)


def fill_matrix(src, D, sqls, n_rows, path, chunk, meta_cols=None):
    X = np.lib.format.open_memmap(str(path), mode="w+", dtype=np.float32, shape=(n_rows, D.width))
    metas, i = [], 0
    for df in src.stream_all(sqls, chunk):
        df = fmap.tree_frame(src.prep(df))
        k = len(df)
        X[i:i + k] = D.transform(df)
        if meta_cols:
            metas.append(df[meta_cols].copy())
        i += k
    X.flush()
    del X
    if i != n_rows:
        raise RuntimeError(f"{path.name}: streamed {i} rows, expected {n_rows}")
    return pd.concat(metas, ignore_index=True) if metas else None


def estimate_peak_gb(n_us, n_es, width, chunk):
    f = width * 4
    return (n_us * f * 2.2 + n_es * f * 1.6 + chunk * f * 3) / GB + 1.5


def score_chunks(predict, X, J, chunk):
    out = np.empty(len(X), dtype=np.float32)
    full = J is None or len(J) == X.shape[1]
    for i in range(0, len(X), chunk):
        blk = np.asarray(X[i:i + chunk])
        out[i:i + chunk] = predict(blk if full else blk[:, J])
    return out


def quick(y, p):
    m = max(int(len(y) * 0.10), 1)
    return average_precision_score(y, p), y[np.argsort(-p, kind="mergesort")[:m]].mean() / y.mean()


# ---------------------------------------------------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pct", type=int, required=True, help="share of clinicians used (hash bucket < pct)")
    ap.add_argument("--built", type=int, default=None, help="sample the feature tables were built at (default = pct)")
    ap.add_argument("--seeds", type=int, nargs="+", default=[42])
    ap.add_argument("--models", nargs="+", default=ORDER, choices=ORDER)
    ap.add_argument("--deadline", type=float, default=None, help="epoch seconds; the time gate stops the run if the remaining models cannot finish before it")
    ap.add_argument("--mem-limit-gb", type=float, default=13.0, help="memory pre-check threshold (estimated peak)")
    ap.add_argument("--es-rows", type=int, default=800_000, help="validation rows used for early stopping")
    ap.add_argument("--lr-rows", type=int, default=1_200_000, help="maximum training rows of the logistic regression")
    ap.add_argument("--chunk", type=int, default=400_000)
    ap.add_argument("--duck-mem", default="8GB")
    ap.add_argument("--duck-threads", type=int, default=4)
    ap.add_argument("--no-gate", action="store_true")
    ap.add_argument("--run-dir", default=None)
    a = ap.parse_args(argv)

    built = a.built or a.pct
    run_dir = Path(a.run_dir) if a.run_dir else ROOT / "runs" / f"large_manual_{time.strftime('%Y%m%d_%H%M%S')}"
    out_dir = ROOT / "reports" / "large_run" / f"p{a.pct}"
    cache = PROCESSED / "45_large" / f"p{a.pct}"
    (cache / "scores").mkdir(parents=True, exist_ok=True)
    (cache / "models").mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    tr = Tracker(run_dir, tag=f"model_p{a.pct}")
    t_start = time.time()

    def log(msg):
        print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)

    fams_all = fs.REF + fs.EXT5
    num_all, cat_all = fmap.run_features(["A", "B"] + fams_all)
    tnum, tcat = fmap.tree_lists(num_all, cat_all)
    num_ref, cat_ref = fmap.run_features(["A", "B"] + fs.REF)
    src = Source(built, fams_all, a.duck_mem, num_all, cat_all, threads=a.duck_threads)
    pj = json.loads((ABL5 / "step3_best_params.json").read_text())
    tp, tratio = {k: pj[k] for k in fs.TUNED_KEYS}, int(pj["tuning_ratio"])
    log(f"pct {a.pct} (tables built at {built}), models {a.models}, seeds {a.seeds}, tuned params {tp}, tuned undersampling {tratio}")

    with tr.task("counts"):
        counts = {s: src.count(a.pct, s) for s in ("train", "val", "test")}
    log("analysis rows (rows / positives): " + ", ".join(f"{s} {n:,} / {p:,}" for s, (n, p) in counts.items()))
    n_tr, pos_tr = counts["train"]
    n_val, n_te = counts["val"][0], counts["test"][0]
    permille = int(round(1000 * min(1.0, a.es_rows / max(n_val, 1))))
    n_es_est = int(n_val * permille / 1000)

    with tr.task("levels"):
        levels = get_levels(src, a.pct, tcat, a.chunk)
    D = make_design(levels, tnum, tcat)
    n_ref, c_ref = fmap.tree_lists(num_ref, cat_ref)
    J_ref = D.cols(n_ref + c_ref)
    log(f"design width {D.width} (reference columns {len(J_ref)})")
    n_us_max = pos_tr + min(n_tr - pos_tr, max(tratio, 10) * pos_tr)
    est = estimate_peak_gb(n_us_max, n_es_est, D.width, a.chunk)
    log(f"estimated peak memory {est:.1f} GB (limit {a.mem_limit_gb:.1f} GB); undersampled training rows {n_us_max:,}, early-stopping rows {n_es_est:,}")
    if est > a.mem_limit_gb:
        log("memory pre-check failed -> exit 4")
        return 4

    # ---- validation / test matrices on disk (once)
    meta, mm = {}, {}
    meta_cols = [c for c in META if c in src.entries] + ["es"]
    for split, n in (("val", n_val), ("test", n_te)):
        xp, mp = cache / f"X_{split}.npy", cache / f"meta_{split}.parquet"
        ok = False
        if xp.exists() and mp.exists():
            try:
                ok = len(pd.read_parquet(mp, columns=["y"])) == n and tuple(np.load(xp, mmap_mode="r").shape) == (n, D.width)
            except Exception:
                ok = False
        if not ok:
            extra = f"({hash_expr('es')} % 1000 < {permille}) AS es" if split == "val" else "FALSE AS es"
            with tr.task(f"cache {split} matrix", rows=n):
                m = fill_matrix(src, D, src.queries(None, a.pct, split, extra=extra), n, xp, a.chunk, meta_cols)
            m.to_parquet(mp)
        meta[split] = pd.read_parquet(mp)
        mm[split] = np.load(xp, mmap_mode="r")
        log(f"{split}: {n:,} rows cached ({int(meta[split].y.sum()):,} positives)")
    es_mask = meta["val"].es.values.astype(bool)
    y_val, y_te = meta["val"].y.values.astype(int), meta["test"].y.values.astype(int)
    with tr.task("early-stopping subsample"):
        X_es = np.asarray(mm["val"][es_mask])
        y_es = y_val[es_mask]
    log(f"early-stopping set: {len(y_es):,} rows, {int(y_es.sum()):,} positives")

    fits_path = out_dir / "fits.csv"
    fits = pd.read_csv(fits_path).to_dict("records") if fits_path.exists() else []

    def finish(model, seed, fit_s, score_s, n_train, trees, sv, st):
        apv, liftv = quick(y_val, sv)
        apt, liftt = quick(y_te, st)
        rec = {"model": model, "seed": seed, "pct": a.pct, "train_rows": n_train, "trees": trees, "fit_seconds": round(fit_s, 1), "score_seconds": round(score_s, 1),
               "val_pr_auc": apv, "val_lift10": liftv, "test_pr_auc_prelim": apt, "test_lift10_prelim": liftt}
        fits[:] = [f for f in fits if not (f["model"] == model and int(f["seed"]) == seed and int(f["pct"]) == a.pct)] + [rec]
        pd.DataFrame(fits).to_csv(fits_path, index=False)
        np.save(cache / "scores" / f"{model}__s{seed}__val.npy", sv)
        np.save(cache / "scores" / f"{model}__s{seed}__test.npy", st)
        log(f"{model} s{seed}: fit {fit_s / 60:.1f} min, scoring {score_s / 60:.1f} min, val PR-AUC {apv:.4f} lift {liftv:.2f} | test (preliminary) PR-AUC {apt:.4f} lift {liftt:.2f}")

    def train_matrix(ratio, seed):
        sqls, n_rows = us_queries(src, a.pct, ratio, seed, pos_tr, n_tr - pos_tr)
        xp, yp = cache / f"train_us_r{ratio}_s{seed}.npy", cache / f"train_us_r{ratio}_s{seed}_y.npy"
        ok = False
        if xp.exists() and yp.exists():
            try:
                ok = np.load(yp).shape[0] == n_rows and tuple(np.load(xp, mmap_mode="r").shape) == (n_rows, D.width)
            except Exception:
                ok = False
        if not ok:
            with tr.task(f"build train matrix r{ratio} s{seed}", rows=n_rows):
                m = fill_matrix(src, D, sqls, n_rows, xp, a.chunk, ["y"])
            np.save(yp, m["y"].values.astype(np.int8))
        return np.load(xp), np.load(yp).astype(int)

    t_first, first_model = None, None
    total_cost = sum(COST[m] for m in a.models) * len(a.seeds)
    for seed in a.seeds:
        for model in a.models:
            if t_first is not None and a.deadline and not a.no_gate and time.time() + t_first * COST[model] / COST[first_model] > a.deadline:
                log(f"time gate: {model} s{seed} would not finish before the deadline -> exit 3")
                return 3
            t0 = time.time()
            if model != "enet_ref":
                ratio = tratio if model.startswith("tuned") else 10
                params = tp if model.startswith("tuned") else {}
                J = J_ref if model.endswith("ref") else None
                with tr.task(f"load train matrix {model} s{seed}"):
                    Xtr, ytr = train_matrix(ratio, seed)
                    XtrJ = Xtr if J is None else Xtr[:, J]
                    XesJ = X_es if J is None else X_es[:, J]
                    if J is not None:
                        Xtr = None
                src.reset()
                t_fit0 = time.time()
                with tr.task(f"fit {model} s{seed}", rows=len(ytr)):
                    m = imb.fit_tree("xgboost", params, XtrJ, ytr, XesJ, y_es, 1.0, seed)
                fit_s = time.time() - t_fit0
                XtrJ = XesJ = Xtr = None
                m.save_model(str(cache / "models" / f"{model}__s{seed}.json"))
                t1 = time.time()
                with tr.task(f"score {model} s{seed}"):
                    sv = score_chunks(lambda X, m=m: imb.predict(m, X), mm["val"], J, a.chunk)
                    st = score_chunks(lambda X, m=m: imb.predict(m, X), mm["test"], J, a.chunk)
                score_s = time.time() - t1
                work = fit_s + score_s
                finish(model, seed, fit_s, score_s, len(ytr), int(m.n_used_), sv, st)
            else:
                grid = pd.read_csv(ABL5 / "step1_enet_grid.csv").sort_values("val_PR_AUC", ascending=False).iloc[0]
                C, l1 = float(grid.C), float(grid.l1_ratio)
                cols = num_ref + cat_ref
                n_us = pos_tr + min(n_tr - pos_tr, 10 * pos_tr)
                permille = int(1000 * a.lr_rows / n_us) if n_us > a.lr_rows else None
                sqls, _ = us_queries(src, a.pct, 10, seed, pos_tr, n_tr - pos_tr, aliases=set(cols) | {"y"}, permille=permille)
                with tr.task(f"load logistic training frame s{seed}"):
                    frame = src.prep(pd.concat(list(src.stream_all(sqls, a.chunk)), ignore_index=True))
                src.reset()
                t_fit0 = time.time()
                with tr.task(f"fit enet_ref s{seed}", rows=len(frame)):
                    prep_lr = imb.enet_prep(num_ref, cat_ref)
                    Xl = prep_lr.fit_transform(frame[cols])
                    yl = frame["y"].values.astype(int)
                    me = imb.fit_enet(Xl, yl, C, l1, 300, seed)
                fit_s = time.time() - t_fit0
                n_train = len(frame)
                frame = Xl = None
                joblib.dump({"prep": prep_lr, "model": me}, cache / "models" / f"{model}__s{seed}.joblib")
                t1 = time.time()
                sc = {}
                with tr.task(f"score {model} s{seed}"):
                    for split in ("val", "test"):
                        keys, ps = [], []
                        for df in src.stream_all(src.queries(set(cols) | {"provider_id", "month"}, a.pct, split), a.chunk):
                            df = src.prep(df)
                            ps.append(me.predict_proba(prep_lr.transform(df[cols]))[:, 1].astype(np.float32))
                            keys.append(df[["provider_id", "month"]])
                        k = pd.concat(keys, ignore_index=True)
                        k["score"] = np.concatenate(ps)
                        k["month"] = pd.to_datetime(k["month"])
                        left = meta[split][["provider_id", "month"]].copy()
                        left["month"] = pd.to_datetime(left["month"])
                        sc[split] = left.merge(k, on=["provider_id", "month"], how="left")["score"].values.astype(np.float32)
                        if np.isnan(sc[split]).any():
                            raise RuntimeError(f"enet scores of {split} do not align with the cached rows")
                score_s = time.time() - t1
                work = fit_s + score_s
                finish(model, seed, fit_s, score_s, n_train, 0, sc["val"], sc["test"])
            if t_first is None:
                t_first, first_model = work, model
                projected = (total_cost - COST[model]) * t_first / COST[model] + 300 * len(a.models) * len(a.seeds)
                log(f"first model ({model}) needed {t_first / 60:.1f} min for fit + scoring; projected time for the rest {projected / 60:.0f} min")
                if a.deadline and not a.no_gate and time.time() + projected > a.deadline:
                    log("time gate: the remaining models do not fit before the deadline -> exit 3")
                    (out_dir / "status.json").write_text(json.dumps({"pct": a.pct, "built": built, "state": "stopped by time gate", "first_model_minutes": round(t_first / 60, 1)}))
                    return 3

    (out_dir / "status.json").write_text(json.dumps({"pct": a.pct, "built": built, "state": "done", "models": a.models, "seeds": a.seeds, "counts": counts, "design_width": D.width,
                                                     "es_rows": int(len(y_es)), "seconds_total": round(time.time() - t_start, 1), "finished": time.strftime("%Y-%m-%d %H:%M:%S")}, indent=1))
    log(f"done in {(time.time() - t_start) / 60:.0f} min")
    tr.close()
    return 0


def load_scores(pct):
    """For later evaluation: meta (val / test) and every stored score as DataFrames with the same row order."""
    cache = PROCESSED / "45_large" / f"p{pct}"
    out = {}
    for split in ("val", "test"):
        df = pd.read_parquet(cache / f"meta_{split}.parquet")
        for f in sorted((cache / "scores").glob(f"*__{split}.npy")):
            if f.name.startswith("._"):                                   # macOS AppleDouble metadata files on the external drive, not scores
                continue
            df[f.name.replace(f"__{split}.npy", "")] = np.load(f)
        out[split] = df
    return out


if __name__ == "__main__":
    sys.exit(main())
