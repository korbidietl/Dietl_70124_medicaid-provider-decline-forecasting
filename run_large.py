#!/usr/bin/env python
"""Orchestrator for the large-sample run: builds the feature tables, fits and scores the models.

    python run_large.py --build-ladder 50 --model-ladder 50

Phase 0 - smoke test (about 10 min): the whole modelling path on the existing 5% tables, so code errors show up before the long build; if it fails the build still runs
          but modelling is skipped. Also gives a 5% runtime / memory baseline and a cross-check against notebook 15.
Phase A - build the feature tables on the biggest sample that works:   ladder 80 -> 60 -> 50 -> 40  (run_all notebooks 01 04 06 05 07 08 03, one process per step).
          A step that fails (error, timeout, memory kill) sends the build to the next smaller sample; steps whose output files already exist are skipped (resume).
Phase B - fit and score the four configurations (src/large_model.py) on the biggest sample that works: ladder 80 -> 60 -> 50 -> 40, each rung limited to the sample that
          was built (the tables of a bigger sample are filtered by hash, no rebuild). A rung is abandoned when it exceeds its time limit or the memory watchdog fires, when the
          memory pre-check fails (exit 4) or when the time gate after the first model projects that the rest cannot finish before the deadline (exit 3).
Phase C - if time is left, seeds 43 and 44 for the two tuned XGBoost configurations (one seed at a time, only if the projected time fits).
Every task is timed and its memory (RSS of the process tree, free system memory) is logged: runs/large_<timestamp>/ (STATUS.md while running, RUN_REPORT.md at the end,
events.log, tasks_*.csv, resources_*.csv, one log file per task).
The watchdog kills a task if free system memory stays below --min-avail-gb for 3 samples (15 s) or the process tree exceeds --mem-kill-gb.
"""
import argparse
import csv
import json
import os
import signal
import subprocess
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import psutil

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from src.modeling import EXTERNAL  # noqa: E402
from src.paths import INTERIM, PROCESSED  # noqa: E402
from src.resmon import GB, tree_rss  # noqa: E402

PY = sys.executable
BUILD_STEPS = ["01", "04", "06", "05", "07", "08", "03"]                       # dependency order (05 needs 04, 08 needs 07)
STEP_FAMS = {"04": ["nppes"], "06": ["context"], "05": ["peer"], "07": ["county"], "08": ["ctx"], "03": ["hist", "group", "code"]}
ATTEMPT_MAX_H = {80: 6.0, 70: 5.0, 60: 4.5, 50: 3.5, 40: 3.0, 30: 2.5}          # time limit of one modelling rung
MIN_START_H = {80: 3.0, 70: 2.75, 60: 2.25, 50: 1.75, 40: 1.25, 30: 1.0}         # do not start a rung with less time than this left


class Run:
    def __init__(self, a):
        self.a = a
        self.start = time.time()
        self.deadline = self.start + a.deadline_hours * 3600
        self.dir = ROOT / "runs" / f"large_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.events = []
        self.tasks = []
        self.state = {"phase": "start", "built": None, "modelled": None}
        self.task_csv = self.dir / "tasks_orchestrator.csv"
        with open(self.task_csv, "w", newline="") as f:
            csv.writer(f).writerow(["start", "task", "status", "minutes", "peak_tree_rss_gb", "min_avail_gb", "rc"])
        vm = psutil.virtual_memory()
        disk = psutil.disk_usage(str(PROCESSED))
        self.ev(f"start; RAM {vm.total / GB:.1f} GB, free disk on the data drive {disk.free / GB:.0f} GB, deadline {datetime.fromtimestamp(self.deadline):%a %H:%M} ({a.deadline_hours} h)")
        (self.dir / "plan.json").write_text(json.dumps({**vars(a), "python": PY, "ram_gb": vm.total / GB, "disk_free_gb": disk.free / GB, "started": datetime.now().isoformat()}, indent=1, default=str))

    def ev(self, msg):
        line = f"[{datetime.now():%m-%d %H:%M:%S}] {msg}"
        print(line, flush=True)
        self.events.append(line)
        with open(self.dir / "events.log", "a") as f:
            f.write(line + "\n")
        self.write_status()

    def write_status(self):
        left = max(0, self.deadline - time.time()) / 3600
        txt = [f"# Large run status (updated {datetime.now():%H:%M:%S})", "", f"- phase: {self.state['phase']}", f"- tables built at: {self.state['built']}%",
               f"- modelled at: {self.state['modelled']}%", f"- time left until deadline: {left:.1f} h", "", "## events", ""] + [f"- {e}" for e in self.events[-40:]]
        (self.dir / "STATUS.md").write_text("\n".join(txt))

    def remaining(self):
        return self.deadline - time.time()

    def run_cmd(self, label, cmd, timeout_s):
        """Run a command in its own process group; watch time and memory; return dict(status, rc, minutes, peak, min_avail)."""
        a = self.a
        log_path = self.dir / (label.replace(" ", "_").replace("/", "-") + ".log")
        self.ev(f"START {label}   (timeout {timeout_s / 3600:.1f} h)")
        t0 = time.time()
        with open(log_path, "w") as lf:
            proc = subprocess.Popen(cmd, cwd=ROOT, stdout=lf, stderr=subprocess.STDOUT, start_new_session=True)
            pp = psutil.Process(proc.pid)
            peak, min_avail, low, high, status = 0.0, 1e9, 0, 0, None
            try:
                while proc.poll() is None:
                    time.sleep(5)
                    rss = tree_rss(pp) / GB
                    avail = psutil.virtual_memory().available / GB
                    peak, min_avail = max(peak, rss), min(min_avail, avail)
                    low = low + 1 if avail < a.min_avail_gb else 0
                    high = high + 1 if rss > a.mem_kill_gb else 0
                    if low >= 3 or high >= 2:
                        status = "killed_memory"
                    elif time.time() - t0 > timeout_s:
                        status = "timeout"
                    if status:
                        self.kill(proc)
                        break
            except BaseException:                                          # Ctrl-C or any error in the watchdog: never leave the child running
                self.kill(proc)
                raise
            rc = proc.wait()
        if status is None:
            status = {0: "ok", 3: "time_gate", 4: "memory_precheck"}.get(rc, "failed")
        minutes = (time.time() - t0) / 60
        with open(self.task_csv, "a", newline="") as f:
            csv.writer(f).writerow([datetime.fromtimestamp(t0).strftime("%Y-%m-%d %H:%M:%S"), label, status, f"{minutes:.1f}", f"{peak:.2f}", f"{min_avail:.2f}", rc])
        self.ev(f"{status.upper():16s} {label}: {minutes:.1f} min, peak tree RSS {peak:.1f} GB, min free memory {min_avail:.1f} GB (log: {log_path.name})")
        return {"status": status, "rc": rc, "minutes": minutes, "peak": peak}

    @staticmethod
    def kill(proc):
        for sig in (signal.SIGTERM, signal.SIGKILL):
            try:
                os.killpg(proc.pid, sig)
            except ProcessLookupError:
                return
            try:
                proc.wait(timeout=15)
                return
            except subprocess.TimeoutExpired:
                continue


def valid_parquet(path):
    """A file counts as built only if it is non-empty and has a readable parquet footer (an interrupted write leaves an empty or truncated file)."""
    try:
        if path.stat().st_size == 0:
            return False
        import pyarrow.parquet as pq
        pq.read_metadata(path)
        return True
    except Exception:
        return False


def sweep_partial(r, pct):
    """Delete empty / truncated parquet files of this sample (notebook 01 treats an existing file as built, so a leftover would be used as input)."""
    for d in (INTERIM, PROCESSED):
        for f in d.glob(f"*_p{pct}.parquet"):
            if not f.name.startswith("._") and f.is_file() and not valid_parquet(f):
                f.unlink()
                r.ev(f"removed incomplete file {f.name}")


def step_done(step, pct):
    tag = f"_p{pct}"
    if step == "01":
        return all(valid_parquet(PROCESSED / f"{n}{tag}.parquet") for n in ("model_table", "panel"))
    for fam in STEP_FAMS[step]:
        spec = EXTERNAL[fam]
        sfx = tag if spec.get("suffix", True) else ""
        if not valid_parquet(PROCESSED / f"{spec.get('file', 'features_' + fam)}{sfx}.parquet"):
            return False
    return True


def phase_smoke(r):
    """Full modelling path (all four models) on the existing 5% tables: finds code errors in minutes instead of after the build, and gives a 5% timing / memory baseline."""
    r.state["phase"] = "0: smoke test (5% tables)"
    import shutil
    shutil.rmtree(PROCESSED / "45_large" / "p5", ignore_errors=True)         # force the matrices to be rebuilt, otherwise the query code is not exercised
    cmd = [PY, "-m", "src.large_model", "--pct", "5", "--built", "5", "--seeds", "42", "--mem-limit-gb", str(r.a.model_mem_gb), "--duck-mem", r.a.duck_mem_model,
           "--run-dir", str(r.dir), "--no-gate"]
    res = r.run_cmd("smoke test p5", cmd, 3600)
    ok = res["status"] == "ok"
    r.ev("smoke test passed" if ok else "SMOKE TEST FAILED: the build still runs, modelling is skipped (see the smoke_test_p5 log); fix, then rerun with --skip-build <pct>")
    return ok


def phase_build(r):
    a = r.a
    r.state["phase"] = "A: build"
    if a.skip_build:
        r.ev(f"build skipped: using tables built at {a.skip_build}%")
        r.state["built"] = a.skip_build
        return a.skip_build
    for pct in a.build_ladder:
        ok = True
        sweep_partial(r, pct)
        for step in BUILD_STEPS:
            if step_done(step, pct) and not a.rebuild:
                r.ev(f"build step {step} p{pct}: valid output exists, skipped")
                continue
            if r.remaining() < 1800:
                r.ev("not enough time left for the build")
                return None
            sweep_partial(r, pct)
            res = r.run_cmd(f"build {step} p{pct}", [PY, "-m", "src.nb_step", "--step", step, "--pct", str(pct), "--mem", str(a.duck_mem_build), "--threads", str(a.build_threads), "--out", str(r.dir)],
                            min(a.build_step_timeout_h * 3600, r.remaining() - 600))
            if res["status"] != "ok":
                ok = False
                sweep_partial(r, pct)
                r.ev(f"build at {pct}% failed in step {step} ({res['status']}) -> next smaller sample")
                break
        if ok:
            r.state["built"] = pct
            r.ev(f"build complete at {pct}%")
            return pct
    return None


def read_fits(pct):
    p = ROOT / "reports" / "large_run" / f"p{pct}" / "fits.csv"
    if not p.exists():
        return {}
    import pandas as pd
    return {(row.model, int(row.seed)): row for row in pd.read_csv(p).itertuples()}


def phase_model(r, built):
    a = r.a
    r.state["phase"] = "B: models"
    for pct in [p for p in a.model_ladder if p <= built]:
        need = MIN_START_H.get(pct, pct / 80 * 3.0) * 3600
        if r.remaining() < need:
            r.ev(f"{pct}%: only {r.remaining() / 3600:.1f} h left, needs {need / 3600:.1f} h -> skipped")
            continue
        timeout = min(ATTEMPT_MAX_H.get(pct, pct / 80 * 5.0) * 3600, r.remaining() - 300)
        cmd = [PY, "-m", "src.large_model", "--pct", str(pct), "--built", str(built), "--seeds", "42", "--deadline", str(r.deadline - 300), "--mem-limit-gb", str(a.model_mem_gb),
               "--duck-mem", a.duck_mem_model, "--run-dir", str(r.dir)]
        res = r.run_cmd(f"model p{pct} (built {built})", cmd, timeout)
        if res["status"] == "ok":
            r.state["modelled"] = pct
            return pct
        r.ev(f"model attempt at {pct}% ended with {res['status']} -> next smaller sample")
    return None


def phase_seeds(r, built, pct):
    a = r.a
    r.state["phase"] = "C: extra seeds"
    if a.no_extra_seeds:
        return
    for seed in (43, 44):
        fits = read_fits(pct)
        t = [fits[k].fit_seconds + fits[k].score_seconds for k in (("tuned_ref", 42), ("tuned_ext", 42)) if k in fits]
        need = 1.4 * sum(t) + 900 if len(t) == 2 else 3 * 3600
        if r.remaining() < need:
            r.ev(f"seed {seed}: needs about {need / 60:.0f} min, {r.remaining() / 60:.0f} min left -> skipped")
            continue
        cmd = [PY, "-m", "src.large_model", "--pct", str(pct), "--built", str(built), "--seeds", str(seed), "--models", "tuned_ref", "tuned_ext", "--deadline", str(r.deadline - 300),
               "--mem-limit-gb", str(a.model_mem_gb), "--duck-mem", a.duck_mem_model, "--run-dir", str(r.dir), "--no-gate"]
        r.run_cmd(f"seed {seed} p{pct}", cmd, r.remaining() - 300)


def report(r):
    import pandas as pd
    tasks = []
    for p in sorted(r.dir.glob("tasks_*.csv")):
        d = pd.read_csv(p)
        d["source"] = p.stem.replace("tasks_", "")
        tasks.append(d)
    lines = [f"# Run report (run {r.dir.name})", "", f"- started {datetime.fromtimestamp(r.start):%a %d %b %H:%M}, finished {datetime.now():%a %d %b %H:%M} "
             f"({(time.time() - r.start) / 3600:.1f} h of {r.a.deadline_hours} h)", f"- tables built at: {r.state['built']}%", f"- models fitted at: {r.state['modelled']}%", ""]
    if r.state["modelled"]:
        pct = r.state["modelled"]
        fits = ROOT / "reports" / "large_run" / f"p{pct}" / "fits.csv"
        if fits.exists():
            lines += ["## fitted models (validation = used for early stopping subsample / thresholds later; test numbers are preliminary, no intervals)", "", pd.read_csv(fits).round(4).to_markdown(index=False), ""]
        lines += [f"scores, matrices and models: `data/processed/45_large/p{pct}/` (load with `src.large_model.load_scores({pct})`), fit table: `reports/large_run/p{pct}/fits.csv`", ""]
    lines += ["## events", ""] + [f"- {e}" for e in r.events] + [""]
    if tasks:
        t = pd.concat(tasks, ignore_index=True)
        keep = [c for c in ("source", "start", "task", "status", "minutes", "seconds", "peak_tree_rss_gb", "peak_rss_gb", "process_peak_gb", "min_avail_gb") if c in t]
        lines += ["## runtime and memory per task (use for scaling to bigger samples)", "", t[keep].to_markdown(index=False), ""]
    (r.dir / "RUN_REPORT.md").write_text("\n".join(lines))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--deadline-hours", type=float, default=9.5, help="hard limit from the start; no new rung is started that cannot finish before it")
    ap.add_argument("--build-ladder", type=int, nargs="+", default=[60, 50, 40, 30], help="80% ran out of DuckDB memory (10 GB limit) on this 16 GB machine; start lower")
    ap.add_argument("--model-ladder", type=int, nargs="+", default=[60, 50, 40, 30])
    ap.add_argument("--skip-build", type=int, default=None, help="use tables already built at this pct")
    ap.add_argument("--rebuild", action="store_true", help="rebuild steps even if their outputs exist")
    ap.add_argument("--no-extra-seeds", action="store_true")
    ap.add_argument("--no-smoke", action="store_true", help="skip the 5% smoke test of the modelling code")
    ap.add_argument("--smoke-only", action="store_true", help="run only the 5% smoke test (about 10 min) and stop; use it to test fixes of the modelling code")
    ap.add_argument("--duck-mem-build", type=float, default=12.0, help="DuckDB memory limit (GB) inside the build notebooks (the notebooks' own default; 10 GB was too small at 60-80%)")
    ap.add_argument("--build-threads", type=int, default=4, help="DuckDB threads in the build notebooks (fewer = less simultaneous memory)")
    ap.add_argument("--duck-mem-model", default="8GB", help="DuckDB limit while streaming matrices (5 GB was too small for the unsliced queries); the connection is reset before each fit")
    ap.add_argument("--model-mem-gb", type=float, default=9.5, help="estimated Python peak above which a modelling rung is skipped (exit 4)")
    ap.add_argument("--mem-kill-gb", type=float, default=15.0)
    ap.add_argument("--min-avail-gb", type=float, default=0.7)
    ap.add_argument("--build-step-timeout-h", type=float, default=3.0)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    if a.dry_run:
        print(json.dumps(vars(a), indent=1))
        for pct in a.build_ladder:
            print(f"p{pct}: " + ", ".join(f"{s}:{'done' if step_done(s, pct) else 'todo'}" for s in BUILD_STEPS))
        return
    r = Run(a)
    try:
        smoke_ok = True if a.no_smoke else phase_smoke(r)
        if a.smoke_only:
            r.ev("smoke-only run: stopping here")
            return
        built = phase_build(r)
        if built is None:
            r.ev("no sample could be built -> stop")
        elif not smoke_ok:
            r.ev(f"tables are built at {built}%, but the smoke test failed -> no modelling")
        else:
            modelled = phase_model(r, built)
            if modelled is None:
                r.ev("no modelling rung finished -> stop")
            else:
                phase_seeds(r, built, modelled)
    except BaseException as e:                                              # report even on unexpected errors / Ctrl-C
        r.ev(f"orchestrator stopped: {type(e).__name__}: {e}")
    finally:
        r.state["phase"] = "finished"
        r.ev("finished")
        report(r)
    print(f"\n=============== DONE. Read {r.dir / 'RUN_REPORT.md'} ===============")


if __name__ == "__main__":
    main()
