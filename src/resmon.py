"""Runtime and memory tracking for long runs (large-sample run, notebooks 45+).

Tracker samples the resident memory (RSS) of this process tree and the free system memory every few seconds into a csv, and records one row per task
(seconds, peak RSS during the task, process peak so far, minimum free system memory). Use as
    tr = Tracker(run_dir, tag="model_p80")
    with tr.task("fit tuned_ref s42", rows=1_900_000):
        ...
Peak values come from sampling (interval seconds), so very short spikes can be missed; `process_peak_gb` (ru_maxrss) is exact for the Python process itself.
"""
import csv
import json
import os
import resource
import sys
import threading
import time
from contextlib import contextmanager
from pathlib import Path

import psutil

GB = 1024 ** 3


def tree_rss(proc=None):
    """Resident memory (bytes) of a process and all its children (kernels, workers)."""
    proc = proc or psutil.Process(os.getpid())
    try:
        procs = [proc] + proc.children(recursive=True)
    except psutil.Error:
        return 0
    total = 0
    for p in procs:
        try:
            total += p.memory_info().rss
        except psutil.Error:
            pass
    return total


def self_peak_gb():
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss          # bytes on macOS, kilobytes on Linux
    return (r if sys.platform == "darwin" else r * 1024) / GB


class Tracker:
    def __init__(self, out_dir, interval=5.0, tag="run"):
        self.dir = Path(out_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.proc = psutil.Process(os.getpid())
        self.interval = interval
        self.label = "idle"
        self.cur_peak = 0.0
        self.cur_min_avail = 1e9
        self.lock = threading.Lock()
        self.t0 = time.time()
        self.res_path = self.dir / f"resources_{tag}.csv"
        self.task_path = self.dir / f"tasks_{tag}.csv"
        for path, header in ((self.res_path, ["time", "elapsed_s", "task", "rss_gb", "avail_gb", "swap_used_gb"]),
                             (self.task_path, ["start", "task", "seconds", "peak_rss_gb", "end_rss_gb", "process_peak_gb", "min_avail_gb", "info"])):
            if not path.exists():
                with open(path, "w", newline="") as f:
                    csv.writer(f).writerow(header)
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _sample(self):
        rss = tree_rss(self.proc) / GB
        avail = psutil.virtual_memory().available / GB
        swap = psutil.swap_memory().used / GB
        with self.lock:
            self.cur_peak = max(self.cur_peak, rss)
            self.cur_min_avail = min(self.cur_min_avail, avail)
            label = self.label
        with open(self.res_path, "a", newline="") as f:
            csv.writer(f).writerow([time.strftime("%H:%M:%S"), f"{time.time() - self.t0:.0f}", label, f"{rss:.2f}", f"{avail:.2f}", f"{swap:.2f}"])
        return rss

    def _loop(self):
        while not self._stop.wait(self.interval):
            try:
                self._sample()
            except Exception:
                pass

    @contextmanager
    def task(self, label, **info):
        start = time.time()
        with self.lock:
            self.label, self.cur_peak, self.cur_min_avail = label, 0.0, 1e9
        self._sample()
        try:
            yield
        finally:
            end_rss = self._sample()
            with self.lock:
                peak, min_avail = self.cur_peak, self.cur_min_avail
                self.label = "idle"
            with open(self.task_path, "a", newline="") as f:
                csv.writer(f).writerow([time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(start)), label, f"{time.time() - start:.1f}", f"{peak:.2f}", f"{end_rss:.2f}",
                                        f"{self_peak_gb():.2f}", f"{min_avail:.2f}", json.dumps(info, default=str)])

    def close(self):
        self._stop.set()
