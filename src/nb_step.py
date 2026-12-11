"""Execute ONE notebook of run_all.py with SAMPLE_PCT (and the DuckDB memory limit) overwritten; the executed copy is saved in --out.

Run from the project root:  python -m src.nb_step --step 01 --pct 80 --mem 10 --out runs/large_xxx
Reuses run_all.NOTEBOOKS / set_param, so the source notebooks are not changed. Exists as a separate process so that the orchestrator can kill it (timeout, memory).
"""
import argparse
import re
import sys
import time
from pathlib import Path

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import run_all  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", required=True, choices=list(run_all.NOTEBOOKS))
    ap.add_argument("--pct", type=int, required=True)
    ap.add_argument("--mem", type=float, default=10.0, help="DuckDB memory limit in GB (notebooks default to 12GB)")
    ap.add_argument("--threads", type=int, default=4, help="fewer threads = fewer large intermediate states at the same time (notebooks default to 8)")
    ap.add_argument("--keep-order", action="store_true", help="do not add SET preserve_insertion_order=false")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    path = run_all.NB_DIR / run_all.NOTEBOOKS[a.step]
    nb = nbformat.read(path, as_version=4)
    run_all.set_param(nb, "SAMPLE_PCT", a.pct)
    pat = re.compile(r'MEMORY,\s*THREADS\s*=\s*"[^"]*",\s*\d+')
    n_mem = n_order = 0
    for cell in nb.cells:
        if cell.cell_type == "code":
            cell.source, k = pat.subn(f'MEMORY, THREADS = "{a.mem:g}GB", {a.threads}', cell.source)
            n_mem += k
            if not a.keep_order:                                   # DuckDB's own advice against out-of-memory errors in COPY: row order of the written parquet is irrelevant
                old = 'con.execute(f"SET threads={THREADS}")'
                if old in cell.source:
                    cell.source = cell.source.replace(old, old + '\ncon.execute("SET preserve_insertion_order=false")')
                    n_order += 1
    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{path.stem}__{a.pct}.ipynb"
    print(f"START {path.name} SAMPLE_PCT={a.pct} duckdb_memory={a.mem:g}GB threads={a.threads} (memory line replaced {n_mem}x, insertion-order off in {n_order} cell(s))", flush=True)
    t0 = time.time()
    client = NotebookClient(nb, timeout=None, kernel_name="python3", resources={"metadata": {"path": str(run_all.NB_DIR)}})
    try:
        client.execute()
        print(f"OK {path.name} ({(time.time() - t0) / 60:.1f} min)", flush=True)
    except BaseException as e:
        print(f"FAIL {path.name} after {(time.time() - t0) / 60:.1f} min: {type(e).__name__}: {str(e)[-800:]}", flush=True)
        raise
    finally:
        nbformat.write(nb, out)


if __name__ == "__main__":
    main()
