"""Execute notebooks from the command line, with parameter lines overwritten in memory.

    python run_all.py --pct 5 --steps 01 03 04 05 06 07 08 09        # panel and feature tables of the 5% sample
    python run_all.py --pct 5 --steps 10 11 12                       # baseline and models
    python run_all.py --steps 38                                     # thesis figures
    python run_all.py --pct 5 --steps 11 --set N_BOOT=50             # override any other parameter line

Step ids are the number prefixes of the files in notebooks/ (01, 02, ... 38). Notebooks run inside notebooks/ with the
kernel `python3`, in the order given, and write their own results to data/ and reports/. Executed copies are not saved.
"""
import argparse
import ast
import re
import sys
import time
from pathlib import Path

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parent
NB_DIR = ROOT / "notebooks"
NOTEBOOKS = {p.name.split("_")[0]: p.name for p in sorted(NB_DIR.glob("[0-9]*.ipynb"))}


def set_param(nb, name, value, must=True):
    """Overwrite the line `NAME = ...  # comment` (at the start of a line) in a code cell, keeping the comment."""
    pattern = re.compile(rf"^({name}[ \t]*=(?!=)[ \t]*)([^#\n]*?)([ \t]*(?:#.*)?)$", re.M)
    hits = 0
    for cell in nb.cells:
        if cell.cell_type == "code":
            cell.source, n = pattern.subn(lambda m: f"{m.group(1)}{value!r}{m.group(3)}", cell.source)
            hits += n
    if hits != 1 and (must or hits > 1):
        raise ValueError(f"parameter {name}: expected exactly 1 line, found {hits}")


def run_notebook(step, params):
    path = NB_DIR / NOTEBOOKS[step]
    nb = nbformat.read(path, as_version=4)
    for name, value in params.items():
        set_param(nb, name, value, must=False)
    print(f"START {path.name} {params}", flush=True)
    t0 = time.time()
    NotebookClient(nb, timeout=None, kernel_name="python3", resources={"metadata": {"path": str(NB_DIR)}}).execute()
    print(f"OK    {path.name} ({(time.time() - t0) / 60:.1f} min)", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pct", type=int, help="share of providers in percent (SAMPLE_PCT); samples are nested: 5 within 20 within 50")
    ap.add_argument("--steps", nargs="+", required=True, choices=list(NOTEBOOKS), help="notebook ids, executed in the given order")
    ap.add_argument("--set", nargs="*", default=[], metavar="NAME=VALUE", help="extra parameter overrides, e.g. N_BOOT=50")
    args = ap.parse_args()
    params = {"SAMPLE_PCT": args.pct} if args.pct is not None else {}
    for item in args.set:
        name, value = item.split("=", 1)
        params[name] = ast.literal_eval(value)
    for step in args.steps:
        run_notebook(step, params)


if __name__ == "__main__":
    sys.exit(main())
