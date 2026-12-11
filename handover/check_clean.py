"""Static check of the cleaned project (reads files only; no notebook or analysis code is executed).

    python3 -I handover/check_clean.py            # run from the project root of the COPY
    python3 -I handover/check_clean.py <root>     # or give the root

Prints FAIL lines (must be fixed), WARN lines (review by hand) and a summary. Exit code 1 if any FAIL.
"""
import ast
import json
import re
import sys
from pathlib import Path

ROOT = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else Path.cwd()

KEEP_NB = """01 02 05 06 07 08 09 11 12 14 16 17 18 20 22 23 24 24b 25 26 27 28 29 30 32 33 34 35 36 37 40 44 45 46 48 49 50 51 52 53""".split()
CUT_NB = """00 03 04 10 13 15 19 21 31 38 39 41 42 43 47""".split()
KEEP_SRC = """__init__ ablation_groups billing_only_check code_level context_checks covid_adjust covid_windows decomp_checks decomposition descriptives eval_report event_study
event_study_alt feature_catalog feature_map featuresets final_run imbalance imbalance_ext imbalance_pipeline label48 large_eval large_model modeling nb_step outcome_categories
outcome_sensitivity paths pause_label reporting_audit resmon sample_composition sector_eda strengths summarize target_eda thesis_figs thesis_style timing_checks""".split()
TOP_ALLOWED = {"README.md", "LICENSE", "requirements.txt", ".gitignore", "run_all.py", "run_large.py", "notebooks", "src", "data", "reports", "handover"}
FORBIDDEN = re.compile(r"Claude|CLAUDE|supervisor|advisor|Qiwei|feedback|\bD-0\d\d\b|research_log|decisions\.md|topic_derivation|docs/|graphify|PyCharm", re.I)
CUT_REF = re.compile(r"\bnotebooks? (?:%s)\b|\b(?:%s)_[a-z_]+\.ipynb" % ("|".join(CUT_NB), "|".join(CUT_NB)), re.I)
CUT_MODS = ("alt_label", "consistency", "label_check", "pause_model", "pred_event_study", "sampling")

fails, warns = [], []


def fail(msg):
    fails.append(msg)
    print("FAIL", msg)


def warn(msg):
    warns.append(msg)
    print("WARN", msg)


def cells(nb):
    for c in nb["cells"]:
        yield c["cell_type"], ("".join(c["source"]) if isinstance(c["source"], list) else c["source"]), c


# ---- 1. top level and stray files
for p in sorted(ROOT.iterdir()):
    if p.name not in TOP_ALLOWED:
        fail(f"top level: unexpected entry {p.name}")
if (ROOT / ".git").exists():
    warn(".git present (remove it if the history is not to be handed over)")
for p in ROOT.rglob("*"):
    rel = p.relative_to(ROOT)
    if any(part in (".git", "handover") for part in rel.parts):
        continue
    if p.name in (".DS_Store",) or p.name.startswith("._") or "__pycache__" in rel.parts or ".ipynb_checkpoints" in rel.parts:
        fail(f"system / cache file: {rel}")
    elif p.is_file() and p.suffix.lower() in (".parquet", ".zip", ".csv", ".xlsx", ".png", ".pdf", ".md", ".json", ".log") and rel.parts[0] in ("data", "reports", "notebooks", "src") and p.name != ".gitkeep":
        fail(f"data / result file that should not be shipped: {rel}")
    elif p.is_file() and p.stat().st_size > 5_000_000:
        fail(f"large file ({p.stat().st_size / 1e6:.0f} MB): {rel}")
for d in ("data/raw", "data/interim", "data/processed", "reports/summaries", "reports/tables", "reports/figures", "reports/figures_thesis"):
    if not (ROOT / d / ".gitkeep").exists():
        fail(f"missing folder skeleton: {d}/.gitkeep")

# ---- 2. notebooks
nbdir = ROOT / "notebooks"
present = {p.name.split("_")[0]: p for p in sorted(nbdir.glob("[0-9]*.ipynb"))} if nbdir.exists() else {}
for k in KEEP_NB:
    if k not in present:
        fail(f"notebook {k} missing")
for k in present:
    if k not in KEEP_NB:
        fail(f"notebook {k} ({present[k].name}) is not on the keep list")
for other in sorted(q for q in nbdir.glob("*.ipynb") if not q.name.startswith("._")) if nbdir.exists() else []:
    if other.name.split("_")[0] not in KEEP_NB:
        fail(f"extra notebook file: {other.name}")
for k, p in present.items():
    nb = json.load(open(p, encoding="utf-8"))
    md = [s for t, s, _ in cells(nb) if t == "markdown"]
    if len(md) > 1:
        fail(f"{p.name}: {len(md)} markdown cells (allowed: one title line)")
    if md and (len(md[0].strip().splitlines()) != 1 or not md[0].lstrip().startswith("#")):
        fail(f"{p.name}: the markdown cell must be a single title line starting with '#'")
    for t, s, c in cells(nb):
        if t == "code":
            if c.get("outputs"):
                fail(f"{p.name}: executed output present")
            if c.get("execution_count") is not None:
                fail(f"{p.name}: execution_count not cleared")
            code = "\n".join(l for l in s.splitlines() if not l.lstrip().startswith(("%", "!")))
            try:
                ast.parse(code)
            except SyntaxError as e:
                fail(f"{p.name}: code cell does not parse ({e.msg}, line {e.lineno})")
        if FORBIDDEN.search(s):
            fail(f"{p.name}: forbidden word in a {t} cell: {FORBIDDEN.search(s).group(0)!r}")
        if CUT_REF.search(s):
            fail(f"{p.name}: reference to a removed notebook: {CUT_REF.search(s).group(0)!r}")
        if t == "code":
            for m in re.finditer(r"""(["'])((?:(?!\1).){80,})\1""", s):      # long string literals: possible prose in results
                lit = m.group(2)
                if len(lit.split()) >= 12 and re.search(r"[a-z]{3,} [a-z]{3,} [a-z]{3,}", lit) and not re.search(r"SELECT|FROM |CREATE|WHERE|\{\w+\}", lit):
                    warn(f"{p.name}: long text literal (prose in results?): {lit[:80]}...")
                    break

# ---- 3. src modules
src = ROOT / "src"
mods = {p.stem for p in src.glob("*.py") if not p.name.startswith("._")} if src.exists() else set()
for m in KEEP_SRC:
    if m not in mods:
        fail(f"src/{m}.py missing")
for m in mods - set(KEEP_SRC):
    fail(f"src/{m}.py is not on the keep list")
for p in sorted(q for q in src.glob("*.py") if not q.name.startswith("._")) if src.exists() else []:
    txt = p.read_text(encoding="utf-8")
    try:
        ast.parse(txt)
    except SyntaxError as e:
        fail(f"src/{p.name}: does not parse ({e.msg}, line {e.lineno})")
    if FORBIDDEN.search(txt):
        for i, line in enumerate(txt.splitlines(), 1):
            if FORBIDDEN.search(line):
                fail(f"src/{p.name}:{i}: forbidden word {FORBIDDEN.search(line).group(0)!r}: {line.strip()[:90]}")
    if CUT_REF.search(txt):
        fail(f"src/{p.name}: reference to a removed notebook: {CUT_REF.search(txt).group(0)!r}")
    for line in txt.splitlines():
        mm = re.match(r"\s*from (?:src\.|\.)(\w+) import|\s*from src import (.+)|\s*from \. import (.+)", line)
        if mm:
            names = [mm.group(1)] if mm.group(1) else [x.strip().split(" as ")[0] for x in (mm.group(2) or mm.group(3)).split(",")]
            for n in names:
                if n in CUT_MODS:
                    fail(f"src/{p.name}: imports removed module {n}")
for k, p in present.items():
    nb = json.load(open(p, encoding="utf-8"))
    code = "\n".join(s for t, s, _ in cells(nb) if t == "code")
    for m in CUT_MODS:
        if re.search(rf"from src import .*\b{m}\b|from src\.{m} import", code):
            fail(f"{p.name}: imports removed module {m}")
for p in (ROOT / "run_all.py", ROOT / "run_large.py"):
    if p.exists():
        txt = p.read_text(encoding="utf-8")
        if FORBIDDEN.search(txt):
            fail(f"{p.name}: forbidden word {FORBIDDEN.search(txt).group(0)!r}")
        if re.search(r"\b(03|04|10|13|15)_\w+\.ipynb", txt):
            fail(f"{p.name}: lists a removed notebook")
    else:
        fail(f"{p.name} missing")

# ---- 4. README and requirements
readme = ROOT / "README.md"
if not readme.exists():
    fail("README.md missing")
else:
    r = readme.read_text(encoding="utf-8")
    for k in KEEP_NB:
        if not re.search(rf"`{k}[_`]|`{k}\b|\b{k}\b", r):
            warn(f"README does not mention notebook {k}")
    if "USER:" in r or "TODO" in r:
        warn("README still contains a USER / TODO placeholder")
req = ROOT / "requirements.txt"
if req.exists():
    names = {re.split(r"[<>=!~ ]", l.strip())[0].lower() for l in req.read_text().splitlines() if l.strip() and not l.startswith("#")}
    for must in ("lightgbm", "optuna", "imbalanced-learn", "scipy", "psutil", "xgboost", "duckdb"):
        if must not in names:
            fail(f"requirements.txt lacks {must}")

print(f"\n{len(fails)} FAIL, {len(warns)} WARN  (root: {ROOT})")
sys.exit(1 if fails else 0)
