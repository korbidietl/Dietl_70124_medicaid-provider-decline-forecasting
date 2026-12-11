"""Central path definitions. Import from here; never hard-code paths in notebooks."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Raw data may live elsewhere (e.g. synced Google Drive "Medicaid/").
# Override with: export MEDICAID_DATA_DIR=/path/to/Medicaid
RAW = Path(os.environ.get("MEDICAID_DATA_DIR", ROOT / "data" / "raw"))
INTERIM = ROOT / "data" / "interim"
PROCESSED = ROOT / "data" / "processed"
SAMPLES = ROOT / "data" / "samples"
SCHEMAS = ROOT / "data" / "schemas"

SUMMARIES = ROOT / "reports" / "summaries"
FIGURES = ROOT / "reports" / "figures"
TABLES = ROOT / "reports" / "tables"

SEED = 42
