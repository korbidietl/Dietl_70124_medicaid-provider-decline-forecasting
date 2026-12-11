"""Write compact result tables to reports/summaries/<name>.md (one markdown file per call of save_summary)."""
from pathlib import Path

import pandas as pd

from .paths import SUMMARIES


def save_summary(name: str, *, df: pd.DataFrame | None = None, text: str = "",
                 max_rows: int = 25, describe: bool = True) -> Path:
    parts = [f"# {name}"]
    if text:
        parts.append(text.strip())
    if df is not None:
        parts.append(f"shape: {df.shape}")
        nulls = (df.isna().mean() * 100).round(1)
        parts.append("## dtypes / null %\n" + pd.DataFrame(
            {"dtype": df.dtypes.astype(str), "null_%": nulls}).head(60).to_markdown())
        if describe:
            parts.append("## describe\n" + df.describe(include="all").T.head(60).round(3).to_markdown())
        parts.append(f"## head({max_rows})\n" + df.head(max_rows).to_markdown(index=False))
    out = SUMMARIES / f"{name}.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n\n".join(parts) + "\n")
    print(f"summary -> {out.relative_to(out.parents[2])}")
    return out
