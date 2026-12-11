"""Notebook 53: sanity check of the unit definition (servicing NPI; billing NPI as fallback). Descriptive, nothing is modelled.

Assumption of the thesis: a cell without servicing NPI is a clinician who bills under his or her own NPI (billing NPI = servicing NPI).
Check: for the billing NPIs that have cells without servicing NPI ("billing-only cells"), how many also appear in other cells with servicing NPIs that differ from the billing NPI?
  - none: consistent with the assumption (the billing NPI never identifies other clinicians);
  - one or more: the billing NPI is also a group or organisation with other servicing NPIs, so the billing-only cells may hold the activity of several clinicians.
Cells (billing NPI x servicing NPI x HCPCS code x month) of the HCPCS file, whole file up to the data end; columns of interim/spending.parquet: billing_npi, servicing_npi, claim_lines, month.
"""
import duckdb
import pandas as pd

DATA_END = "2024-10-01"


def _q(sql, tmp_dir=None):
    err = None
    for threads in (4, 1, 1):          # DuckDB 2.0 sometimes fails once with an internal error: retry
        try:
            con = duckdb.connect()
            con.execute(f"PRAGMA threads={threads}")
            if tmp_dir:
                con.execute(f"PRAGMA temp_directory='{tmp_dir}'")
            return con.execute(sql).df()
        except Exception as e:  # noqa: BLE001
            err = e
    raise err


def billing_only_check(spending, tmp_dir=None):
    d = _q(f"""
        WITH b AS (
          SELECT billing_npi,
                 COUNT(*) AS cells,
                 COUNT(*) FILTER (WHERE servicing_npi IS NULL) AS cells_billing_only,
                 SUM(claim_lines) FILTER (WHERE servicing_npi IS NULL) AS lines_billing_only,
                 SUM(claim_lines) AS lines,
                 COUNT(DISTINCT servicing_npi) FILTER (WHERE servicing_npi IS NOT NULL AND servicing_npi <> billing_npi) AS n_other_servicing
          FROM read_parquet('{spending}')
          WHERE billing_npi IS NOT NULL AND month <= DATE '{DATA_END}'
          GROUP BY billing_npi)
        SELECT billing_npi, cells, cells_billing_only, COALESCE(lines_billing_only, 0) AS lines_billing_only, lines, n_other_servicing FROM b""", tmp_dir)
    total = pd.Series({"billing NPIs": len(d), "cells": d.cells.sum(), "cells without servicing NPI": d.cells_billing_only.sum(), "claim lines": d.lines.sum(),
                       "claim lines in cells without servicing NPI": d.lines_billing_only.sum()})
    overall = pd.DataFrame({"value": total, "share": [None, None, d.cells_billing_only.sum() / d.cells.sum(), None, d.lines_billing_only.sum() / d.lines.sum()]})
    h = d[d.cells_billing_only > 0].copy()
    h["group"] = pd.cut(h.n_other_servicing, [-1, 0, 1, 4, 10 ** 9], labels=["no other servicing NPI", "1 other servicing NPI", "2 to 4 other servicing NPIs", "5 or more other servicing NPIs"])
    out = h.groupby("group", observed=False).agg(billing_NPIs=("billing_npi", "size"), billing_only_cells=("cells_billing_only", "sum"), billing_only_lines=("lines_billing_only", "sum")).reset_index()
    out["share of billing NPIs"] = out.billing_NPIs / out.billing_NPIs.sum()
    out["share of billing-only cells"] = out.billing_only_cells / out.billing_only_cells.sum()
    out["share of billing-only claim lines"] = out.billing_only_lines / out.billing_only_lines.sum()
    return overall, out
