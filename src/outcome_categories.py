"""Suppression-aware outcome categories of the decline rows (notebook 35).

Rule-based classification of the decline rows (y = 1) into three categories, using only quantities that can be computed from the data (notebook 34):
  (a) observed decline                       none of the criteria below applies
  (b) potentially reporting-affected         C1 baseline exposure: >= 40% of the baseline year's claim lines sit in cells below 24 lines (a true 50% decline would then
                                                 already be published as a drop of 70% or more), OR
                                             C2 fade near the floor: activity stays at zero in t+4..t+6 and the last published month (t..t+3) is below 50% of baseline with
                                                 at most 24 claim lines per published cell
  (c) unresolved                             not (b), and one of: C3 intermittent baseline (< 12 active months in the baseline year, so a gap is not unusual for this
                                                 clinician); C4 temporary: activity at zero in t+4..t+6 but published claims reappear in t+7..t+12 (only where the 6 months are
                                                 observable); C0 no HCPCS cells in the baseline year (cell structure unknown, e.g. only NDC lines)
Precedence: (b) before (c) before (a). Non-decline rows keep no category (suppression can only lower the reported activity, so it cannot turn a decline into a non-decline).
Scenarios for the sensitivity analysis:
  S0 original label | S1 robust-baseline rows only (no C1, no C0; independent of the outcome) | S2 ambiguous declines (b, c) removed from the evaluation set |
  S3 ambiguous declines relabelled as non-declines (worst case) | S4 = S1 and S2 (strict)
"""
import duckdb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.target_eda import C

CATS = {"a": "(a) observed decline", "b": "(b) potentially reporting-affected", "c": "(c) unresolved"}
EXPOSURE, NEAR_FLOOR, FADE_RATIO = 0.4, 24, 0.5


def add_reappearance(panel_path, d):
    con = duckdb.connect()
    con.register("rows_df", d[["provider_id", "month"]])
    q = con.execute(f"""WITH q AS (SELECT provider_id, month, SUM(cl_total) OVER wf AS later12, COUNT(*) OVER wf AS n_later
                                   FROM read_parquet('{panel_path}') WINDOW wf AS (PARTITION BY provider_id ORDER BY month ROWS BETWEEN 7 FOLLOWING AND 12 FOLLOWING))
                        SELECT q.* FROM rows_df r JOIN q USING (provider_id, month)""").df()
    q["month"] = pd.to_datetime(q.month)
    return d.merge(q, on=["provider_id", "month"], how="left")


def classify(d):
    d = d.copy()
    pos = d.y.values == 1
    zero_late = ((d.l4 == 0) & (d.l5 == 0) & (d.l6 == 0)).values
    last_k = np.select([(d.l3 > 0).values, (d.l2 > 0).values, (d.l1 > 0).values], [3, 2, 1], default=0)
    L = np.choose(last_k, [d.lines.values.astype(float), d.l1.values.astype(float), d.l2.values.astype(float), d.l3.values.astype(float)])
    Cc = np.choose(last_k, [d.n_cells.values.astype(float), d.c1.values.astype(float), d.c2.values.astype(float), d.c3.values.astype(float)])
    ratio_last = L / d.l_base.replace(0, np.nan).values
    cell_last = L / np.where(Cc > 0, Cc, np.nan)
    d["c1_exposure"] = (d.v24 >= EXPOSURE).values
    d["c2_fade_floor"] = pos & zero_late & (ratio_last < FADE_RATIO) & (cell_last <= NEAR_FLOOR)
    d["c3_intermittent"] = (d.active_12 < 12).values if "active_12" in d else False
    d["c4_temporary"] = pos & zero_late & (d.n_later == 6).values & (d.later12 > 0).values
    d["c0_no_cells"] = d.v24.isna().values
    b = (d.c1_exposure | d.c2_fade_floor).values
    c = (d.c0_no_cells | d.c3_intermittent | d.c4_temporary).values
    d["cat"] = np.where(~pos, "", np.where(b, "b", np.where(c, "c", "a")))
    d["zero_late"] = zero_late
    return d


def category_tables(d):
    pos = d[d.y == 1]
    out = {}
    t = pos.groupby(["split", "cat"]).size().unstack(fill_value=0)
    t.columns = [CATS[c] for c in t.columns]
    t["all"] = t.sum(axis=1)
    sh = t.div(t["all"], axis=0)
    all_row = pos.groupby("cat").size()
    out["by_split"] = pd.concat([t, (sh.drop(columns="all") * 100).add_suffix(" %")], axis=1)
    out["overall"] = pd.DataFrame({"decline rows": all_row.rename(index=CATS), "share": (all_row / all_row.sum()).rename(index=CATS)})
    crit = {"C1 baseline exposure (>= 40% of baseline lines in cells < 24)": pos.c1_exposure, "C2 fade near the floor (zero in t+4..t+6, last month < 50% of baseline, <= 24 lines per cell)": pos.c2_fade_floor,
            "C3 intermittent baseline (< 12 active months)": pos.c3_intermittent, "C4 temporary (reappears in t+7..t+12; observable origins only)": pos.c4_temporary,
            "C0 no HCPCS cells in the baseline year": pos.c0_no_cells}
    out["criteria"] = pd.DataFrame({"share of decline rows": {k: float(v.mean()) for k, v in crit.items()}, "decline rows": {k: int(v.sum()) for k, v in crit.items()}})
    out["reappearance_observable"] = pd.DataFrame({"share of disappearing decline rows with observable t+7..t+12": [float(((pos.n_later == 6) & pos.zero_late).sum() / max(pos.zero_late.sum(), 1))]})
    out["by_band"] = (pd.crosstab(pos.band, pos.cat, normalize="index") * 100).rename(columns=CATS).round(1).join(pos.groupby("band", observed=True).size().rename("decline rows"))
    out["first_origin"] = (pd.crosstab(pos.onset.map({True: "first-origin rows", False: "continuation rows"}), pos.cat, normalize="index") * 100).rename(columns=CATS).round(1).join(
        pos.onset.map({True: "first-origin rows", False: "continuation rows"}).value_counts().rename("decline rows"))
    lost = (d.cl_mean_12 * (1 - d.ratio_fut_base)).clip(lower=0).fillna(0) * d.y
    lv = lost.groupby(d.cat).sum()
    lv = lv[lv.index != ""]
    out["lost_volume"] = pd.DataFrame({"share of lost volume": (lv / lv.sum()).rename(index=CATS)})
    return out


def scenarios(d, split="test"):
    x = d[d.split == split]
    amb = ((x.y == 1) & x.cat.isin(["b", "c"])).values
    robust = (~x.c1_exposure & ~x.c0_no_cells).values
    y = x.y.values
    sets = {"S0 original label": (np.ones(len(x), bool), y), "S1 robust-baseline rows only (no C1, no C0)": (robust, y), "S2 ambiguous declines (b, c) removed": (~amb, y),
            "S3 ambiguous declines relabelled as non-declines": (np.ones(len(x), bool), np.where(amb, 0, y)), "S4 robust-baseline rows and ambiguous declines removed": (robust & ~amb, y)}
    rows = []
    for name, (m, yy) in sets.items():
        rows.append({"scenario": name, "rows": int(m.sum()), "share of test rows": m.mean(), "positives": int(yy[m].sum()), "share of original positives": yy[m].sum() / y.sum(), "prevalence": yy[m].mean()})
    return pd.DataFrame(rows)


def plot_categories(tabs, path):
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.4))
    cols = [C["aqua"], C["orange"], C["grey"]]
    a = ax[0]
    t = tabs["by_split"]
    pct = t[[f"{CATS[c]} %" for c in "abc"]]
    bottom = np.zeros(len(pct))
    for c, col in zip("abc", cols):
        a.bar(range(len(pct)), pct[f"{CATS[c]} %"], bottom=bottom, color=col, label=CATS[c])
        bottom += pct[f"{CATS[c]} %"].values
    a.set(xticks=range(len(pct)), xticklabels=pct.index, title="Decline rows by category and split", ylabel="% of decline rows")
    a.legend(fontsize=7, loc="lower right")
    a = ax[1]
    b = tabs["by_band"]
    bottom = np.zeros(len(b))
    for c, col in zip("abc", cols):
        a.bar(range(len(b)), b[CATS[c]], bottom=bottom, color=col)
        bottom += b[CATS[c]].values
    a.set(xticks=range(len(b)), xticklabels=b.index, title="By baseline size (claim lines / month)", xlabel="baseline claim lines per month")
    a = ax[2]
    k = tabs["criteria"]["share of decline rows"] * 100
    a.barh(range(len(k)), k.values, color=C["blue"])
    a.set(yticks=range(len(k)), yticklabels=[s.split(" (")[0] for s in k.index], title="Share of decline rows meeting each criterion", xlabel="% of decline rows")
    a.invert_yaxis()
    fig.text(0.01, -0.03, "5% sample, model table, all splits. (b): C1 or C2; (c): not (b) and C0, C3 or C4; (a): none.", fontsize=8, color="#444")
    fig.tight_layout()
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
