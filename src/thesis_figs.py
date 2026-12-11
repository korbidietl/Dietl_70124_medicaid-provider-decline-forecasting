"""The thesis figures in base R look (style: src/thesis_style.py). One function per working figure; every panel of a figure is saved as its own file (PNG 600 dpi + PDF) in
reports/figures_thesis/, named <working figure name>__<panel>. Nothing is refitted: the figures are drawn from the stored tables (reports/tables/*.csv); the two figures whose data are not stored
as tables (06_2_monthly, the last-cell histogram of 34_reporting_audit) are recomputed once from the interim data and cached as csv.
`run_all` runs every figure in its own try / except, so one failure does not stop the others; every figure goes through the layout guard (overlapping text, text outside the box, legend on data).
"""
import re
import traceback
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle
from matplotlib.ticker import FuncFormatter, NullFormatter

from src import thesis_style as ts

G, INK = ts.GREY, ts.INK
MID_GREY = "#7F7F7F"


def dash(s):
    return str(s).replace("-", "–")


class Ctx:
    def __init__(self, tables, interim, processed, out):
        self.tables, self.interim, self.processed, self.out = Path(tables), Path(interim), Path(processed), Path(out)
        self.manifest = []

    def csv(self, name, **kw):
        return pd.read_csv(self.tables / name, **kw)

    def emit(self, stem, fig, ax, fixed=False):
        ts.finish(ax)
        notes = ts.guard(fig, ax)
        paths = ts.save(fig, stem, self.out, tight=not fixed)
        self.manifest.extend({"figure": stem, "file": p.name, "layout": "; ".join(notes) if notes else "clean"} for p in paths)
        print(f"{stem} -> {', '.join(p.name for p in paths)} | {'; '.join(notes) if notes else 'layout clean'}")
        if any(n.startswith(("overlapping", "text")) for n in notes):
            print("   WARNING: check this figure by eye")


def _hline(ax, y, ls="dotted"):
    ts._ignore(ax.axhline(y, color=INK, lw=0.8, ls=ts.LS[ls], zorder=1))


# ---------------------------------------------------------------------------------------------------------------------
# 34_reporting_audit: four panels
# ---------------------------------------------------------------------------------------------------------------------
def cell_last_hist(c):
    """histogram of claim lines per published cell in the last published month of first-origin declines that stay at zero in t+4..t+6 (log bins 12..400); recomputed once with the cell audit."""
    p = c.tables / "34_cell_last_hist.csv"
    if p.exists():
        return pd.read_csv(p)
    from src import reporting_audit as ra
    from src.paths import INTERIM, PROCESSED
    res = ra.cell_audit(INTERIM / "spending.parquet", PROCESSED / "panel_p5.parquet", PROCESSED / "model_table_p5.parquet", PROCESSED / "model_table_any_p5.parquet", 5,
                        tmp_dir=INTERIM / "duckdb_tmp")
    v = res["disappearing"].cell_last.dropna().clip(upper=400)
    edges = np.logspace(np.log10(12), np.log10(400), 41)
    n, _ = np.histogram(v, bins=edges)
    h = pd.DataFrame({"left": edges[:-1], "right": edges[1:], "declines": n})
    h.to_csv(p, index=False)
    return h


def fig_34(c):
    b, e, p = c.csv("34_cell_by_band.csv"), c.csv("34_cell_by_exposure.csv"), c.csv("34_cell_profile.csv")
    fig, ax = ts.new_figure()
    x = np.arange(len(b))
    ts.bars(ax, x - 0.2, b["decline rate"] * 100, 0.38, G["light"])
    ts.bars(ax, x + 0.2, b["full-stop rate (y_exit)"] * 100, 0.38, G["dark"])
    ax.set_xticks(x)
    ax.set_xticklabels([dash(s) for s in b.band])
    ax.set_xlim(-0.6, len(b) - 0.4)
    ts.set_yrange(ax, float((b["decline rate"] * 100).max()))
    ax.set_xlabel("Baseline claim lines per month")
    ax.set_ylabel("% of clinician-months")
    ts.legend_items(ax, [ts.patch(G["light"]), ts.patch(G["dark"])], ["Decline rate", "No published claims in t+1..t+6"], ncol=1)
    c.emit("34_reporting_audit__a_decline_by_size", fig, ax)

    fig, ax = ts.new_figure()
    x = np.arange(len(e))
    ts.bars(ax, x, e["decline rate"] * 100, 0.62, G["light"])
    ax.set_xticks(x)
    ax.set_xticklabels([dash(s) for s in e.vbin])
    ax.set_xlim(-0.6, len(e) - 0.4)
    ts.set_yrange(ax, float((e["decline rate"] * 100).max()))
    ax.set_xlabel("Share of baseline claim lines in cells below 24 lines")
    ax.set_ylabel("Decline rate (%)")
    c.emit("34_reporting_audit__b_decline_by_exposure", fig, ax)

    fig, ax = ts.new_figure()
    spec = [("first-origin declines", "reported lines / baseline", dict(ls="solid", marker="o", filled=True), "Declines: reported claim lines"),
            ("first-origin declines", "published cells / baseline", dict(ls="solid", marker="s", filled=False), "Declines: published cells"),
            ("no decline (sample)", "reported lines / baseline", dict(ls="dashed", marker="o", filled=True), "No decline: reported claim lines"),
            ("no decline (sample)", "published cells / baseline", dict(ls="dashed", marker="s", filled=False), "No decline: published cells")]
    handles = []
    for grp, col, st, lab in spec:
        d = p[p.group == grp]
        ts.line(ax, d.k, d[col], lw=1.2, ms=4.5, **st)
        handles.append(ts.line_handle(lw=1.2, ms=4.5, **st))
    ax.set_xticks(range(0, 7))
    ax.set_ylim(0, 1.75)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5])
    ax.set_xlabel("Months after the origin (0 = origin)")
    ax.set_ylabel("Median, relative to the baseline year")
    ts.legend_items(ax, handles, [s[3] for s in spec], ncol=1, locs=("upper right", "upper left", "lower left", "lower right"))
    c.emit("34_reporting_audit__c_profile_around_origin", fig, ax)

    h = cell_last_hist(c)
    fig, ax = ts.new_figure()
    ts.bars(ax, h.left, h.declines, h.right - h.left, G["light"], align="edge")
    ax.set_xscale("log")
    ts.vline(ax, 12, "dotted")
    ts.vline(ax, 24, "dashed")
    ax.set_xticks([12, 24, 50, 100, 200, 400])
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlim(11, 450)
    ts.set_yrange(ax, float(h.declines.max()))
    ax.set_xlabel("Claim lines per published cell in the last published month")
    ax.set_ylabel("Declines")
    ts.legend_items(ax, [ts.line_handle(ls="dotted", lw=0.9), ts.line_handle(ls="dashed", lw=0.9)], ["Publication floor (12)", "24 lines"], ncol=1)
    c.emit("34_reporting_audit__d_last_cell_size", fig, ax)


# ---------------------------------------------------------------------------------------------------------------------
# 06_2_monthly_p20: four panels (recomputed once from the interim data, cached)
# ---------------------------------------------------------------------------------------------------------------------
def monthly_series(c):
    p = c.tables / "06_monthly_series_full.csv"
    if p.exists():
        return pd.read_csv(p, parse_dates=["month"])
    import duckdb
    sp, ndc = c.interim / "spending.parquet", c.interim / "spending_ndc.parquet"
    con = duckdb.connect()
    con.execute(f"SET temp_directory='{c.interim / 'duckdb_tmp'}'")
    con.execute("SET memory_limit='12GB'")
    con.execute("SET threads=8")
    paid = "CASE WHEN paid <= 100000000 THEN paid END"
    a = con.execute(f"SELECT month, SUM(claim_lines) AS cl_hcpcs, SUM({paid}) AS paid_hcpcs, COUNT(DISTINCT billing_npi) AS billing_active, COUNT(DISTINCT servicing_npi) AS servicing_active "
                    f"FROM read_parquet('{sp}') GROUP BY month").df()
    b = con.execute(f"SELECT month, SUM(claim_lines) AS cl_ndc, SUM({paid}) AS paid_ndc FROM read_parquet('{ndc}') GROUP BY month").df()
    m = a.merge(b, on="month", how="outer").sort_values("month")
    m["month"] = pd.to_datetime(m["month"])
    m["paid_per_cl_hcpcs"] = m.paid_hcpcs / m.cl_hcpcs
    m.to_csv(p, index=False)
    return m


def _time_axis(ax, mon):
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.set_xlim(mon.month.min(), mon.month.max() + pd.Timedelta(days=20))
    ts.band(ax, pd.Timestamp("2020-03-01"), pd.Timestamp("2020-06-30"), G["light"])
    ts.vline(ax, pd.Timestamp("2024-10-01"), "dotted")


def fig_06(c):
    mon = monthly_series(c)
    panels = [("a_claim_lines", [("cl_hcpcs", "HCPCS (services)", "solid"), ("cl_ndc", "NDC (drugs)", "dashed")], 1e6, "Claim lines per month (millions)"),
              ("b_paid", [("paid_hcpcs", "HCPCS (services)", "solid"), ("paid_ndc", "NDC (drugs)", "dashed")], 1e9, "Medicaid paid per month (billion $)"),
              ("c_active_providers", [("billing_active", "Billing NPIs", "solid"), ("servicing_active", "Servicing NPIs", "dashed")], 1e3, "Active providers per month (thousands)"),
              ("d_paid_per_claim_line", [("paid_per_cl_hcpcs", "HCPCS", "solid")], 1.0, "Paid per claim line (HCPCS, $)")]
    for key, series, div, ylab in panels:
        fig, ax = ts.new_figure((5.2, 3.8))
        top = 0.0
        for col, lab, ls in series:
            ts.line(ax, mon.month, mon[col] / div, ls=ls, lw=1.3)
            top = max(top, float(np.nanmax(mon[col] / div)))
        _time_axis(ax, mon)
        if key != "d_paid_per_claim_line":
            ts.set_yrange(ax, top)
        ax.set_xlabel("Month")
        ax.set_ylabel(ylab)
        if len(series) > 1:
            ts.legend_items(ax, [ts.line_handle(ls=s[2], lw=1.3) for s in series], [s[1] for s in series], ncol=1)
        c.emit(f"06_2_monthly_p20__{key}", fig, ax)


# ---------------------------------------------------------------------------------------------------------------------
# 40_code_level: six panels
# ---------------------------------------------------------------------------------------------------------------------
GSTYLE = {"1": ("solid", "o", True, "1 code"), "2": ("dashed", "s", False, "2 codes"), "3-5": ("dotted", "^", False, "3–5 codes"), "6+": ("dotdash", "D", False, "6+ codes")}


EF_CANVAS = dict(size=(4.3, 4.7), left=0.19, right=0.97, top=0.97, bottom=0.40)


def ef_canvas(fig):
    """same canvas and same axes rectangle for panels e and f of Figure 3 (saved without cropping)."""
    fig.set_size_inches(*EF_CANVAS["size"])
    fig.subplots_adjust(left=EF_CANVAS["left"], right=EF_CANVAS["right"], top=EF_CANVAS["top"], bottom=EF_CANVAS["bottom"])


def fig_40(c):
    cpm, wi, pe, jo, sp = (c.csv(f) for f in ("40_codes_per_month.csv", "40_what_if.csv", "40_persistence.csv", "40_joint.csv", "40_spread.csv"))
    fig, ax = ts.new_figure()
    x = np.arange(len(cpm))
    ts.bars(ax, x - 0.2, cpm["share of clinician-months"] * 100, 0.38, G["light"])
    ts.bars(ax, x + 0.2, cpm["share of claim lines"] * 100, 0.38, G["dark"])
    ax.set_xticks(x)
    ax.set_xticklabels([dash(s) for s in cpm.g.astype(str)])
    ax.set_xlim(-0.6, len(cpm) - 0.4)
    ts.set_yrange(ax, float((cpm[["share of clinician-months", "share of claim lines"]].max().max()) * 100))
    ax.set_xlabel("Distinct HCPCS codes billed in the month")
    ax.set_ylabel("%")
    ts.legend_items(ax, [ts.patch(G["light"]), ts.patch(G["dark"])], ["Clinician-months", "Claim lines"], ncol=1)
    c.emit("40_code_level__a_codes_per_month", fig, ax)

    wi = wi.assign(codes=wi.codes.astype(str))
    for key, col, ylab, diag in (("b_published_share", "median published share", "Published share of the baseline (median)", True),
                                 ("c_looks_like_drop70", "share published as a drop of 70% or more", "Share of clinician-months", False)):
        fig, ax = ts.new_figure()
        for g, (ls, mk, filled, lab) in GSTYLE.items():
            d = wi[wi.codes == g].sort_values("f")
            if len(d):
                ts.line(ax, d.f, d[col], ls=ls, marker=mk, filled=filled, lw=1.2, ms=4.5)
        if diag:
            ln, = ax.plot([0, 1], [0, 1], color=INK, ls=ts.LS["dotted"], lw=0.8)
            ln.set_gid("ignore")
        ax.set_ylim(0, 1.05)
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
        ax.set_xlabel("True remaining activity f")
        ax.set_ylabel(ylab)
        ts.legend_items(ax, [ts.line_handle(ls=s[0], marker=s[1], filled=s[2], lw=1.2, ms=4.5) for s in GSTYLE.values()], [s[3] for s in GSTYLE.values()], ncol=1)
        c.emit(f"40_code_level__{key}", fig, ax)

    fig, ax = ts.new_figure()
    handles, labels = [], []
    for grp, ls, filled, lab in (("first-origin declines", "solid", True, "Declines"), ("no decline (sample)", "dashed", False, "No decline")):
        d = pe[pe.group == grp].sort_values("k")
        ts.line(ax, d.k, d["share of the origin-month codes still published"] * 100, ls=ls, marker="o", filled=filled, lw=1.2, ms=5)
        handles.append(ts.line_handle(ls=ls, marker="o", filled=filled, lw=1.2, ms=5))
        labels.append(f"{lab} (n = {int(d['clinician-months'].iloc[0]):,})")
    ax.set_ylim(0, 105)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_xlabel("Months after the origin")
    ax.set_ylabel("% of codes still published")
    ts.legend_items(ax, handles, labels, ncol=1)
    c.emit("40_code_level__d_codes_still_published", fig, ax)

    # panels e and f share one canvas and one axes position (same size, same top), so that they line up in the figure; e carries its legend below the plot, f leaves that band empty
    fig, ax = ts.new_figure(EF_CANVAS["size"])
    states = ["both still published", "second code gone only", "largest code gone only", "both gone"]
    fills = ["#7F7F7F", "#5F5F5F", "#3F3F3F", "#111111"]                 # all dark enough for white data labels; darker = more of the codes gone
    bottom = np.zeros(len(jo))
    short = {"first-origin declines": "Declines", "no decline (sample)": "No decline"}
    for s_, f_ in zip(states, fills):
        v = jo[s_].values * 100
        ax.bar(np.arange(len(jo)), v, width=0.55, bottom=bottom, color=f_, edgecolor=INK, linewidth=0.8, zorder=2)      # stacked: every segment starts where the previous one ends
        for i, val in enumerate(v):
            if val >= 5:
                ax.text(i, bottom[i] + val / 2, f"{val:.0f}", ha="center", va="center", fontsize=8.5, color="white", zorder=3)
        bottom += v
    ax.set_xticks(range(len(jo)))
    ax.set_xticklabels([short.get(s, s) for s in jo.grp])
    ax.set_xlim(-0.6, len(jo) - 0.4)
    ax.set_ylim(0, 105)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_xlabel("Clinician-months with two or more codes")
    ax.set_ylabel("% of clinician-months")
    names = ["Both still published", "Second code gone only", "Largest code gone only", "Both gone"]
    ts.legend_items(ax, [ts.patch(f_) for f_ in fills[::-1]], names[::-1], ncol=1, start="below")      # same order as the stack, top to bottom
    ef_canvas(fig)
    c.emit("40_code_level__e_two_largest_codes", fig, ax, fixed=True)

    fig, ax = ts.new_figure(EF_CANVAS["size"])
    gap = sp.iloc[:, 0].astype(int)
    val = sp.iloc[:, 1] * 100
    ts.bars(ax, gap, val, 0.7, G["light"])
    ax.set_xticks(list(gap))
    ts.set_yrange(ax, float(val.max()))
    ax.set_xlabel("Months from first to last lost code")
    ax.set_ylabel("% of declines")
    ef_canvas(fig)
    c.emit("40_code_level__f_spread_of_losses", fig, ax, fixed=True)


# ---------------------------------------------------------------------------------------------------------------------
# 26_event_study: three panels
# ---------------------------------------------------------------------------------------------------------------------
def fig_26(c):
    from src.event_study import CLIP
    cv = c.csv("26_event_study_curves.csv")
    for key, scope in (("a_all_origins", "all origins"), ("b_outside_covid_window", "outside COVID window")):
        o = cv[(cv.scope == scope) & (cv.group == "onset")].sort_values("k")
        ct = cv[(cv.scope == scope) & (cv.group == "control")].sort_values("k")
        fig, ax = ts.new_figure((5.4, 3.9))
        ts.band(ax, 0.5, 6.5)
        ax.fill_between(o.k, o.p25, o.p75, facecolor=G["light"], edgecolor="none", zorder=1)
        _hline(ax, 1.0, "dotted")
        ts.refline(ax, 0.3)
        ts.line(ax, o.k, o["median"], lw=1.8)
        ts.line(ax, o.k, o.mean_clipped, ls="dashed", lw=1.3)
        ts.line(ax, ct.k, ct["median"], color=MID_GREY, lw=1.3)
        ax.set_xticks(range(-12, 13, 3))
        ax.set_ylim(0, 1.6)
        ax.set_yticks([0, 0.4, 0.8, 1.2, 1.6])
        ax.set_xlabel("Months relative to the onset origin (0 = origin)")
        ax.set_ylabel("Claim lines / own baseline")
        ts.legend_items(ax, [ts.line_handle(lw=1.8), ts.line_handle(ls="dashed", lw=1.3), ts.patch(G["light"]), ts.line_handle(color=MID_GREY, lw=1.3)],
                        ["Onset: median", f"Onset: mean (ratio clipped at {CLIP:g})", "Onset: interquartile range", "Control: median"], ncol=1,
                        locs=("lower left", "upper right", "upper left", "lower right"))
        c.emit(f"26_event_study__{key}", fig, ax)
    o = cv[(cv.scope == "outside COVID window") & (cv.group == "onset")].sort_values("k")
    ct = cv[(cv.scope == "outside COVID window") & (cv.group == "control")].sort_values("k")
    fig, ax = ts.new_figure((5.4, 3.9))
    ts.band(ax, 0.5, 6.5)
    ts.line(ax, o.k, o.share_le30 * 100, lw=1.6)
    ts.line(ax, o.k, o.share_ge80 * 100, ls="dashed", lw=1.6)
    ts.line(ax, ct.k, ct.share_le30 * 100, ls="dotted", lw=1.3, color=MID_GREY)
    ts.line(ax, ct.k, ct.share_ge80 * 100, ls="dotdash", lw=1.3, color=MID_GREY)
    ax.set_xticks(range(-12, 13, 3))
    ax.set_ylim(0, 100)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_xlabel("Months relative to the onset origin (0 = origin)")
    ax.set_ylabel("% of clinicians")
    ts.legend_items(ax, [ts.line_handle(lw=1.6), ts.line_handle(ls="dashed", lw=1.6), ts.line_handle(ls="dotted", lw=1.3, color=MID_GREY), ts.line_handle(ls="dotdash", lw=1.3, color=MID_GREY)],
                    ["Onset: at or below 30% of baseline", "Onset: at or above 80% of baseline", "Control: at or below 30%", "Control: at or above 80%"], ncol=1,
                    locs=("center right", "upper right", "center left", "upper left"))
    c.emit("26_event_study__c_shares_outside_covid_window", fig, ax)


# ---------------------------------------------------------------------------------------------------------------------
# 46_competing_outcomes_drop70: three panels
# ---------------------------------------------------------------------------------------------------------------------
def fig_46(c, drop=70):
    th = 1 - drop / 100
    cls = {k: c.csv(f"46_event_curves_drop{drop}_class{k}.csv") for k in (1, 2, 3)}
    names = {1: "O1 continued", 2: "O2 intermittent", 3: "O3 disappearance"}
    styles = {1: ("solid", 1.8), 2: ("dashed", 1.5), 3: ("dotted", 1.8)}

    def onset(k):
        d = cls[k]
        return d[(d.scope == "outside COVID window") & (d.group == "onset")].sort_values("k")

    ctl = cls[1][(cls[1].scope == "outside COVID window") & (cls[1].group == "control")].sort_values("k")
    for key, col, ylab, ylim, ticks in (("a_median", "median", "Claim lines / own baseline", (0, 1.6), [0, 0.4, 0.8, 1.2, 1.6]),
                                        ("b_share_zero", "share_zero", "% of onsets with zero claims in the month", (0, 100), [0, 20, 40, 60, 80, 100]),
                                        ("c_share_below_threshold", "share_le_theta", f"% of onsets at or below {th:.0%} of baseline", (0, 100), [0, 20, 40, 60, 80, 100])):
        fig, ax = ts.new_figure((5.4, 3.9))
        ts.band(ax, 0.5, 6.5)
        scale = 1.0 if key == "a_median" else 100.0
        if key == "a_median":
            o1 = onset(1)
            ax.fill_between(o1.k, o1.p25, o1.p75, facecolor=G["light"], edgecolor="none", zorder=1)
            _hline(ax, 1.0, "dotted")
            ts.refline(ax, th)
        handles, labels = [], []
        for k in (1, 2, 3):
            d = onset(k)
            ls, lw = styles[k]
            ts.line(ax, d.k, d[col] * scale, ls=ls, lw=lw)
            handles.append(ts.line_handle(ls=ls, lw=lw))
            labels.append(f"{names[k]} (n = {int(d['n'].iloc[0]):,})" if key == "a_median" else names[k])
        ts.line(ax, ctl.k, ctl[col] * scale, color=MID_GREY, lw=1.3)
        handles.append(ts.line_handle(color=MID_GREY, lw=1.3))
        labels.append("Control")
        ax.set_xticks(range(-12, 13, 3))
        ax.set_ylim(*ylim)
        ax.set_yticks(ticks)
        ax.set_xlabel("Months relative to the onset origin (0 = origin)")
        ax.set_ylabel(ylab)
        ts.legend_items(ax, handles, labels, ncol=1, locs=("lower left", "upper right", "center right", "upper left", "lower right"))
        c.emit(f"46_competing_outcomes_drop{drop}__{key}", fig, ax)


# ---------------------------------------------------------------------------------------------------------------------
# 28_timeline: two panels
# ---------------------------------------------------------------------------------------------------------------------
def fig_28(c):
    tl = c.csv("28_split_timeline.csv", parse_dates=["first_origin", "last_origin", "first_label_month", "last_label_month"])
    fig, ax = ts.new_figure((7.6, 3.6))
    rows = [("History features (own history, year-on-year, lags)", -23, 0, dict(fc=G["light"])), ("Baseline and 12-month features", -11, 0, dict(fc=G["mid"])),
            ("Onset gate: last 3 months at least 80% of baseline", -2, 0, dict(fc=G["dark"])), ("Label horizon (the decline must happen here)", 1, 6, dict(fc="white", hatch="////")),
            ("'Sustained': mean of months 4 to 6 also at most 30% of baseline", 4, 6, dict(fc=G["black"]))]
    n = len(rows)
    for i, (lab, lo, hi, st) in enumerate(rows):
        y = n - 1 - i
        ax.add_patch(Rectangle((lo - 0.5, y - 0.27), hi - lo + 1, 0.54, edgecolor=INK, linewidth=0.8, facecolor=st["fc"], hatch=st.get("hatch"), zorder=2))
        if hi >= 6:
            ax.text(hi + 0.5, y + 0.33, lab, va="bottom", ha="right", fontsize=8.5)
        else:
            ax.text(lo - 0.5, y + 0.33, lab, va="bottom", ha="left", fontsize=8.5)
    ax.axvline(0.5, color=INK, lw=1.4, zorder=3)
    ax.text(0.5, n + 0.02, "Prediction date: end of origin month t", ha="center", va="bottom", fontsize=8.5)
    ax.set_xlim(-25, 26)
    ax.set_ylim(-0.6, n + 0.75)
    ax.set_xticks(range(-24, 25, 6))
    ax.set_yticks([])
    ax.set_xlabel("Months relative to the origin month t (0 = origin month)")
    c.emit("28_timeline__a_windows_of_one_observation", fig, ax)

    fig, ax = ts.new_figure((7.6, 3.4))
    num = mdates.date2num
    t = tl.set_index("split")
    one = pd.DateOffset(months=1)
    emb = [(t.loc["train", "last_origin"] + one, t.loc["val", "first_origin"] - one), (t.loc["val", "last_origin"] + one, t.loc["test", "first_origin"] - one)]
    fills = {"train": G["light"], "val": G["mid"], "test": G["dark"]}
    for a_, b_ in emb:
        ax.barh(3.15, num(b_) - num(a_) + 30, left=num(a_), height=0.3, facecolor="white", edgecolor=INK, linewidth=0.8, linestyle=":")
    ax.text(num(emb[0][0]), 3.42, "Embargo: 6 origin months each, not used as rows", fontsize=8.5, va="bottom", ha="left")
    for i, s in enumerate(("train", "val", "test")):
        r = t.loc[s]
        y = 2 - i
        ax.barh(y + 0.18, num(r.last_origin) - num(r.first_origin) + 30, left=num(r.first_origin), height=0.3, facecolor=fills[s], edgecolor=INK, linewidth=0.8)
        ax.barh(y - 0.18, num(r.last_label_month) - num(r.first_label_month) + 30, left=num(r.first_label_month), height=0.3, facecolor=fills[s], edgecolor=INK, linewidth=0.8, hatch="////")
        txt = f"{s.capitalize()}: origins {r.first_origin:%Y-%m} to {r.last_origin:%Y-%m}; outcome months {r.first_label_month:%Y-%m} to {r.last_label_month:%Y-%m}"
        if s == "train":
            ax.text(num(r.first_origin), y + 0.42, txt, fontsize=8.5, va="bottom", ha="left")
        else:
            ax.text(num(r.last_label_month) + 30, y + 0.42, txt, fontsize=8.5, va="bottom", ha="right")
    ax.xaxis_date()
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.set_xlim(num(pd.Timestamp("2018-01-01")), num(pd.Timestamp("2025-02-01")))
    ax.set_ylim(-0.7, 4.0)
    ax.set_yticks([])
    ax.set_xlabel("Month")
    ts.legend_items(ax, [ts.patch(G["xlight"]), ts.patch("white", "////")], ["Origin months (rows)", "Future outcome observation months"], ncol=2, start="below")
    c.emit("28_timeline__b_chronological_split", fig, ax)


# ---------------------------------------------------------------------------------------------------------------------
# 35_outcome_categories: three panels
# ---------------------------------------------------------------------------------------------------------------------
CAT_FILL = [G["light"], G["mid"], G["dark"]]
CAT_NAMES = ["(a) observed decline", "(b) potentially reporting-affected", "(c) unresolved"]
CAT_LEGEND = ["(a) Observed", "(b) Potentially reporting-affected", "(c) Unresolved"]


def _stack(ax, labels, mat, width=0.6):
    bottom = np.zeros(len(labels))
    for j in range(mat.shape[1]):
        v = mat[:, j]
        ax.bar(np.arange(len(labels)), v, bottom=bottom, width=width, color=CAT_FILL[j], edgecolor=INK, linewidth=0.8, zorder=2)
        for i, val in enumerate(v):
            if val >= 6:
                ax.text(i, bottom[i] + val / 2, f"{val:.0f}", ha="center", va="center", fontsize=8.5, color="white" if j >= 1 else INK)
        bottom += v
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels)
    ax.set_xlim(-0.6, len(labels) - 0.4)
    ax.set_ylim(0, 105)
    ax.set_yticks([0, 25, 50, 75, 100])


def fig_35(c):
    sp = c.csv("35_by_split.csv").set_index("split").reindex(["train", "val", "test"])
    fig, ax = ts.new_figure()
    _stack(ax, ["Train", "Validation", "Test"], sp[[f"{n} %" for n in CAT_NAMES]].values)
    ax.set_xlabel("Split")
    ax.set_ylabel("% of decline rows")
    ts.legend_items(ax, [ts.patch(f) for f in CAT_FILL], CAT_LEGEND, ncol=1, start="below")
    c.emit("35_outcome_categories__a_by_split", fig, ax)

    bd = c.csv("35_by_band.csv")
    fig, ax = ts.new_figure()
    _stack(ax, [dash(s) for s in bd.band], bd[CAT_NAMES].values)
    ax.set_xlabel("Baseline claim lines per month")
    ax.set_ylabel("% of decline rows")
    ts.legend_items(ax, [ts.patch(f) for f in CAT_FILL], CAT_LEGEND, ncol=1, start="below")
    c.emit("35_outcome_categories__b_by_baseline_size", fig, ax)

    cr = c.csv("35_criteria.csv", index_col=0)
    ids = [re.match(r"C\d", s).group() for s in cr.index]
    fig, ax = ts.new_figure()
    v = cr["share of decline rows"].values * 100
    ts.bars(ax, np.arange(len(v)), v, 0.6, G["light"])
    for i, val in enumerate(v):
        ax.text(i, val + 0.6, f"{val:.1f}", ha="center", va="bottom", fontsize=8.5)
    ax.set_xticks(range(len(v)))
    ax.set_xticklabels(ids)
    ax.set_xlim(-0.6, len(v) - 0.4)
    ts.set_yrange(ax, float(v.max()) * 1.1)
    ax.set_xlabel("Criterion")
    ax.set_ylabel("% of decline rows meeting the criterion")
    c.emit("35_outcome_categories__c_criteria", fig, ax)


# ---------------------------------------------------------------------------------------------------------------------
# 36_outcome_sensitivity: four panels
# ---------------------------------------------------------------------------------------------------------------------
def fig_36(c):
    sm = c.csv("36_scenarios_models.csv")
    sm = sm[sm.scope == "all rows"].rename(columns={"scenario": "category"})
    scen = list(dict.fromkeys(sm.category))
    cats = [(s, s.split(" ")[0]) for s in scen]
    models = [("naive rule", "naive"), ("logistic regression", "logit"), ("original XGBoost", "xgb"), ("tuned XGBoost", "tuned")]
    for key, col, lo, hi, ylab in (("a_lift", "lift@10%", "lift lo", "lift hi", "Lift@10%"), ("b_pr_auc_relative", "PR-AUC / prevalence", "rel lo", "rel hi", "PR-AUC / prevalence")):
        fig, ax = ts.new_figure((5.6, 3.9))
        top = ts.pointrange(ax, sm, cats, models, col, lo, hi, dodge=0.17)
        ts.refline(ax, 1.0)
        ts.set_yrange(ax, top, band=0.26)
        ax.set_xlabel("Outcome scenario")
        ax.set_ylabel(ylab)
        ts.legend_inside(ax, [e for _, e in models], ncol=2)
        c.emit(f"36_outcome_sensitivity__{key}", fig, ax)

    rc = c.csv("36_recall_by_category_and_state.csv")
    rc = rc[(rc.model == "tuned XGBoost") & rc.subset.isin(["all categories", "(a) observed", "(b) potentially reporting-affected", "(c) unresolved"])]
    subs = ["all categories", "(a) observed", "(b) potentially reporting-affected", "(c) unresolved"]
    fig, ax = ts.new_figure()
    top = 0.0
    for k, (scope, fill) in enumerate((("all decline rows", G["light"]), ("first-origin decline rows", G["dark"]))):
        x = rc[rc.declines == scope].set_index("subset").reindex(subs)
        v = x["recall@top10%"].values * 100
        ts.bars(ax, np.arange(4) + (k - 0.5) * 0.38, v, 0.36, fill)
        top = max(top, float(v.max()))
    ts.refline(ax, 10.0)
    ax.set_xticks(range(4))
    ax.set_xticklabels(["All", "(a)", "(b)", "(c)"])
    ax.set_xlim(-0.6, 3.6)
    ts.set_yrange(ax, top)
    ax.set_xlabel("Reporting status of the decline")
    ax.set_ylabel("% of declines in the top 10% of scores")
    ts.legend_items(ax, [ts.patch(G["light"]), ts.patch(G["dark"])], ["All decline rows", "First-origin decline rows"], ncol=1)
    c.emit("36_outcome_sensitivity__c_recall_by_reporting_status", fig, ax)

    sz = c.csv("36_by_size.csv")
    sz = sz[sz.model == "tuned XGBoost"].rename(columns={"baseline size": "category"})
    sel = {"S0 original label": "S0", "S2 declines (b, c) removed": "S2", "S3 (b, c) relabelled as non-declines": "S3"}
    sz = sz[sz.scenario.isin(sel)].assign(model=lambda d: d.scenario)
    labels = ["50-100", "100-500", "500-1000", "> 1000"]
    cats = [(s, dash(s)) for s in labels]
    fig, ax = ts.new_figure()
    top = ts.pointrange(ax, sz, cats, [(k, v) for k, v in sel.items()], "lift@10%", "lift lo", "lift hi", dodge=0.16, connect=True)
    ts.refline(ax, 1.0)
    ts.set_yrange(ax, top, band=0.30)
    ax.set_xlabel("Baseline claim lines per month")
    ax.set_ylabel("Lift@10% within the size group")
    ts.legend_inside(ax, ["S0", "S2", "S3"], ncol=1)
    c.emit("36_outcome_sensitivity__d_lift_by_size", fig, ax)


# ---------------------------------------------------------------------------------------------------------------------
# 45_headline: two panels
# ---------------------------------------------------------------------------------------------------------------------
def fig_45(c):
    a, f = c.csv("45_headline_all_test_rows.csv"), c.csv("45_headline_first-origin_rows.csv")
    names = [("naive rule (-trend_3_12)", "Naive\nrule"), ("elastic-net logistic regression", "Logistic\nregression"), ("original XGBoost", "Original\nXGBoost"),
             ("tuned XGBoost (mean of seeds)", "Tuned\nXGBoost"), ("tuned XGBoost + external (mean of seeds)", "Tuned +\nexternal")]
    d = pd.concat([a.assign(series="all"), f.assign(series="first")], ignore_index=True)
    d["rel"], d["rel lo"], d["rel hi"] = d["PR-AUC / prevalence"], d["PR-AUC lo"] / d.prevalence, d["PR-AUC hi"] / d.prevalence
    d = d.rename(columns={"model": "category", "series": "model"})
    for key, col, lo, hi, ylab in (("a_lift", "lift@10%", "lift@10% lo", "lift@10% hi", "Lift@10%"), ("b_pr_auc_relative", "rel", "rel lo", "rel hi", "PR-AUC / prevalence")):
        fig, ax = ts.new_figure((5.0, 3.9))
        top = ts.pointrange(ax, d, names, [("all", "all"), ("first", "first")], col, lo, hi, dodge=0.26)
        ts.refline(ax, 1.0)
        ts.set_yrange(ax, top, band=0.18)
        ax.set_xlabel("Model")
        ax.set_ylabel(ylab)
        ts.legend_inside(ax, ["all", "first"])
        c.emit(f"45_headline__{key}", fig, ax)


# ---------------------------------------------------------------------------------------------------------------------
# 49_composition and 49_cross_evaluation
# ---------------------------------------------------------------------------------------------------------------------
def fig_49_composition(c):
    spec = {"p5": ("49_decomposition_p5.csv", [("naive rule (-trend_3_12)", "Naive\nrule"), ("tuned XGBoost", "Tuned\nXGBoost"), ("voting (5 learners)", "Voting")]),
            "p50": ("49_decomposition_p50.csv", [("naive rule (-trend_3_12)", "Naive\nrule"), ("tuned XGBoost (mean of seeds)", "Tuned\nXGBoost"), ("tuned XGBoost + external (mean of seeds)", "Tuned +\nexternal")])}
    cats = ["O1 continued", "O2 intermittent", "O3 disappearance"]
    fills = [G["light"], G["mid"], G["dark"]]
    for scale, (fname, models) in spec.items():
        t = c.csv(fname)
        t = t[t.budget == "monthly top 10%"]
        first = t[t.model == models[0][0]].set_index("category")
        cols = [[first.loc[k, "prevalence"] * 100 for k in cats]] + [[t[t.model == m].set_index("category").loc[k, "alert share"] * 100 for k in cats] for m, _ in models]
        mat = np.array(cols)
        fig, ax = ts.new_figure()
        bottom = np.zeros(len(mat))
        for j in range(3):
            v = mat[:, j]
            ax.bar(np.arange(len(mat)), v, bottom=bottom, width=0.62, color=fills[j], edgecolor=INK, linewidth=0.8, zorder=2)
            for i, val in enumerate(v):
                if val >= 0.9:
                    ax.text(i, bottom[i] + val / 2, f"{val:.1f}", ha="center", va="center", fontsize=8.5, color="white" if j == 2 else INK)
            bottom += v
        ax.set_xticks(range(len(mat)))
        ax.set_xticklabels(["Population"] + [lab for _, lab in models])
        ax.set_xlim(-0.6, len(mat) - 0.4)
        ts.set_yrange(ax, float(bottom.max()) * 1.05)
        ax.set_xlabel("Rows flagged in the top 10% each month")
        ax.set_ylabel("% of rows (population) or of alerts")
        ts.legend_items(ax, [ts.patch(f) for f in fills], ["O1 continued", "O2 intermittent", "O3 disappearance"], ncol=1, locs=("upper left", "upper right"))
        c.emit(f"49_composition__{scale}", fig, ax)


def fig_49_cross(c):
    t = c.csv("49_cross_evaluation_p5.csv")
    t = t[t.budget == "monthly top 10%"]
    cats = [("O1 continued", "O1"), ("O2 intermittent", "O2"), ("O3 disappearance", "O3"), ("O1+O2+O3 (original label)", "O1–O3")]
    models = [("original-label model, [ref] voting", "o_vote"), ("original-label model, [ref] tuned XGBoost", "o_tuned"),
              ("all-months model (exploratory), [ref] voting", "a_vote"), ("all-months model (exploratory), [ref] tuned XGBoost", "a_tuned")]
    for drop in (0.7, 0.5):
        d = t[np.isclose(t["drop"], drop)]
        for key, col, lo, hi, scale, ylab, ref in (("lift", "lift@10%", "lift@10% lo", "lift@10% hi", 1.0, "Lift@10%", 1.0),
                                                   ("event_recall", "event recall", "event recall lo", "event recall hi", 100.0, "Onset-event recall (%)", 10.0)):
            fig, ax = ts.new_figure((4.6, 4.0))
            top = ts.pointrange(ax, d, cats, models, col, lo, hi, scale=scale, dodge=0.17)
            ts.refline(ax, ref)
            ts.set_yrange(ax, top, band=0.34)
            ax.set_xlabel(f"Outcome category (defined at a {drop:.0%} drop)")
            ax.set_ylabel(ylab)
            ts.legend_inside(ax, [e for _, e in models], ncol=2)
            c.emit(f"49_cross_evaluation__{key}_drop{int(round(drop * 100))}", fig, ax)


# ---------------------------------------------------------------------------------------------------------------------
# 44_operational: six panels (onset-focused = detected at the first origin, and any origin)
# ---------------------------------------------------------------------------------------------------------------------
def fig_44(c):
    ops, fr = c.csv("44_ops_ops.csv"), c.csv("44_ops_frontier.csv")
    names = ["risk (model score)", "size (baseline lines)", "risk x size (expected loss)", "random (mean of draws)"]
    labels = ["Risk", "Size", "Risk × size", "Random"]
    budgets = list(ops.budget.unique())
    fills = [G["light"], G["dark"]]
    sets = {"early": dict(ep="episodes detected early (first origin)", ls="estimated lost lines captured early (first origin)"),
            "any": dict(ep="episodes detected (any origin)", ls="estimated lost lines captured")}
    for scope, m in sets.items():
        for key, col, ylab in (("episodes", m["ep"], "% of episodes detected" + (" at their first origin" if scope == "early" else " at any origin")),
                               ("lost_lines", m["ls"], "% of estimated lost claim lines captured" + (" (first origin)" if scope == "early" else ""))):
            fig, ax = ts.new_figure()
            top = 0.0
            for bi, b in enumerate(budgets):
                x = ops[ops.budget == b].set_index("ranking").reindex(names)
                v, lo, hi = x[col].values * 100, x[col + " lo"].values * 100, x[col + " hi"].values * 100
                ts.bars(ax, np.arange(len(names)) + (bi - 0.5) * 0.38, v, 0.36, fills[bi], err=[np.clip(v - lo, 0, None), np.clip(hi - v, 0, None)])
                top = max(top, float(np.nanmax(hi)))
            ax.set_xticks(range(len(names)))
            ax.set_xticklabels(labels)
            ax.set_xlim(-0.6, len(names) - 0.4)
            ts.set_yrange(ax, top)
            ax.set_xlabel("Ranking of the monthly screening budget")
            ax.set_ylabel(ylab)
            ts.legend_items(ax, [ts.patch(f) for f in fills], ["5% budget", "10% budget"], ncol=1)
            c.emit(f"44_operational__{key}_{scope}", fig, ax)
        epc, lsc = m["ep"], m["ls"]
        fig, ax = ts.new_figure()
        ts.line(ax, fr[epc] * 100, fr[lsc] * 100, lw=1.3, marker="o", ms=5.0)
        for _, r in fr.iterrows():
            g = r.iloc[0]
            if g in (0.0, 0.5, 1.0, 2.0, 3.0):
                ax.annotate(f"{g:g}", (r[epc] * 100, r[lsc] * 100), textcoords="offset points", xytext=(6, 5), fontsize=8.5)
        r10 = ops[ops.budget == budgets[-1]].set_index("ranking")
        handles, lbls = [ts.line_handle(lw=1.3, marker="o", ms=5.0)], ["Score × baseline^γ (γ labelled)"]
        for n, mk, filled, lab in (("size (baseline lines)", "s", False, "Size ranking"), ("random (mean of draws)", "x", False, "Random")):
            ax.plot(r10.loc[n, epc] * 100, r10.loc[n, lsc] * 100, ls="none", marker=mk, ms=8, mfc="none", mec=INK, mew=1.2, zorder=4)
            handles.append(ts.entity_handle_custom(mk, filled, 8))
            lbls.append(lab)
        ax.set_xlabel("% of episodes detected" + (" at their first origin" if scope == "early" else " at any origin"))
        ax.set_ylabel("% of estimated lost claim lines captured")
        ts.set_yrange(ax, float(max(fr[lsc].max(), r10[lsc].max()) * 100 * 1.02))
        ax.set_xlim(0, float(max(fr[epc].max(), r10[epc].max()) * 100 * 1.12))
        ts.legend_items(ax, handles, lbls, ncol=1, locs=("lower left", "upper right", "lower right", "upper left"))
        c.emit(f"44_operational__frontier_{scope}", fig, ax)


# ---------------------------------------------------------------------------------------------------------------------
# 24_covid_adjust: claim lines per month, original and market-adjusted (5% clinician sample, notebook 16); one panel
# ---------------------------------------------------------------------------------------------------------------------
def monthly_covid_series(c):
    """claim lines per month of the 5% clinician sample, original and market-adjusted; recomputed once from the interim activity tables (notebook 16) and cached as csv."""
    p = c.tables / "24_monthly_series_p5.csv"
    if p.exists():
        return pd.read_csv(p, parse_dates=["month"])
    import duckdb

    def series(name):
        for threads in (4, 1, 1):                                  # DuckDB 2.0 sometimes fails once with an internal error: retry
            try:
                con = duckdb.connect()
                con.execute(f"PRAGMA threads={threads}")
                s = con.execute(f"SELECT month, SUM(cl_total) AS cl FROM read_parquet('{c.interim / name}') GROUP BY month ORDER BY month").df()
                s["month"] = pd.to_datetime(s["month"])
                return s.set_index("month")["cl"].astype(float)
            except Exception:
                last = traceback.format_exc()
        raise RuntimeError(last)

    o, a = series("activity_unit_p5.parquet"), series("activity_unit_p5c.parquet")
    d = pd.DataFrame({"month": o.index, "original": o.values, "adjusted": a.reindex(o.index).values})
    d.to_csv(p, index=False)
    return d


def fig_24(c):
    d = monthly_covid_series(c)
    fig, ax = ts.new_figure((7.0, 3.6))
    ts.line(ax, d.month, d.original / 1e6, ls="solid", lw=1.3)
    w = d[(d.month >= "2020-02-01") & (d.month <= "2020-07-01")]    # the adjusted series differs from the original only in Mar-Jun 2020 (linear path Feb -> Jul)
    ts.line(ax, w.month, w.adjusted / 1e6, ls="dashed", lw=1.3)
    _time_axis(ax, d)
    ts.set_yrange(ax, float(d.original.max() / 1e6))
    ax.set_xlabel("Month")
    ax.set_ylabel("Claim lines per month (millions)")
    ts.legend_items(ax, [ts.line_handle(ls="solid", lw=1.3), ts.line_handle(ls="dashed", lw=1.3)], ["Original", "Market-adjusted (Mar–Jun 2020)"], ncol=1)
    c.emit("24_covid_adjust__a_claim_lines", fig, ax)


# ---------------------------------------------------------------------------------------------------------------------
# 05_pipeline_flow: the pipeline of the thesis as a flow diagram (no data; base R look: plain boxes, black and white, grey = stored data)
# ---------------------------------------------------------------------------------------------------------------------
def fig_pipeline(c):
    fig, ax = plt.subplots(figsize=(8.2, 5.9))
    fig.subplots_adjust(left=0.01, right=0.99, bottom=0.01, top=0.99)
    ax.set_xlim(0, 100)
    ax.set_ylim(-8, 64)
    ax.set_aspect("equal")
    ax.axis("off")
    boxes = []

    def box(x0, y0, w, h, text, fill):
        r = Rectangle((x0, y0), w, h, facecolor=fill, edgecolor=INK, linewidth=1.0, zorder=2)
        ax.add_patch(r)
        t = ax.text(x0 + w / 2, y0 + h / 2, text, ha="center", va="center", fontsize=8.5, linespacing=1.3, zorder=3)
        boxes.append((r, t))
        return (x0, y0, w, h)

    def top(b, f=0.5):
        return (b[0] + b[2] * f, b[1] + b[3])

    def bottom(b, f=0.5):
        return (b[0] + b[2] * f, b[1])

    def arrow(p0, p1):
        ax.annotate("", xy=p1, xytext=p0, arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.0, shrinkA=0, shrinkB=0, mutation_scale=9), zorder=1)

    def seg(*pts):
        ax.plot([p[0] for p in pts], [p[1] for p in pts], color=INK, lw=1.0, solid_capstyle="butt", zorder=1)

    grey, white = G["light"], "white"
    # row 1: data preparation
    wa, ga, ya, ha = 15, 3, 52, 11
    A = [box(12 + i * (wa + ga), ya, wa, ha, t, f) for i, (t, f) in enumerate([
        ("Raw files:\nspending, NDC,\nenrollment,\nrevocations", grey), ("Convert to\nparquet\n(DuckDB)", white), ("Monthly activity\nper clinician\n(servicing NPI)", white),
        ("Gap-free panel,\nhistory features,\nlabel for t+1..t+6", white), ("Model table:\neligibility, gate,\nchronological split", grey)])]
    for i in range(4):
        arrow((A[i][0] + A[i][2], ya + ha / 2), (A[i + 1][0], ya + ha / 2))
    # row 2: features, models, scores
    yb, hb = 30, 11
    B1 = box(12, yb, 29, hb, "Features:\nown history (reference)\nplus optional external families", white)
    B2 = box(44, yb, 29, hb, "Models:\nnaive rule, logistic regression,\nXGBoost, voting", white)
    B3 = box(76, yb, 23, hb, "Stored scores:\nevery validation and\ntest row", grey)
    arrow((B1[0] + B1[2], yb + hb / 2), (B2[0], yb + hb / 2))
    arrow((B2[0] + B2[2], yb + hb / 2), (B3[0], yb + hb / 2))
    p0, p1 = bottom(A[4]), top(B1)
    seg(p0, (p0[0], 46.5), (p1[0], 46.5))
    arrow((p1[0], 46.5), p1)
    # row 3: evaluation and analyses of the stored scores
    yc, hc = 8, 11
    C = [box(12 + i * (wa + ga), yc, wa, hc, t, white) for i, t in enumerate([
        "Evaluation:\nlift@10%, PR-AUC,\nclinician bootstrap", "Outcome categories:\nO1, O2, O3\ndecomposition", "Suppression\nsensitivity:\nscenarios S0 to S4",
        "Operational:\nepisodes, monthly\nbudget, rankings", "Exploratory:\ncontinued-activity\nmodel (O1 label)"])]
    pb = bottom(B3)
    bus = 24.5
    seg(pb, (pb[0], bus))
    seg((top(C[0])[0], bus), (top(C[4])[0], bus))
    for b in C:
        arrow((top(b)[0], bus), top(b))
    # stage labels in the left column
    for yy, txt in ((ya + ha / 2, "1  Data\npreparation"), (yb + hb / 2, "2  Features\nand models"), (yc + hc / 2, "3  Evaluation\nand analyses\nof the scores")):
        ax.text(0.6, yy, txt, ha="left", va="center", fontsize=9.5, linespacing=1.3)
    ts.legend_items(ax, [ts.patch(grey), ts.patch(white)], ["Stored data", "Processing step"], ncol=2, locs=("lower center",))
    # every label has to fit into its box: shrink the font stepwise
    r = ts.fig_renderer(fig)
    for rect, txt in boxes:
        fs = txt.get_fontsize()
        while fs > 6.5:
            bt, br = txt.get_window_extent(r), rect.get_window_extent(r)
            if bt.width <= br.width - 8 and bt.height <= br.height - 6:
                break
            fs -= 0.25
            txt.set_fontsize(fs)
            r = ts.fig_renderer(fig)
    notes = ts.guard(fig, ax)
    for rect, txt in boxes:
        bt, br = txt.get_window_extent(r), rect.get_window_extent(r)
        if bt.width > br.width - 2 or bt.height > br.height - 2:
            notes.append(f"label does not fit its box: '{txt.get_text().splitlines()[0]}'")
    paths = ts.save(fig, "05_pipeline_flow", c.out)
    c.manifest.extend({"figure": "05_pipeline_flow", "file": p.name, "layout": "; ".join(notes) if notes else "clean"} for p in paths)
    print(f"05_pipeline_flow -> {', '.join(p.name for p in paths)} | {'; '.join(notes) if notes else 'layout clean'}")


# ---------------------------------------------------------------------------------------------------------------------
FIGS = [("05_pipeline_flow", fig_pipeline), ("24_covid_adjust", fig_24),("34_reporting_audit", fig_34), ("06_2_monthly_p20", fig_06), ("40_code_level", fig_40), ("26_event_study", fig_26), ("46_competing_outcomes_drop70", fig_46),
        ("28_timeline", fig_28), ("35_outcome_categories", fig_35), ("36_outcome_sensitivity", fig_36), ("45_headline", fig_45), ("49_composition", fig_49_composition),
        ("49_cross_evaluation", fig_49_cross), ("44_operational", fig_44)]


def run_all(c, only=None):
    failed = []
    for name, fn in FIGS:
        if only and name not in only:
            continue
        try:
            fn(c)
        except Exception:
            failed.append(name)
            print(f"FAILED: {name}")
            traceback.print_exc()
            plt.close("all")
    if failed:
        print("FIGURES THAT FAILED:", failed)
    return failed
