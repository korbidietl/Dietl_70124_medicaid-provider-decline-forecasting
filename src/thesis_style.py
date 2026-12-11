"""Thesis figure style: the look of base R graphics (plot(), boxplot(), barplot(), legend(bty = "n")), drawn with matplotlib.

Look: white background, full black box around the plot (bty = "o", 1.1 pt), no grid, black ticks outside on the bottom and left axis only, y tick labels turned 90 degrees (R default las = 0),
Helvetica-type font, large axis labels, black-and-white marks distinguished by marker shape (R pch) or line type (lty), whiskers with caps, grey fills for bars and bands, dashed reference line,
legend inside the plot without a frame, no title and no panel letter inside the figure (the LaTeX caption and subfigure labels carry them; `letter=` adds a large letter in the top left).
Black and white by design (print safe, colour-blind safe): identity is carried by marker shape, line type and grey level, one fixed style per entity (model, scenario, category) in every figure.
Output: every panel is its own file, PNG at 600 dpi and PDF (vector, TrueType fonts embedded), in reports/figures_thesis/ (never mixed with the working figures in reports/figures/).
`guard` checks every figure before it is saved: overlapping texts, text outside the box, legend on top of data (points, bars, lines, interval bars); it repairs what it can (smaller tick font,
other legend position, more room, legend below the plot) and returns notes for what remains.
"""
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.path import Path as MPath
from matplotlib.ticker import MaxNLocator

INK = "black"
GREY = {"white": "#FFFFFF", "xlight": "#EFEFEF", "light": "#D3D3D3", "mid": "#9A9A9A", "dark": "#404040", "black": "#000000"}
LS = {"solid": "-", "dashed": (0, (5, 3)), "dotted": (0, (1, 2.2)), "dotdash": (0, (5, 2, 1, 2))}
# entity -> (legend label, marker, filled, marker size); extend here, never change an existing entity
ENTITY = {
    "naive": ("Naive rule", "+", False, 9.5),
    "logit": ("Logistic regression", "x", False, 7.5),
    "xgb": ("Original XGBoost", "s", False, 6.0),
    "tuned": ("Tuned XGBoost", "o", True, 7.0),
    "voting": ("Voting", "D", False, 6.0),
    "external": ("Tuned + external data", "^", False, 7.5),
    "all": ("All test rows", "o", True, 7.0),
    "first": ("First-origin rows", "D", False, 6.0),
    "S0": ("S0 original label", "o", True, 7.0),
    "S2": ("S2 (b, c) removed", "D", False, 6.0),
    "S3": ("S3 (b, c) relabelled", "^", False, 7.5),
    "o_vote": ("Original-label model: voting", "D", False, 6.0),
    "o_tuned": ("Original-label model: tuned XGBoost", "o", True, 7.0),
    "a_vote": ("Exploratory model: voting", "^", False, 7.5),
    "a_tuned": ("Exploratory model: tuned XGBoost", "s", True, 6.0),
}
ENTITY_LS = {"S0": "solid", "S2": "dashed", "S3": "dotted"}
FIGSIZE = (4.3, 3.8)
LW, MEW = 1.0, 1.1


def apply_theme(base=10.5):
    mpl.rcParams.update({
        "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
        "font.family": "sans-serif", "font.sans-serif": ["Helvetica", "Helvetica Neue", "Arial", "Liberation Sans", "DejaVu Sans"],
        "font.size": base, "axes.labelsize": base + 1.5, "axes.labelcolor": INK, "axes.edgecolor": INK, "axes.linewidth": 1.1, "axes.grid": False,
        "xtick.color": INK, "ytick.color": INK, "xtick.labelsize": base, "ytick.labelsize": base, "text.color": INK, "hatch.linewidth": 0.6,
        "legend.frameon": False, "legend.fontsize": base, "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none", "figure.dpi": 150, "savefig.dpi": 600,
    })


def new_figure(figsize=FIGSIZE):
    fig, ax = plt.subplots(figsize=figsize)
    return fig, ax


def finish(ax, letter=None):
    """box, outward ticks on the bottom and left axis, y tick labels parallel to the axis (call after ticks and limits are set)."""
    for s in ax.spines.values():
        s.set_visible(True)
        s.set_linewidth(1.1)
        s.set_color(INK)
    ax.grid(False)
    ax.tick_params(direction="out", length=4.5, width=1.0, top=False, right=False, pad=3)
    if getattr(ax, "_thesis_horizontal_y", False):                      # dot charts with long row labels (R dotchart): labels stay horizontal
        ax.tick_params(axis="y", labelrotation=0)
    else:
        ax.tick_params(axis="y", labelrotation=90)
        plt.setp(ax.get_yticklabels(), va="center")
    ax.xaxis.labelpad, ax.yaxis.labelpad = 7, 9
    if letter:
        ax.text(0.04, 0.96, letter, transform=ax.transAxes, ha="left", va="top", fontsize=mpl.rcParams["font.size"] * 3.2)


# ---------------------------------------------------------------------------------------------------------------------
# marks
# ---------------------------------------------------------------------------------------------------------------------
def _ignore(artist):
    artist.set_gid("ignore")
    return artist


def refline(ax, y):
    """abline(h = y, lty = 2)"""
    _ignore(ax.axhline(y, color=INK, lw=0.8, ls=LS["dashed"], zorder=1))


def vline(ax, x, ls="dotted", color=INK, lw=0.8):
    _ignore(ax.axvline(x, color=color, lw=lw, ls=LS[ls], zorder=1))


def band(ax, x0, x1, color=GREY["xlight"]):
    """vertical grey band (rect(...) in R)"""
    _ignore(ax.axvspan(x0, x1, facecolor=color, edgecolor="none", lw=0, zorder=0))


def line(ax, x, y, color=INK, ls="solid", lw=1.4, marker=None, ms=5.0, filled=True, zorder=3):
    ax.plot(x, y, color=color, ls=LS[ls], lw=lw, marker=marker, ms=ms, mfc=color if filled else "white", mec=color, mew=0.9, zorder=zorder)


def bars(ax, x, h, width, color, hatch=None, err=None, zorder=2, align="center"):
    rects = ax.bar(x, h, width=width, color=color, edgecolor=INK, linewidth=0.8, hatch=hatch, zorder=zorder, align=align)
    if err is not None:
        ax.errorbar(x, h, yerr=err, fmt="none", ecolor=INK, elinewidth=LW, capsize=2.5, capthick=LW, zorder=zorder + 1)
    return rects


def set_yrange(ax, top, band=0.0, nbins=5, bottom=0.0):
    """y axis from `bottom` to the data maximum with R-like round ticks; an empty band below the axis (band > 0) carries a legend inside the plot."""
    ticks = MaxNLocator(nbins=nbins, steps=[1, 2, 2.5, 5, 10]).tick_values(bottom, top)
    ticks = ticks[(ticks >= bottom) & (ticks <= top * 1.05)]
    ax.set_ylim(bottom - band * (top - bottom), max(top, ticks.max()) * 1.05)
    ax.set_yticks(ticks)


def pointrange(ax, df, cats, models, value, lo, hi, scale=1.0, dodge=0.22, connect=False):
    """points with interval bars with caps, side by side per category. cats = [(csv name, axis label)], models = [(csv name, entity key)]. Returns the largest upper end."""
    x0, n, top = np.arange(len(cats)), len(models), 0.0
    for q, (name, ent) in enumerate(models):
        d = df[df.model == name].set_index("category").reindex([c for c, _ in cats])
        if d[value].isna().any():
            raise ValueError(f"missing rows for model '{name}' / metric '{value}'")
        x = x0 + (q - (n - 1) / 2) * dodge
        y, l, h = d[value].values * scale, d[lo].values * scale, d[hi].values * scale
        _, mk, filled, ms = ENTITY[ent]
        if connect:
            ax.plot(x, y, color=INK, ls=LS[ENTITY_LS.get(ent, "solid")], lw=0.8, zorder=2)
        ax.errorbar(x, y, yerr=[y - l, h - y], fmt="none", ecolor=INK, elinewidth=LW, capsize=3.0, capthick=LW, zorder=3)
        ax.plot(x, y, ls="none", marker=mk, ms=ms, mfc=INK if filled else "none", mec=INK, mew=MEW, zorder=4)
        top = max(top, float(np.nanmax(h)))
    ax.set_xticks(x0)
    ax.set_xticklabels([lab for _, lab in cats])
    ax.set_xlim(-0.6, len(cats) - 0.4)
    return top


# ---------------------------------------------------------------------------------------------------------------------
# legends
# ---------------------------------------------------------------------------------------------------------------------
INSIDE = ("upper right", "upper left", "lower right", "lower left", "center right", "center left", "upper center", "lower center")


def entity_handle(e):
    return Line2D([0], [0], ls="none", marker=ENTITY[e][1], ms=ENTITY[e][3], mfc=INK if ENTITY[e][2] else "none", mec=INK, mew=MEW)


def legend_items(ax, handles, labels, ncol=None, locs=INSIDE, start=None):
    """legend(bty = "n") inside the plot at the first position of `locs`; `guard` tries the other positions, then more room, then below the plot. start="below": below the plot from the start."""
    ax._thesis_legend = (list(handles), list(labels), ncol or len(labels), tuple(locs))
    if start == "below":
        _make_legend(ax, "upper center", -0.27)
    else:
        _make_legend(ax, locs[0], None)


def legend_inside(ax, ents, ncol=None):
    """legend of model / scenario entities at the bottom of the plot (needs an empty band below 0: set_yrange(..., band=...))."""
    legend_items(ax, [entity_handle(e) for e in ents], [ENTITY[e][0] for e in ents], ncol=ncol, locs=("lower center",))


def _make_legend(ax, loc, anchor):
    handles, labels, ncol, _ = ax._thesis_legend
    old = ax.get_legend()
    if old is not None:
        old.remove()
    kw = dict(loc=loc, ncol=ncol, frameon=False, handletextpad=0.3, columnspacing=1.0, borderaxespad=0.35, fontsize=mpl.rcParams["font.size"] - 0.5)
    if anchor is not None:
        kw.update(bbox_to_anchor=(0.5, anchor), bbox_transform=ax.transAxes)
    return ax.legend(handles, labels, **kw)


def entity_handle_custom(marker, filled, ms, mew=MEW):
    return Line2D([0], [0], ls="none", marker=marker, ms=ms, mfc=INK if filled else "none", mec=INK, mew=mew)


def patch(color, hatch=None):
    return Patch(facecolor=color, edgecolor=INK, linewidth=0.8, hatch=hatch)


def line_handle(color=INK, ls="solid", lw=1.4, marker=None, ms=5.0, filled=True):
    return Line2D([0], [0], color=color, ls=LS[ls], lw=lw, marker=marker, ms=ms, mfc=color if filled else "white", mec=color, mew=0.9)


# ---------------------------------------------------------------------------------------------------------------------
# layout guard: no overlapping text, nothing outside the box, legend never on top of data
# ---------------------------------------------------------------------------------------------------------------------
def _render(fig):
    fig.canvas.draw()
    return fig.canvas.get_renderer()


def fig_renderer(fig):
    """draws the figure and returns the renderer (for text extents)."""
    return _render(fig)


def _boxes(artists, r):
    return [(a, a.get_window_extent(r)) for a in artists if a.get_visible() and getattr(a, "get_text", lambda: "x")()]


def _overlap(a, b, pad=1.5):
    return not (a.x1 + pad <= b.x0 or b.x1 + pad <= a.x0 or a.y1 + pad <= b.y0 or b.y1 + pad <= a.y0)


def _overlapping_pairs(items):
    out = []
    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            if _overlap(items[i][1], items[j][1]):
                out.append((items[i][0].get_text().replace("\n", " "), items[j][0].get_text().replace("\n", " ")))
    return out


def _all_texts(ax):
    t = list(ax.get_xticklabels()) + list(ax.get_yticklabels()) + [ax.xaxis.label, ax.yaxis.label] + list(ax.texts)
    leg = ax.get_legend()
    if leg is not None:
        t += list(leg.get_texts())
    return t


def _data_hits(ax, bbox, r):
    """number of data marks (points with marker radius, interval bars, caps, line segments, bars) that touch the bounding box (display coordinates). Marks with gid 'ignore' are skipped."""
    hits = 0
    for ln in ax.lines:
        if ln.get_gid() == "ignore":
            continue
        xy = ln.get_xydata()
        if len(xy) == 0:
            continue
        d = ax.transData.transform(xy)
        has_marker = ln.get_marker() not in (None, "None", "", " ")
        if has_marker:
            pad = ln.get_markersize() * ax.figure.dpi / 72 / 2
            hits += int(((d[:, 0] >= bbox.x0 - pad) & (d[:, 0] <= bbox.x1 + pad) & (d[:, 1] >= bbox.y0 - pad) & (d[:, 1] <= bbox.y1 + pad)).sum())
        if len(d) >= 2 and ln.get_linestyle() not in ("None", "none", "", " "):
            if MPath(d).intersects_bbox(bbox, filled=False):
                hits += 1
    for col in ax.collections:
        if not hasattr(col, "get_segments") or col.get_gid() == "ignore":
            continue
        for seg in col.get_segments():
            if len(seg) and MPath(ax.transData.transform(seg)).intersects_bbox(bbox, filled=False):
                hits += 1
    for p in ax.patches:
        if p.get_gid() == "ignore":
            continue
        if _overlap(p.get_window_extent(r), bbox, pad=0):
            hits += 1
    return hits


def guard(fig, ax, min_font=8.0):
    """Checks and repairs the layout before saving. Order: (1) x tick labels overlap -> smaller font down to `min_font`; (2) legend on top of data or outside the box -> other inside positions,
    more empty room below the axis, finally below the plot; (3) report what is still wrong (overlapping texts, text outside the box). Returns a list of notes; an empty list means clean."""
    notes = []
    r = _render(fig)
    fs = mpl.rcParams["xtick.labelsize"]
    while _overlapping_pairs(_boxes(ax.get_xticklabels(), r)) and fs > min_font:
        fs -= 0.5
        ax.tick_params(axis="x", labelsize=fs)
        r = _render(fig)
    if fs < mpl.rcParams["xtick.labelsize"]:
        notes.append(f"x tick labels shrunk to {fs:g} pt")
    leg = ax.get_legend()
    if leg is not None and hasattr(ax, "_thesis_legend"):
        locs = ax._thesis_legend[3]

        def bad():
            bb, axbb = leg.get_window_extent(r), ax.get_window_extent(r)
            inside = bb.x0 >= axbb.x0 - 1 and bb.x1 <= axbb.x1 + 1 and bb.y0 >= axbb.y0 - 1 and bb.y1 <= axbb.y1 + 1
            return (not inside) or _data_hits(ax, bb, r) > 0

        moved = False
        if bad():
            for loc in locs:
                leg = _make_legend(ax, loc, None)
                r = _render(fig)
                if not bad():
                    moved = True
                    break
        if bad():
            tries = 0
            while bad() and tries < 3 and ax.get_ylim()[0] < 0:
                lo, hi = ax.get_ylim()
                ax.set_ylim(lo * 1.35, hi)
                r = _render(fig)
                leg = ax.get_legend()
                tries += 1
        if bad():
            for anchor in (-0.30, -0.36, -0.42, -0.50):
                leg = _make_legend(ax, "upper center", anchor)
                r = _render(fig)
                if not _overlapping_pairs(_boxes(list(leg.get_texts()) + list(ax.get_xticklabels()) + [ax.xaxis.label], r)):
                    break
            notes.append("legend moved below the plot")
        elif moved:
            notes.append("legend moved to another position")
    pairs = _overlapping_pairs(_boxes(_all_texts(ax), r))
    if pairs:
        notes.append("overlapping texts: " + "; ".join(f"'{a}' / '{b}'" for a, b in pairs))
    axbb = ax.get_window_extent(r)
    for t in ax.texts:
        bb = t.get_window_extent(r)
        if not (bb.x0 >= axbb.x0 - 1 and bb.x1 <= axbb.x1 + 1 and bb.y0 >= axbb.y0 - 1 and bb.y1 <= axbb.y1 + 1):
            notes.append(f"text '{t.get_text()}' reaches outside the box")
    return notes


def save(fig, stem, outdir, formats=("png", "pdf"), dpi=600, tight=True):
    """tight=False keeps the canvas as set (panels that must line up in a row are saved with the same canvas and the same axes position)."""
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    paths = []
    for f in formats:
        p = outdir / f"{stem}.{f}"
        if tight:
            fig.savefig(p, dpi=dpi, bbox_inches="tight", pad_inches=0.04)
        else:
            fig.savefig(p, dpi=dpi)
        paths.append(p)
    plt.close(fig)
    return paths
