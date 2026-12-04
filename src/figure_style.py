"""figure_style.py - figure helpers for the journal artwork (Springer small-format journal: figures at most 119 mm wide and 195 mm
high; lettering Arial / Helvetica 8-12 pt at final size; lines >= 0.1 mm (0.3 pt); vector art as EPS with embedded fonts, halftones as
TIFF >= 300 dpi; RGB; files named Fig1, Fig2, ...; no titles or captions inside the figure; colour never the only carrier of meaning).

Look ("classic"): boxed axes, light solid grid, mirrored inward ticks, boxed legends, panel letters (a), (b), (c) centred under each
panel, lettering >= 8 pt, lines >= 0.5 pt, markers as well as colours (colour-blind-safe blue / black / vermillion / green).

Usage (draw at final size, never scale afterwards):
    import figure_style as bf
    bf.use()
    fig, axes = bf.new_figure(height_mm=60, ncols=3, sharey=True)   # 119 mm wide
    ...
    bf.panel_labels_below(axes)
    problems = bf.check_figure(fig)            # font sizes, line widths, contrast, size
    bf.save(fig, "Fig5", outdir)               # Fig5.eps + Fig5.tif + Fig5.pdf + Fig5_preview.png
"""
from __future__ import annotations

import os
import tempfile
import warnings
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgba

MM = 1 / 25.4  # inches per mm
FULL_WIDTH_MM = 119.0  # small-format maximum width
MAX_HEIGHT_MM = 195.0  # small-format maximum height
MIN_LINE_PT = 0.283  # 0.1 mm
FONT_MIN_PT, FONT_MAX_PT = 8.0, 12.0

BLUE, VERMILLION, GREEN, PURPLE = "#0072B2", "#D55E00", "#009E73", "#CC79A7"
GREY, DARK_GREY, LIGHT_GREY = "#7F7F7F", "#4D4D4D", "#D0D0D0"
BLACK = "#000000"
# Role styles for "model vs reference" plots: filled colour for the method, open grey for baselines.
MODEL = dict(color=BLUE, mfc=BLUE, mec=BLUE)
BASELINE = dict(color=DARK_GREY, mfc="white", mec=DARK_GREY)

CLASSIC = """
font.family        : sans-serif
font.sans-serif    : Arial, Helvetica, Liberation Sans, DejaVu Sans
font.size          : 8
axes.titlesize     : 9
axes.labelsize     : 8
xtick.labelsize    : 8
ytick.labelsize    : 8
legend.fontsize    : 8
legend.title_fontsize : 8
figure.titlesize   : 9
mathtext.default   : regular

axes.linewidth     : 0.6
axes.edgecolor     : 262626
axes.labelcolor    : 000000
axes.spines.top    : True
axes.spines.right  : True
axes.grid          : True
axes.grid.which    : major
axes.axisbelow     : True
grid.color         : DCDCDC
grid.linewidth     : 0.5
grid.linestyle     : -

xtick.top          : True
ytick.right        : True
xtick.direction    : in
ytick.direction    : in
xtick.major.size   : 3
ytick.major.size   : 3
xtick.minor.size   : 1.5
ytick.minor.size   : 1.5
xtick.major.width  : 0.6
ytick.major.width  : 0.6
xtick.minor.width  : 0.5
ytick.minor.width  : 0.5
xtick.color        : 262626
ytick.color        : 262626
xtick.labelcolor   : 000000
ytick.labelcolor   : 000000

lines.linewidth    : 0.9
lines.markersize   : 3.5
patch.linewidth    : 0.6
hatch.linewidth    : 0.5
errorbar.capsize   : 0

legend.frameon     : True
legend.framealpha  : 1.0
legend.fancybox    : False
legend.edgecolor   : 262626
legend.facecolor   : white
legend.borderpad   : 0.4
legend.handlelength: 2.2
legend.handletextpad : 0.5
legend.labelspacing: 0.3
legend.borderaxespad : 0.4

axes.prop_cycle    : cycler('color', ['0072B2', '000000', 'D55E00', '009E73'])

figure.dpi         : 150
savefig.dpi        : 600
savefig.bbox       : standard
savefig.pad_inches : 0.0
savefig.transparent: False
savefig.facecolor  : white

ps.fonttype        : 42
pdf.fonttype       : 42
ps.papersize       : figure
"""


def use(style: str = "classic"):
    """Apply the figure look (Arial 8 pt, Type 42 fonts)."""
    assert style == "classic", style
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "classic.mplstyle"
        p.write_text(CLASSIC, encoding="utf-8")
        plt.style.use(str(p))


def new_figure(width_mm: float = FULL_WIDTH_MM, height_mm: float = 70.0, nrows=1, ncols=1, **subplot_kw):
    """Figure at final printed size. width <= 119 mm, height <= 195 mm (small-format journal)."""
    if width_mm > FULL_WIDTH_MM + 1e-6:
        raise ValueError(f"width {width_mm} mm > {FULL_WIDTH_MM} mm (small-format maximum)")
    if height_mm > MAX_HEIGHT_MM + 1e-6:
        raise ValueError(f"height {height_mm} mm > {MAX_HEIGHT_MM} mm")
    subplot_kw.setdefault("constrained_layout", True)
    fig, axes = plt.subplots(nrows, ncols, figsize=(width_mm * MM, height_mm * MM), **subplot_kw)
    return fig, axes


def panel_labels_below(axes, labels="abcdefghij", size=9, with_xlabel=True, gap_pt=2.0):
    """"(a)", "(b)", ... centred under each panel, below the tick labels and the x-axis label. Constrained layout makes room for
    them. The caption then names the panels: "(a) ..., (b) ..."."""
    from matplotlib.transforms import offset_copy

    rc = mpl.rcParams
    flat = list(axes.flat) if hasattr(axes, "flat") else list(axes) if isinstance(axes, (list, tuple)) else [axes]
    for i, ax in enumerate(flat):
        drop = rc["xtick.major.pad"] + 1.25 * rc["xtick.labelsize"] if isinstance(rc["xtick.labelsize"], (int, float)) \
            else rc["xtick.major.pad"] + 10
        if with_xlabel and ax.get_xlabel():
            drop += rc["axes.labelpad"] + 1.25 * (rc["axes.labelsize"] if isinstance(rc["axes.labelsize"], (int, float)) else 8)
        tr = offset_copy(ax.transAxes, fig=ax.figure, x=0, y=-(drop + gap_pt), units="points")
        ax.text(0.5, 0.0, f"({labels[i]})", transform=tr, fontsize=size, va="top", ha="center")


def _lum(c):
    r, g, b, _ = to_rgba(c)
    f = lambda v: v / 12.92 if v <= 0.03928 else ((v + 0.055) / 1.055) ** 2.4
    return 0.2126 * f(r) + 0.7152 * f(g) + 0.0722 * f(b)


def contrast(c1, c2="white"):
    l1, l2 = sorted([_lum(c1), _lum(c2)], reverse=True)
    return (l1 + 0.05) / (l2 + 0.05)


def check_figure(fig, verbose=True):
    """Return a list of problems: lettering outside 8-12 pt, text contrast < 4.5:1, lines < 0.283 pt, size limits, alpha < 1."""
    problems = []
    w, h = (v / MM for v in fig.get_size_inches())
    if w > FULL_WIDTH_MM + 0.5 or h > MAX_HEIGHT_MM + 0.5:
        problems.append(f"figure {w:.0f} x {h:.0f} mm exceeds {FULL_WIDTH_MM:.0f} x {MAX_HEIGHT_MM:.0f} mm")
    for t in fig.findobj(mpl.text.Text):
        if not t.get_visible() or not t.get_text().strip():
            continue
        s = t.get_fontsize()
        if s < FONT_MIN_PT - 1e-6 or s > FONT_MAX_PT + 1e-6:
            problems.append(f"text {t.get_text()[:30]!r} is {s:.1f} pt (allowed {FONT_MIN_PT:.0f}-{FONT_MAX_PT:.0f})")
        if contrast(t.get_color()) < 4.5:
            problems.append(f"text {t.get_text()[:30]!r} colour {t.get_color()} contrast {contrast(t.get_color()):.1f} < 4.5")
    for ln in fig.findobj(mpl.lines.Line2D):
        if ln.get_visible() and ln.get_linestyle() not in ("None", "", " ") and len(ln.get_xdata()) > 1:
            if ln.get_linewidth() < MIN_LINE_PT:
                problems.append(f"line width {ln.get_linewidth():.2f} pt < {MIN_LINE_PT} pt")
    for a in fig.findobj(lambda o: hasattr(o, "get_alpha")):
        al = a.get_alpha()
        if al is not None and al < 1:
            problems.append(f"{type(a).__name__} uses alpha {al}: EPS has no transparency (use a lighter solid colour)")
            break
    if verbose:
        print("check_figure:", "OK" if not problems else f"{len(problems)} problem(s)")
        for p in problems:
            print("   -", p)
    return problems


def save(fig, name: str, outdir, line_art: bool = True, preview_dpi: int = 200):
    """Write <name>.eps (vector, Type 42 fonts), <name>.pdf, <name>.tif (RGB; 600 dpi line art / 300 dpi halftone) and a
    <name>_preview.png. The TIFF is written uncompressed (valid for the journal; some Pillow / libtiff builds fail on compression)."""
    from PIL import Image

    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    dpi = 600 if line_art else 300
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*transparency.*")
        fig.savefig(outdir / f"{name}.eps", format="eps")
    fig.savefig(outdir / f"{name}.pdf", format="pdf")
    tmp = outdir / f"{name}__tmp.png"
    fig.savefig(tmp, dpi=dpi, format="png")
    with Image.open(tmp) as im:
        im.convert("RGB").save(outdir / f"{name}.tif", dpi=(dpi, dpi))  # no compression: see docstring
    os.remove(tmp)
    fig.savefig(outdir / f"{name}_preview.png", dpi=preview_dpi, format="png")
    w, h = (v / MM for v in fig.get_size_inches())
    print(f"saved {name}: {w:.0f} x {h:.0f} mm; EPS/PDF vector, TIFF {dpi} dpi RGB -> {outdir}")
