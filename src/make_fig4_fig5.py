"""make_fig4_fig5.py - Figs. 4 and 5 from the written outputs of the held-out scorers, never typed in:
  development set        data key log_dev, block "(2)" (unweighted)
  random-province test   data key log_random_province, "random_province WEIGHTED (primary)"
  earthen-region test    data key log_earthen_region, "earthen_region POOLED, WEIGHTED (primary)"; V2 rows
  mountain test          data key log_mountain, "DESIGN WEIGHT N_h / n_h" (the pre-registered stratum weight)
(keys are templates with {tag}). Fig. 4 = AUC with its 95 % CI per set and predictor (Table 5); Fig. 5 = mean predicted P(ES) against
the observed ES share per set. Style: figure_style.py. Outputs: <out>/Fig4.*, <out>/Fig5.*.
Usage: EXPOSURE_DATA=<json> python -I -X utf8 make_fig4_fig5.py <final tag> <mountain tag>"""
import os
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common  # noqa: E402
import figure_style as bf  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

common.set_data(os.environ["EXPOSURE_DATA"])
OUTD = Path(common.data_path("out"))
ORDER = ["cur", "rank", "census", "gem"]
DISPLAY = {"cur": "Current-stock version", "rank": "Building-ranking model alone", "census": "Census-share baseline",
           "gem": "GEM grid baseline"}
STD = {"cur": "NATIONAL", "rank": "STAGE 2 ALONE", "census": "baseline: census commune PS", "gem": "baseline: GEM 1 km cell"}
D1, TESTM = sys.argv[1], sys.argv[2]
SETS = [("Development set", Path(common.data_path("log_dev", tag=D1)), r"mean P \(observed", STD, "dev"),
        ("Random-province test", Path(common.data_path("log_random_province", tag=D1)), r"=== random_province WEIGHTED \(primary\)", STD, "std"),
        ("Earthen-region test", Path(common.data_path("log_earthen_region", tag=D1)), r"=== earthen_region POOLED, WEIGHTED \(primary\)",
         {**STD, "cur": "V2 NATIONAL", "rank": "V2 STAGE 2 ALONE"}, "std"),
        ("Mountain test", Path(common.data_path("log_mountain", tag=TESTM)), r"=== test M, DESIGN WEIGHT N_h / n_h",
         {"cur": "current-stock (V2 NATIONAL)", "rank": "building-ranking model alone", "census": "baseline: census commune PS",
          "gem": "baseline: GEM 1 km cell"}, "M")]
NUM = r"([0-9.]+)"


def parse(path, start, names, kind):
    lines = path.read_text(encoding="utf-8").splitlines()
    i0 = next(i for i, l in enumerate(lines) if re.search(start, l))
    out, obs = {}, None
    if kind == "dev":
        obs = float(re.search(r"observed " + NUM, lines[i0]).group(1))
    for k, key in names.items():
        if kind == "M":
            pat = re.compile(r"^\s*" + re.escape(key) + r"\s*\| AUC " + NUM + r" \[" + NUM + ", " + NUM + r"\].*mean P " + NUM +
                             r" vs observed " + NUM)
        elif kind == "dev":
            pat = re.compile(r"^\s*" + re.escape(key) + r"\s*\| " + NUM + r" \[" + NUM + ", " + NUM + r"\].*\| " + NUM + r"\s*$")
        else:
            pat = re.compile(r"^\s*" + re.escape(key) + r"\s*\| " + NUM + r" \[" + NUM + ", " + NUM + r"\].*\| " + NUM + " vs " + NUM)
        for l in lines[i0 + 1:]:
            m = pat.match(l)
            if m:
                g = [float(v) for v in m.groups()]
                out[k] = g[:4]
                if kind != "dev":
                    obs = g[4] if obs is None else obs
                    assert abs(obs - g[4]) < 1e-12, (path.name, k)
                break
        else:
            raise SystemExit(f"{key} not found after {start!r} in {path.name}")
    n = None
    for l in lines[max(0, i0 - 8):i0 + 2]:
        m = re.search(r"every predictor available:? (\d+)(?: labels)? \((?:PS|earthen or stone) (\d+)\)", l) or \
            re.search(r"test labels (\d+) \(PS (\d+)\)", l)
        if m:
            n = tuple(int(v) for v in m.groups())
    return out, obs, n


def fig4(data):
    bf.use("classic")
    fig, axes = bf.new_figure(height_mm=112, nrows=2, ncols=2, sharey=True, sharex=True)
    y = list(range(len(ORDER)))[::-1]
    for ax, (title, vals, obs, n) in zip(axes.flat, data):
        ax.axvline(0.5, color=bf.GREY, lw=0.6, ls=(0, (3, 2)), zorder=1)
        ax.axhline(1.5, color=bf.GREY, lw=0.5, zorder=1)
        for yi, k in zip(y, ORDER):
            auc, lo, hi = vals[k][:3]
            st, mk = (bf.MODEL, "o") if yi > 1.5 else (bf.BASELINE, "s")
            ax.plot([lo, hi], [yi, yi], color=st["color"], lw=1.0, solid_capstyle="butt", zorder=2)
            ax.plot([auc], [yi], marker=mk, ms=4.5, mfc=st["mfc"], mec=st["mec"], mew=0.9, ls="none", zorder=3)
        ax.set_xlim(0.4, 1.0); ax.set_xticks([0.5, 0.7, 0.9]); ax.set_xticks([0.4, 0.6, 0.8, 1.0], minor=True)
        ax.set_ylim(-0.6, len(ORDER) - 0.4); ax.set_yticks(y); ax.set_yticklabels([DISPLAY[k] for k in ORDER])
        ax.grid(axis="y", visible=False); ax.tick_params(axis="y", which="both", left=False, right=False)
        ax.tick_params(axis="x", labelbottom=True)
        ax.set_xlabel("AUC")
    bf.panel_labels_below(list(axes.flat))
    handles = [Line2D([], [], color=bf.BLUE, marker="o", mfc=bf.BLUE, mec=bf.BLUE, lw=1.0, ms=4.5, label="Model predictor"),
               Line2D([], [], color=bf.DARK_GREY, marker="s", mfc="white", mec=bf.DARK_GREY, lw=1.0, ms=4.5, label="Baseline"),
               Line2D([], [], color=bf.GREY, lw=0.6, ls=(0, (3, 2)), label="AUC 0.5 (chance)")]
    fig.legend(handles=handles, loc="outside lower center", ncols=3)
    print("Fig4 check:", bf.check_figure(fig))
    return fig


def fig5(data):
    bf.use("classic")
    fig, ax = bf.new_figure(height_mm=72)
    y = list(range(len(data)))[::-1]
    MK = {"cur": dict(marker="o", mfc=bf.BLUE, mec=bf.BLUE), "rank": dict(marker="D", mfc="white", mec=bf.BLUE),
          "census": dict(marker="s", mfc="white", mec=bf.DARK_GREY), "gem": dict(marker="^", mfc=bf.DARK_GREY, mec=bf.DARK_GREY)}
    OFF = {"cur": 0.18, "rank": 0.06, "census": -0.06, "gem": -0.18}
    for yi, (title, vals, obs, n) in zip(y, data):
        ax.plot([obs, obs], [yi - 0.32, yi + 0.32], color=bf.BLACK, lw=1.4, zorder=2, solid_capstyle="butt")
        for k in ORDER:
            ax.plot([vals[k][3]], [yi + OFF[k]], ls="none", ms=4.2, mew=0.9, zorder=3, **MK[k])
    ax.set_yticks(y); ax.set_yticklabels([t for t, *_ in data]); ax.set_ylim(-0.6, len(data) - 0.4)
    ax.set_xlim(0, 0.5); ax.set_xticks([0, 0.1, 0.2, 0.3, 0.4, 0.5])
    ax.set_xlabel("Share of earthen-or-stone buildings (mean P(ES) for the predictors)")
    ax.grid(axis="y", visible=False); ax.tick_params(axis="y", which="both", left=False, right=False)
    handles = [Line2D([], [], color=bf.BLACK, lw=1.4, marker="|", ms=0, label="Observed share")] + \
              [Line2D([], [], ls="none", ms=4.2, mew=0.9, label=DISPLAY[k], **MK[k]) for k in ORDER]
    handles[0] = Line2D([], [], color=bf.BLACK, lw=1.4, label="Observed share")
    fig.legend(handles=handles, loc="outside lower center", ncols=2)
    print("Fig5 check:", bf.check_figure(fig))
    return fig


def main():
    data = []
    for title, p, start, names, kind in SETS:
        vals, obs, n = parse(p, start, names, kind)
        data.append((title, vals, obs, n))
        print(title, "n (ES):", n, "observed", obs, {k: vals[k] for k in ORDER})
    bf.save(fig4(data), "Fig4", OUTD)
    bf.save(fig5(data), "Fig5", OUTD)


if __name__ == "__main__":
    main()
