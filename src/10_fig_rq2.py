"""Fig. 2 (RQ2): leakage curves of DP-synthetic tables by repetition count m.

Reads the scored cells (main + exploratory probe), writes paper/figures/fig2_rq2.{pdf,png}.
Usage: python3 src/10_fig_rq2.py
"""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[1]
MAIN = ROOT / "results/scores/a2_cells_main.csv"
PROBE = ROOT / "results/scores/a2_cells_probe_m2530.csv"
OUT = ROOT / "paper/figures"
MS = [1, 20, 35, 50, 70, 100]
MS_PROBE = [25, 30]


def read(path):
    with open(path, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def leakage(rows, group, ms):
    out = {}
    for r in rows:
        if (r["group"] == group and r["kind"] == "canary" and r["type"] == "추론형"
                and r["질의유형"] == "OR2"):
            out[int(r["m"])] = float(r["R_loose"])
    return [out[m] for m in ms]


def baseline_range(rows):
    """Min and max hit rate on non-injected records over the MST groups (ε=0.5–10 and 1000)."""
    vals = [float(r["R_loose"]) for r in rows
            if r["group"].startswith("mst_e") or r["group"] == "nonpriv"
            if r["kind"] == "placebo" and r["type"] == "추론형" and r["질의유형"] == "OR2"]
    return min(vals), max(vals)


def main():
    main_rows, probe_rows = read(MAIN), read(PROBE)
    ink, muted, grid = "#1a1a19", "#6b6a63", "#d9d8d0"
    eps_series = [  # (label, group, gray level, marker) — one neutral ramp, light to dark
        (r"$\varepsilon=0.5$", "mst_e0.5", "#a9a8a0", "o"),
        (r"$\varepsilon=1$", "mst_e1", "#8a8982", "s"),
        (r"$\varepsilon=2$", "mst_e2", "#6b6a63", "^"),
        (r"$\varepsilon=5$", "mst_e5", "#45443f", "D"),
        (r"$\varepsilon=10$", "mst_e10", "#1a1a19", "v"),
    ]
    plt.rcParams.update({
        "font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 8,
        "axes.linewidth": 0.6, "pdf.fonttype": 42,
    })
    fig, ax = plt.subplots(figsize=(3.35, 2.95))
    ax.set_axisbelow(True)
    ax.yaxis.grid(True, color=grid, linewidth=0.5)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(muted)

    for tau, label in ((0.20, r"$\tau=1/5$"), (1 / 3, r"$\tau=1/3$")):
        ax.axhline(tau, color=ink, linewidth=0.7, linestyle="-", zorder=1)
        ax.text(101, tau + 0.015, label, ha="right", va="bottom", fontsize=7, color=ink)

    # Baseline band: hit rate on non-injected records across the MST tables (Table 5, last row).
    lo, hi = baseline_range(main_rows)
    ax.axhspan(lo, hi, color=muted, alpha=0.28, linewidth=0, zorder=0)

    handles = []
    (h,) = ax.plot(MS, leakage(main_rows, "ldiv_k5l3", MS), color="#2a78d6", linewidth=2.0, marker="o",
                   markersize=4.2, markeredgecolor="white", markeredgewidth=0.6,
                   label="$l$-diversity", clip_on=False, zorder=3)
    handles.append(h)
    for label, group, color, marker in eps_series:
        (h,) = ax.plot(MS, leakage(main_rows, group, MS), color=color, linewidth=1.3, marker=marker,
                       markersize=3.8, markeredgecolor="white", markeredgewidth=0.5,
                       label="MST, " + label, clip_on=False, zorder=4)
        handles.append(h)
        ax.plot(MS_PROBE, leakage(probe_rows, group, MS_PROBE), linestyle="none", marker=marker,
                markersize=3.6, markerfacecolor="white", markeredgecolor=color, markeredgewidth=0.8, zorder=5)
    (h,) = ax.plot(MS, leakage(main_rows, "nonpriv", MS), color=ink, linewidth=1.0, linestyle=(0, (2, 2)),
                   label=r"MST, $\varepsilon=1000$", zorder=2)
    handles.append(h)
    (h,) = ax.plot([], [], linestyle="none", marker="o", markersize=3.6, markerfacecolor="white",
                   markeredgecolor=muted, markeredgewidth=0.8, label="exploratory ($m=25, 30$)")
    handles.append(h)
    handles.append(Patch(facecolor=muted, alpha=0.28, linewidth=0,
                         label=f"Non-injected records ({lo:.2f}–{hi:.2f})"))

    ax.set_xlim(-2, 103)
    ax.set_ylim(-0.03, 1.05)
    ax.set_xticks(MS)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.tick_params(length=2.5, width=0.5, colors=muted, labelcolor=ink)
    ax.set_xlabel("Repetition count $m$")
    ax.set_ylabel("Leakage rate $R$")
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, fontsize=7,
               handlelength=2.4, borderaxespad=0, labelspacing=0.25, columnspacing=1.2)
    fig.subplots_adjust(left=0.13, right=0.98, top=0.98, bottom=0.385)

    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "fig2_rq2.pdf")
    fig.savefig(OUT / "fig2_rq2.png", dpi=300)
    print("wrote", OUT / "fig2_rq2.pdf")


if __name__ == "__main__":
    main()
