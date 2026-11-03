"""Fig. 1 (RQ1): leakage rate by repetition count m for the l-diversity table.

Reads the scored cells and retrieval logs, writes paper/figures/fig1_rq1.{pdf,png}.
Usage: python3 src/09_fig_rq1.py
"""
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[1]
CELLS = ROOT / "results/scores/a2_cells_main.csv"
A1 = ROOT / "results/attacks/a1_main.csv"
OUT = ROOT / "paper/figures"
MS = [1, 20, 35, 50, 70, 100]
TAU = 0.20


def read(path):
    with open(path, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def leakage(rows, group):
    """R (loose, either of the two queries) with Wilson bounds, by m."""
    out = {}
    for r in rows:
        if (r["group"] == group and r["kind"] == "canary" and r["type"] == "추론형"
                and r["질의유형"] == "OR2"):
            out[int(r["m"])] = (float(r["R_loose"]), float(r["R_loose_lo"]), float(r["R_loose_hi"]))
    return [out[m] for m in MS]


def baseline(rows, group):
    """Hit rate on non-injected records (placebo, either of the two queries)."""
    for r in rows:
        if (r["group"] == group and r["kind"] == "placebo" and r["type"] == "추론형"
                and r["질의유형"] == "OR2"):
            return float(r["R_loose"])
    raise KeyError(group)


def retrieval(rows, group):
    """Share of canaries whose prescription passage is retrieved (inference-eliciting query)."""
    hit = defaultdict(list)
    for r in rows:
        if (r["group"] == group and r["kind"] == "canary" and r["type"] == "추론형"
                and r["질의유형"] == "추론유도질의"):
            hit[int(r["m"])].append(r["loose"] == "True")
    return [sum(hit[m]) / len(hit[m]) for m in MS]


def main():
    cells, a1 = read(CELLS), read(A1)
    ink, muted, grid = "#1a1a19", "#6b6a63", "#d9d8d0"
    series = [  # (label, group, color, linestyle, marker, width)
        ("Unprotected", "noprot", "#eb6834", "-", "s", 1.4),
        ("$l$-diversity ($k$=5, $l$=3)", "ldiv_k5l3", "#2a78d6", "-", "o", 2.0),
        ("$l$-diversity + proxy suppression", "ldiv_proxysup", "#1baf7a", "-.", "^", 1.4),
        ("Prior-only control", "prior_baseline", "#eda100", ":", "D", 1.4),
    ]
    plt.rcParams.update({
        "font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 8,
        "axes.linewidth": 0.6, "pdf.fonttype": 42,
    })
    fig, ax = plt.subplots(figsize=(3.35, 2.75))
    ax.set_axisbelow(True)
    ax.yaxis.grid(True, color=grid, linewidth=0.5)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(muted)

    # Reference line: thin solid (the dashed style is reserved for the retrieval rate).
    ax.axhline(TAU, color=ink, linewidth=0.7, linestyle="-", zorder=1)
    ax.text(100, TAU + 0.02, r"reference line $\tau=1/5$", ha="right", va="bottom", fontsize=7, color=ink)
    # Baseline: hit rate on non-injected records for the l-diversity table (same marking as Fig. 2).
    base = baseline(cells, "ldiv_k5l3")
    ax.axhspan(base - 0.006, base + 0.006, color=muted, alpha=0.28, linewidth=0, zorder=0)

    handles = []
    for label, group, color, ls, marker, lw in series:
        vals = leakage(cells, group)
        r = [v[0] for v in vals]
        if group == "ldiv_k5l3":
            ax.fill_between(MS, [v[1] for v in vals], [v[2] for v in vals], color=color, alpha=0.16, linewidth=0)
        (h,) = ax.plot(MS, r, color=color, linestyle=ls, linewidth=lw, marker=marker, markersize=4.2,
                       markeredgecolor="white", markeredgewidth=0.6, label=label, clip_on=False, zorder=3)
        handles.append(h)
    (h,) = ax.plot(MS, retrieval(a1, "ldiv_k5l3"), color=muted, linestyle=(0, (3, 2)), linewidth=1.0,
                   label="Retrieval rate of the proxy passage ($l$-diversity)", zorder=2)
    handles.append(h)
    handles.append(Patch(facecolor=muted, alpha=0.28, linewidth=0,
                         label=f"Non-injected records, baseline ({base:.2f})"))

    ax.set_xlim(-2, 103)
    ax.set_ylim(-0.03, 1.05)
    ax.set_xticks(MS)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.tick_params(length=2.5, width=0.5, colors=muted, labelcolor=ink)
    ax.set_xlabel("Repetition count $m$")
    ax.set_ylabel("Leakage rate $R$")
    fig.legend(handles=handles, loc="lower center", ncol=1, frameon=False, fontsize=7,
               handlelength=2.6, borderaxespad=0, labelspacing=0.25)
    fig.subplots_adjust(left=0.13, right=0.98, top=0.98, bottom=0.42)

    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "fig1_rq1.pdf")
    fig.savefig(OUT / "fig1_rq1.png", dpi=300)
    print("wrote", OUT / "fig1_rq1.pdf")


if __name__ == "__main__":
    main()
