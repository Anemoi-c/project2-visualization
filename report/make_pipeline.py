"""Draw the report's overview illustration (figure 1).

The figure separates what the assignment supplied (grey), the data files (teal)
and the code written for this submission (red), which is what the "highlight
your part in red" requirement asks for.  It is generated with Matplotlib so the
report can be rebuilt from source and so its colours match the other figures.

Run from the project root:  python report/make_pipeline.py
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT = Path(__file__).resolve().parent / "figs" / "pipeline.png"

SUPPLIED = dict(face="#EEF1F5", edge="#94A0AC", text="#25303B")   # given code
DATA = dict(face="#E3F1EC", edge="#5C9E85", text="#1F4A3B")       # data files
MINE = dict(face="#FBE3E3", edge="#C0392B", text="#7B1E14")       # my code
OUTPUT = dict(face="#FFF6E0", edge="#C9A227", text="#5A4708")     # figures


def box(ax, x, y, w, h, title, sub="", style=SUPPLIED, fs=8.6, sfs=7.3):
    """Rounded box with a bold title and an optional smaller second line."""
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h,
                                boxstyle="round,pad=0.03,rounding_size=0.08",
                                linewidth=1.25, facecolor=style["face"],
                                edgecolor=style["edge"], zorder=2))
    if sub:
        ax.text(x, y + 0.10, title, ha="center", va="center", fontsize=fs,
                color=style["text"], fontweight="bold", zorder=3)
        ax.text(x, y - 0.13, sub, ha="center", va="center", fontsize=sfs,
                color=style["text"], zorder=3)
    else:
        ax.text(x, y, title, ha="center", va="center", fontsize=fs,
                color=style["text"], fontweight="bold", zorder=3)


def arrow(ax, p0, p1, color="#7A8794", ls="-", rad=0.0, lw=1.15):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=11,
                                 linewidth=lw, color=color, linestyle=ls,
                                 shrinkA=1, shrinkB=1,
                                 connectionstyle=f"arc3,rad={rad}", zorder=1))


def lane(ax, y, number, title):
    ax.text(0.10, y + 0.14, number, fontsize=9.5, fontweight="bold",
            color="#C0392B", va="center")
    ax.text(0.10, y - 0.16, title, fontsize=8.4, color="#3D4854", va="center")


def main():
    fig, ax = plt.subplots(figsize=(12.6, 5.7))
    ax.set_xlim(0, 12.6)
    ax.set_ylim(0, 5.7)
    ax.axis("off")

    # ---------------- lane 1: 2D comparison (Task 1) -------------------
    y1 = 4.72
    lane(ax, y1, "Task 1", "2D regions &\nprobabilities")
    box(ax, 1.75, y1, 1.55, 0.62, "Iris data", "150 × 4 features", SUPPLIED)
    box(ax, 3.75, y1, 1.95, 0.62, "petal $x_3$, $x_4$", "stratified 105 / 45\nscaler on train",
        SUPPLIED, sfs=6.9)
    box(ax, 6.15, y1 + 0.40, 1.55, 0.46, "logistic reg.", "", SUPPLIED, fs=8.0)
    box(ax, 6.15, y1 - 0.40, 1.55, 0.46, "random forest", "100 trees", SUPPLIED, fs=8.0)
    box(ax, 8.75, y1, 2.30, 0.66, "2D plotting",
        "plot_regions() · plot_probabilities()", MINE, sfs=6.6)
    box(ax, 11.45, y1, 1.35, 0.62, "4 figures", "PNG", OUTPUT)

    arrow(ax, (2.53, y1), (2.77, y1))
    arrow(ax, (4.73, y1), (4.78, y1 + 0.30), rad=-0.25)
    arrow(ax, (4.73, y1), (4.78, y1 - 0.30), rad=0.25)
    arrow(ax, (6.93, y1 + 0.40), (7.60, y1 + 0.12), rad=-0.10)
    arrow(ax, (6.93, y1 - 0.40), (7.60, y1 - 0.12), rad=0.10)
    arrow(ax, (9.90, y1), (10.78, y1))

    # ---------------- lane 2: 3D geometry (Tasks 2 and 3) ------------
    y2 = 2.98
    lane(ax, y2, "Tasks 2–3", "3D geometry")
    box(ax, 1.95, y2, 1.95, 0.62, "100 flowers", "$x_2, x_3, x_4$ in cm", DATA)
    box(ax, 4.30, y2, 1.75, 0.62, "binary logistic", "raw units, $z = 0$", SUPPLIED)
    box(ax, 6.70, y2, 2.05, 0.66, "plot_boundary_3d()", "exact clipped plane", MINE)
    box(ax, 9.20, y2, 2.20, 0.66, "plot_probability_3d()", "probe lattice, $P$ = 0–1", MINE)
    box(ax, 11.55, y2, 1.35, 0.62, "2 figures", "PNG", OUTPUT)

    arrow(ax, (2.93, y2), (3.43, y2))
    arrow(ax, (5.18, y2), (5.68, y2))
    arrow(ax, (7.73, y2), (8.10, y2))
    arrow(ax, (10.30, y2), (10.88, y2))

    # ---------------- lane 3: replay extension (Task 4) --------------
    y3 = 1.08
    lane(ax, y3, "Task 4", "replay\n(extension)")
    box(ax, 1.95, y3 + 0.40, 1.95, 0.48, "learning_states.npz", "301 × (W, b)", DATA, fs=8.0)
    box(ax, 1.95, y3 - 0.40, 1.95, 0.48, "learning_history.csv", "accuracy per epoch", DATA, fs=8.0)
    box(ax, 5.10, y3, 2.20, 0.66, "draw_frame()", "softmax, no refit", MINE)
    box(ax, 7.90, y3, 2.20, 0.66, "learning_replay.gif", "101 frames", OUTPUT)
    box(ax, 10.55, y3, 2.20, 0.66, "learning_summary.png", "4 epochs + curve", OUTPUT)

    arrow(ax, (2.93, y3 + 0.40), (3.98, y3 + 0.12), rad=-0.12)
    arrow(ax, (2.93, y3 - 0.40), (6.22, y3 - 0.36), rad=0.10, ls="--")
    arrow(ax, (6.22, y3), (6.80, y3))
    arrow(ax, (9.02, y3), (9.43, y3))
    arrow(ax, (6.22, y3 - 0.36), (9.55, y3 - 0.36), rad=-0.18, ls="--")

    # ---------------- legend -----------------------------------------
    handles = []
    for style, label in ((SUPPLIED, "supplied pipeline"),
                         (MINE, "code written for this submission"),
                         (DATA, "provided data"),
                         (OUTPUT, "generated output")):
        handles.append(FancyBboxPatch((0, 0), 0.3, 0.18,
                                      boxstyle="round,pad=0.01,rounding_size=0.03",
                                      facecolor=style["face"], edgecolor=style["edge"],
                                      linewidth=1.1, label=label))
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, -0.02),
              ncol=4, frameon=False, fontsize=8.2, handlelength=1.3,
              columnspacing=2.2)

    fig.tight_layout()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=200, bbox_inches="tight")
    print("SAVED", OUT)


if __name__ == "__main__":
    main()
