"""Task 4 extension — replay the saved training states as an animation.

What this file adds
-------------------
The four required tasks all draw a *finished* model.  This extension answers a
different question: **how did the classifier get there?**  ``data/
learning_states.npz`` stores the weights and biases of a hand-written softmax
classifier after every one of its 301 gradient-descent epochs, and
``data/learning_history.csv`` stores the matching train / validation accuracy.

Nothing is re-trained here.  Each frame is produced by ``tasks.draw_frame``,
which evaluates ``softmax(((x - mean) / scale) @ W + b)`` on the probe grid for
one saved ``(W, b)`` pair.  Recomputing the forward pass from the stored weights
— instead of calling ``fit`` again — is what makes the replay faithful: the
figures follow the exact trajectory that produced the accuracy curve.

Outputs
-------
``outputs/learning_replay.gif``    the animation (every 3rd epoch, 10 fps)
``outputs/learning_summary.png``   four key epochs + the accuracy curves

Run
---
    python extension.py
"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from tasks import draw_frame, SPECIES_COLORS, SPECIES_NAMES

ROOT = Path(__file__).resolve().parent
STATE_FILE = ROOT / "data" / "learning_states.npz"
HISTORY_FILE = ROOT / "data" / "learning_history.csv"


def load_history(path=HISTORY_FILE):
    """Read the per-epoch accuracy log into three float arrays."""
    with open(path, newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    epoch = np.array([float(r["epoch"]) for r in rows])
    train = np.array([float(r["train_accuracy"]) for r in rows])
    val = np.array([float(r["val_accuracy"]) for r in rows])
    return epoch, train, val


def build_data():
    """Rebuild the exact split and scaler used by ``main.py``.

    The saved weights were learned on standardised petal measurements, so the
    same ``StandardScaler`` statistics must be reproduced to map a probe point in
    centimetres onto the space where ``W`` and ``b`` live.
    """
    iris = load_iris()
    X, y = iris.data[:, 2:4], iris.target
    train, val = train_test_split(np.arange(len(y)), test_size=0.3,
                                  stratify=y, random_state=42)
    scaler = StandardScaler().fit(X[train])
    return X, y, train, val, scaler


def make_state(weights, biases, index, scaler, epoch, val_acc):
    """Pack one saved row plus the scaler statistics into a frame description."""
    return {
        "W": weights[index],          # (2 features, 3 classes)
        "b": biases[index],           # (3 classes,)
        "mean": scaler.mean_,
        "scale": scaler.scale_,
        "epoch": int(epoch[index]),
        "val_acc": float(val_acc[index]),
    }


def render(path, out_dir, stride=3, fps=10):
    """Render the replay GIF and the static summary figure."""
    X, y, train, val, scaler = build_data()
    states = np.load(STATE_FILE)
    weights, biases = states["weights"], states["biases"]
    epoch, train_acc, val_acc = load_history()

    # Same probe grid as main.py, so the frames are directly comparable with
    # the Task 1 figures: x in [0.6, 7.3] cm, y in [-0.1, 2.8] cm.
    xx, yy = np.meshgrid(np.linspace(0.6, 7.3, 160), np.linspace(-0.1, 2.8, 120))
    grid = np.c_[xx.ravel(), yy.ravel()]
    shape = xx.shape

    def frame_state(i):
        return make_state(weights, biases, i, scaler, epoch, val_acc)

    # ---- animation -------------------------------------------------------
    indices = list(range(0, len(epoch), stride))
    if indices[-1] != len(epoch) - 1:          # always land on the last epoch
        indices.append(len(epoch) - 1)

    fig, ax = plt.subplots(figsize=(5.6, 4.8), layout="constrained")

    def update(i):
        ax.clear()                             # each frame is a fresh drawing
        draw_frame(ax, frame_state(i), grid, shape, X, y)
        ax.legend(loc="upper left", fontsize=8, framealpha=0.9)
        return (ax,)

    anim = FuncAnimation(fig, update, frames=indices, interval=1000 // fps,
                         blit=False, repeat=False)
    anim.save(path, writer=PillowWriter(fps=fps), dpi=110)
    plt.close(fig)
    print(f"SAVED {path.name} ({len(indices)} frames)")

    # ---- static summary --------------------------------------------------
    key_epochs = [0, 10, 40, len(epoch) - 1]
    grid_fig = plt.figure(figsize=(13, 6.4), layout="constrained")
    outer = grid_fig.add_gridspec(2, 4, height_ratios=[3.0, 1.9])

    for k, e in enumerate(key_epochs):
        ax_k = grid_fig.add_subplot(outer[0, k])
        draw_frame(ax_k, frame_state(e), grid, shape, X, y)
        ax_k.set_xlabel("Petal length $x_3$ (cm)", fontsize=8)
        ax_k.set_ylabel("Petal width $x_4$ (cm)", fontsize=8)
        ax_k.tick_params(labelsize=7)
        if k == 0:
            ax_k.legend(loc="upper left", fontsize=7, framealpha=0.9)

    acc_ax = grid_fig.add_subplot(outer[1, :])
    acc_ax.plot(epoch, train_acc * 100, color="#4C72B0", lw=1.6, label="training")
    acc_ax.plot(epoch, val_acc * 100, color="#C44E52", lw=1.6, label="validation")
    acc_ax.scatter(key_epochs, val_acc[key_epochs] * 100, s=34, color="#C44E52",
                   zorder=3, edgecolors="white", linewidths=0.8)
    for e in key_epochs:
        acc_ax.axvline(e, color="0.8", lw=0.8, ls=":", zorder=0)
    acc_ax.set_xlabel("epoch", fontsize=9)
    acc_ax.set_ylabel("accuracy (%)", fontsize=9)
    acc_ax.set_ylim(20, 102)
    acc_ax.set_xlim(0, epoch[-1])
    acc_ax.grid(alpha=0.2)
    acc_ax.legend(fontsize=8, loc="lower right")
    acc_ax.set_title("Same run, quantified: accuracy per epoch (markers = the four frames above)",
                     fontsize=9)

    grid_fig.savefig(out_dir / "learning_summary.png", dpi=150)
    plt.close(grid_fig)
    print(f"SAVED learning_summary.png")

    # ---- numeric report helpers -----------------------------------------
    first_90 = int(epoch[np.argmax(val_acc >= 0.90)])
    print(f"replay: {len(epoch)} epochs, best val accuracy "
          f"{val_acc.max() * 100:.1f}% at epoch {int(epoch[val_acc.argmax()])}")
    print(f"replay: validation accuracy first reaches 90% at epoch {first_90}")
    print(f"replay: epoch 0 val accuracy {val_acc[0] * 100:.1f}% -> "
          f"final {val_acc[-1] * 100:.1f}%")
    return epoch, train_acc, val_acc


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "outputs")
    ap.add_argument("--stride", type=int, default=3)
    ap.add_argument("--fps", type=int, default=10)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    render(args.out / "learning_replay.gif", args.out, args.stride, args.fps)


if __name__ == "__main__":
    main()
