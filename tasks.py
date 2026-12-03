"""Plotting functions for Project 2 — classifier visualization on the Iris dataset.

Design rule of this module: **fitting and plotting stay separate**.
Everything here receives values that were already computed by ``main.py`` (or by
``extension.py``); no function in this file trains a model or touches the raw
data pipeline.  That keeps every figure a pure function of its inputs, so the
same code can draw the logistic-regression figure, the random-forest figure and
the saved-state animation without any duplicated logic.

Coordinate conventions used throughout the project
--------------------------------------------------
* 2D tasks (Task #1): ``X[:, 0]`` = petal length x3, ``X[:, 1]`` = petal width x4,
  both in centimetres.
* 3D tasks (Task #2 / #3): features are sepal width x2, petal length x3,
  petal width x4, in that order, all in centimetres and in *raw* units.
* Class codes follow ``sklearn.datasets.load_iris``:
  0 = setosa, 1 = versicolor, 2 = virginica.
"""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

# ---------------------------------------------------------------------------
# Shared style constants.  Keeping the colours in one place guarantees that a
# species has exactly the same colour in every figure of the report, which is
# what lets the reader compare the panels.
# ---------------------------------------------------------------------------
SPECIES_NAMES = ("setosa", "versicolor", "virginica")
SPECIES_COLORS = ("#4C72B0", "#DD8452", "#55A868")   # blue / orange / green
CLASS_COLORS = list(SPECIES_COLORS)

# Integer class labels 0,1,2 are drawn with these contour boundaries, so each
# band covers exactly one label (-0.5 < 0 < 0.5 < 1 < 1.5 < 2 < 2.5).
REGION_LEVELS = np.array([-0.5, 0.5, 1.5, 2.5])

LABEL_2D = ("Petal length $x_3$ (cm)", "Petal width $x_4$ (cm)")
LABEL_3D = ("Sepal width $x_2$ (cm)", "Petal length $x_3$ (cm)", "Petal width $x_4$ (cm)")

POINT_SIZE = 26
EDGE = dict(edgecolors="white", linewidths=0.6)


def _softmax(logits: np.ndarray) -> np.ndarray:
    """Numerically stable softmax over the last axis (shifted by the row max)."""
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=1, keepdims=True)


# ---------------------------------------------------------------------------
# Task #1, slides 43-46 — 2D decision regions
# ---------------------------------------------------------------------------
def plot_regions(ax, xx, yy, region, X, y, title="Predicted class regions"):
    """Draw the predicted class region of one classifier plus the flowers.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        2D axes supplied by ``main.py``.
    xx, yy : ndarray, shape (ny, nx)
        Mesh coordinates of the probe grid, already in centimetres.
    region : ndarray, shape (ny, nx)
        Predicted class label (0/1/2) at every probe coordinate.
    X : ndarray, shape (150, 2)
        Observed petal length / petal width, all 150 flowers.
    y : ndarray, shape (150,)
        Observed species codes.

    The region is a *prediction* on synthetic probe points, not data: it is the
    model evaluated on the regular grid that ``main.py`` built.  The flowers are
    the measurements.  Drawing both on the same axes is what exposes where the
    two disagree.
    """
    # 1. Filled regions: one colour band per predicted label.  ``alpha`` keeps
    #    the markers readable on top of the fill.
    ax.contourf(xx, yy, region, levels=REGION_LEVELS, colors=CLASS_COLORS,
                alpha=0.22, extend="neither")

    # 2. Class boundaries = where the predicted integer label jumps.  A thin
    #    dashed line makes the shape of the region explicit.
    ax.contour(xx, yy, region, levels=[0.5, 1.5], colors="0.35",
               linewidths=0.9, linestyles="--")

    # 3. Observed flowers, one scatter call per species so the legend is exact.
    for code, name in enumerate(SPECIES_NAMES):
        mask = y == code
        ax.scatter(X[mask, 0], X[mask, 1], s=POINT_SIZE,
                   c=SPECIES_COLORS[code], label=name, zorder=3, **EDGE)

    # 4. Axes: identical limits for every classifier so the panels are directly
    #    comparable; units are stated because the numbers alone are ambiguous.
    ax.set_xlim(xx.min(), xx.max())
    ax.set_ylim(yy.min(), yy.max())
    ax.set_xlabel(LABEL_2D[0])
    ax.set_ylabel(LABEL_2D[1])
    ax.set_title(title, fontsize=11)
    ax.legend(loc="upper left", fontsize=8, framealpha=0.9)
    ax.grid(alpha=0.15)


# ---------------------------------------------------------------------------
# Task #1, slides 47-49 — probability maps for each classifier
# ---------------------------------------------------------------------------
def plot_probabilities(axes, xx, yy, probabilities, class_names,
                       cmap="viridis"):
    """Draw one probability panel per species on a common 0-1 scale.

    Parameters
    ----------
    axes : sequence of 3 matplotlib.axes.Axes
        One panel per class, created by ``main.py``.
    probabilities : ndarray, shape (ny, nx, n_classes)
        ``predict_proba`` output on the probe grid.  Column ``k`` of the last
        axis must already correspond to ``class_names[k]`` — ``main.py`` builds
        it from ``model.classes_``, so the column order follows the model.
    class_names : sequence of str
        Species names in the same order as the probability columns.

    Every panel uses the same ``levels`` and the same ``vmin=0, vmax=1``, so a
    given shade means the same probability in all three panels.  Rescaling each
    panel independently would hide the fact that the three probabilities sum to
    one and would make the panels incomparable.
    """
    levels = np.linspace(0.0, 1.0, 21)          # 0.05 steps → smooth banding
    for k, ax in enumerate(axes):
        p = probabilities[..., k]
        filled = ax.contourf(xx, yy, p, levels=levels, cmap=cmap,
                             vmin=0.0, vmax=1.0, extend="neither")

        ax.set_xlim(xx.min(), xx.max())
        ax.set_ylim(yy.min(), yy.max())
        ax.set_xlabel(LABEL_2D[0], fontsize=9)
        ax.set_ylabel(LABEL_2D[1], fontsize=9)
        ax.set_title(f"P(prediction = {class_names[k]})", fontsize=10)
        ax.tick_params(labelsize=8)

        # One colorbar per panel, ticked at 0 / 0.5 / 1: the scale is the same
        # everywhere, so the numbers stay readable without a shared colorbar.
        bar = ax.figure.colorbar(filled, ax=ax, fraction=0.046, pad=0.03)
        bar.set_ticks([0.0, 0.5, 1.0])
        bar.ax.tick_params(labelsize=8)


# ---------------------------------------------------------------------------
# Task #2, slides 50-52 — binary decision plane
# ---------------------------------------------------------------------------
def _clip_halfplane(polygon, f, keep_above):
    """Sutherland-Hodgman clip of a convex polygon against one half-plane.

    ``polygon`` is a list of (x2, x3) vertices, ``f`` maps a vertex to the signed
    distance of the linear function used as the clipping line.  Only the linear
    case is needed here, which is why an explicit intersection parameter ``t``
    is enough instead of a general root finder.
    """
    out = []
    n = len(polygon)
    for i in range(n):
        a, b = polygon[i], polygon[(i + 1) % n]
        sa, sb = f(a), f(b)
        a_in, b_in = (sa >= 0) if keep_above else (sa <= 0), \
                     (sb >= 0) if keep_above else (sb <= 0)
        if a_in:
            out.append(a)
        if a_in != b_in:
            # sa - sb is non-zero on a crossing, so the division is safe.
            t = sa / (sa - sb)
            out.append((a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])))
    return out


def plot_boundary_3d(ax, model, X, y):
    """Draw the observed flowers and the plane where P(virginica) = 0.5.

    Parameters
    ----------
    model : fitted binary ``LogisticRegression``
        Fitted on **raw** units with 100 non-setosa flowers, ``classes_ = [1, 2]``.
    X : ndarray, shape (100, 3)
        Columns are sepal width x2, petal length x3, petal width x4 (cm).
    y : ndarray, shape (100,)
        Species codes 1 (versicolor) or 2 (virginica).

    Geometry
    --------
    A logistic model scores ``z = w2*x2 + w3*x3 + w4*x4 + b``.  The decision
    boundary is the iso-surface ``z = 0``, which is a plane because ``z`` is
    linear in the features.  Solving for x4 gives

        x4 = -(b + w2*x2 + w3*x3) / w4

    so the plane only has to be evaluated on a 2D grid of (x2, x3) values; x4 is
    then determined.  The normal vector of the plane is ``(w2, w3, w4)`` / ||w||,
    i.e. the direction in which ``P(virginica)`` grows fastest.

    The plane is unbounded while the axes are not, so the drawn patch is the
    exact intersection of the plane with the axis box: clip the (x2, x3)
    rectangle with the two x4 limits, then lift the remaining polygon onto the
    plane.  Drawing a rectangle and hiding the outside with NaN cells instead
    produces ragged, half-transparent seams that look like a folded surface.
    """
    w2, w3, w4 = model.coef_.ravel()
    b = float(model.intercept_[0])

    # Axis limits: the observed data plus a small margin, so the plane is shown
    # where the flowers actually are instead of over an arbitrary box.
    pad = 0.15
    limits = [(X[:, k].min() - pad, X[:, k].max() + pad) for k in range(3)]
    (x2_lo, x2_hi), (x3_lo, x3_hi), (x4_lo, x4_hi) = limits

    # x4 as a function of the two free coordinates.
    def x4_of(p):
        return -(b + w2 * p[0] + w3 * p[1]) / w4

    # Start from the (x2, x3) rectangle and cut it twice: x4 >= x4_lo and
    # x4 <= x4_hi.  The result stays convex, so vertex order is preserved.
    polygon = [(x2_lo, x3_lo), (x2_hi, x3_lo), (x2_hi, x3_hi), (x2_lo, x3_hi)]
    polygon = _clip_halfplane(polygon, lambda p: x4_of(p) - x4_lo, keep_above=True)
    polygon = _clip_halfplane(polygon, lambda p: x4_hi - x4_of(p), keep_above=True)

    if len(polygon) >= 3:
        vertices = [(p[0], p[1], x4_of(p)) for p in polygon]
        patch = Poly3DCollection([vertices], facecolor="#B4B4B4", alpha=0.50,
                                 edgecolor="#5F5F5F", linewidths=1.0)
        ax.add_collection3d(patch)

        # The plane's normal (w2, w3, w4) points where P(virginica) grows
        # fastest.  Drawing it turns the patch from "a grey sheet" into "a plane
        # with a direction", which is the whole point of the geometry.
        centre = np.mean(np.asarray(vertices), axis=0)
        normal = np.array([w2, w3, w4])
        normal = normal / np.linalg.norm(normal) * 0.9
        ax.quiver(*centre, *normal, color="#222222", linewidth=2.0,
                  arrow_length_ratio=0.35)
        ax.text(*(centre + normal * 1.05 + np.array([0, 0, 0.10])),
                "normal", fontsize=7, color="0.15")
    else:                                    # plane misses the box entirely
        print("warning: decision plane does not intersect the plotted box")

    # Observed flowers, coloured by species.
    for code in (1, 2):
        mask = y == code
        ax.scatter(X[mask, 0], X[mask, 1], X[mask, 2], s=18,
                   c=SPECIES_COLORS[code], label=SPECIES_NAMES[code],
                   depthshade=False, **EDGE)

    ax.set_xlim(x2_lo, x2_hi)
    ax.set_ylim(x3_lo, x3_hi)
    ax.set_zlim(x4_lo, x4_hi)
    ax.set_xlabel(LABEL_3D[0], fontsize=9, labelpad=6)
    ax.set_ylabel(LABEL_3D[1], fontsize=9, labelpad=12)
    ax.set_zlabel(LABEL_3D[2], fontsize=9, labelpad=8)
    ax.tick_params(labelsize=8)
    ax.set_title("Decision plane  $P(\\mathrm{virginica}) = 0.5$", fontsize=11)
    ax.view_init(elev=32, azim=-72)

    # Rebuild the legend by hand: the surface and the scatters are different
    # artist types, so a proxy list is clearer than trusting autodetection.
    handles = [Line2D([], [], marker="o", ls="", markersize=6,
                      color=SPECIES_COLORS[c], label=SPECIES_NAMES[c])
               for c in (1, 2)]
    handles.append(Patch(facecolor="#8C8C8C", alpha=0.45, label="z = 0 plane"))
    ax.legend(handles=handles, loc="upper left", fontsize=8, framealpha=0.9)


# ---------------------------------------------------------------------------
# Task #3, slide 53 — probabilities in 3D
# ---------------------------------------------------------------------------
def plot_probability_3d(ax, model, X, y, n_probe=13):
    """Colour a 3D lattice of probe points by P(virginica).

    Parameters
    ----------
    model : fitted binary ``LogisticRegression`` (raw units, ``classes_ = [1, 2]``)
    X, y : the 100 non-setosa flowers (columns x2, x3, x4 in cm)
    n_probe : int
        Probe values per axis, so the model is evaluated on n_probe**3 inputs.
        13**3 = 2197 is dense enough to show the gradient and sparse enough that
        individual dots stay visible at 8 x 6 inches.

    Why a *fixed* 0-1 scale matters
    --------------------------------
    The colour map is bound to ``vmin=0, vmax=1`` instead of the observed range.
    Otherwise a volume where every probe lies between 0.55 and 0.60 would be
    painted with the full rainbow and would look far more confident than it is.

    Why the probability column is chosen by class code
    --------------------------------------------------
    ``model.classes_`` is ``[1, 2]`` (versicolor, virginica), so column 1 is the
    virginica probability.  Reading ``[:, 1]`` blindly would still work here, but
    looking the column up from ``classes_`` keeps the code correct if the class
    order ever changes.
    """
    col = list(model.classes_).index(2)      # column of P(virginica)

    pad = 0.15
    g2 = np.linspace(X[:, 0].min() - pad, X[:, 0].max() + pad, n_probe)
    g3 = np.linspace(X[:, 1].min() - pad, X[:, 1].max() + pad, n_probe)
    g4 = np.linspace(X[:, 2].min() - pad, X[:, 2].max() + pad, n_probe)
    G2, G3, G4 = np.meshgrid(g2, g3, g4, indexing="ij")

    # Flatten to (N, 3) because predict_proba expects one sample per row.
    # ``P`` keeps the cube shape in case a slice is wanted later; the scatter
    # below only needs the flattened values.
    probe = np.column_stack([G2.ravel(), G3.ravel(), G4.ravel()])
    P = model.predict_proba(probe)[:, col].reshape(G2.shape)

    cmap = plt.get_cmap("viridis")
    norm = Normalize(vmin=0.0, vmax=1.0)

    # 1. The probe lattice: one dot per probe coordinate, coloured by its
    #    predicted probability.  The regular spacing is deliberate — it lets the
    #    reader see that these are synthetic model inputs on a grid, not
    #    measurements.  ``vmin/vmax`` stay at 0/1 for every dot.
    ax.scatter(probe[:, 0], probe[:, 1], probe[:, 2], c=P.ravel(), cmap=cmap,
               norm=norm, s=22, alpha=0.9, depthshade=False, linewidths=0)

    # 2. Observed flowers: larger markers with black edges, so measurements and
    #    synthetic probes cannot be confused at a glance.
    for code in (1, 2):
        mask = y == code
        ax.scatter(X[mask, 0], X[mask, 1], X[mask, 2], s=24,
                   c=SPECIES_COLORS[code], depthshade=False,
                   edgecolors="black", linewidths=0.45, alpha=0.95)

    ax.set_xlim(g2[0], g2[-1])
    ax.set_ylim(g3[0], g3[-1])
    ax.set_zlim(g4[0], g4[-1])
    ax.set_xlabel(LABEL_3D[0], fontsize=8, labelpad=4)
    ax.set_ylabel(LABEL_3D[1], fontsize=8, labelpad=10)
    ax.set_zlabel(LABEL_3D[2], fontsize=8, labelpad=6)
    ax.tick_params(labelsize=7, pad=1)
    ax.zaxis.set_tick_params(pad=3)
    ax.set_title("$P(\\mathrm{virginica})$ over a 3D probe lattice", fontsize=11)
    ax.view_init(elev=22, azim=-58)

    # ScalarMappable is needed because the coloured artists are 3D surfaces.
    mappable = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    mappable.set_array(P)
    bar = ax.figure.colorbar(mappable, ax=ax, shrink=0.55, pad=0.14)
    bar.set_label("$P(\\mathrm{virginica})$", fontsize=8)
    bar.set_ticks([0.0, 0.5, 1.0])
    bar.ax.tick_params(labelsize=7)


# ---------------------------------------------------------------------------
# Task #4, slides 54-57 — optional hook for a saved-state extension
# ---------------------------------------------------------------------------
def draw_frame(ax, state, grid, shape, X, y):
    """Draw one animation frame from a saved (W, b) pair — no retraining.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
    state : dict
        ``{"W": (2, 3), "b": (3,), "mean": (2,), "scale": (2,),
           "epoch": int, "val_acc": float}``.
        ``W``/``b`` are one row of ``data/learning_states.npz``; ``mean``/``scale``
        are the training-split scaler statistics, needed because the saved
        weights live in standardised space while the plot is in centimetres.
    grid : ndarray, shape (N, 2)
        Flattened probe grid in **raw** centimetres (row-major, same order as
        ``np.meshgrid(x, y)``).
    shape : tuple (ny, nx)
        Shape used to fold the flat grid back into a 2D image.
    X, y : observed flowers (petal length, petal width) and their species codes.

    The forward pass here is exactly ``softmax(((x - mean) / scale) @ W + b)``:
    the same arithmetic that produced the accuracy stored in the history file.
    Recomputing it from the saved weights is what proves the animation is a
    replay of the training run and not a re-fit.
    """
    W = np.asarray(state["W"], dtype=float)
    b = np.asarray(state["b"], dtype=float)

    # Raw centimetres -> standardised units, then one linear layer.
    standardised = (grid - state["mean"]) / state["scale"]
    probabilities = _softmax(standardised @ W + b)
    region = probabilities.argmax(axis=1).reshape(shape)

    xx = grid[:, 0].reshape(shape)
    yy = grid[:, 1].reshape(shape)

    ax.contourf(xx, yy, region, levels=REGION_LEVELS, colors=CLASS_COLORS,
                alpha=0.22, extend="neither")
    ax.contour(xx, yy, region, levels=[0.5, 1.5], colors="0.35",
               linewidths=0.8, linestyles="--")

    for code, name in enumerate(SPECIES_NAMES):
        mask = y == code
        ax.scatter(X[mask, 0], X[mask, 1], s=12, c=SPECIES_COLORS[code],
                   label=name, zorder=3, **EDGE)

    ax.set_xlim(xx.min(), xx.max())
    ax.set_ylim(yy.min(), yy.max())
    ax.set_xlabel(LABEL_2D[0], fontsize=9)
    ax.set_ylabel(LABEL_2D[1], fontsize=9)
    ax.set_title(f"epoch {state['epoch']:3d}   validation accuracy "
                 f"{state['val_acc'] * 100:5.1f}%", fontsize=10)
    ax.tick_params(labelsize=8)
