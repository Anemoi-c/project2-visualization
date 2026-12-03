# Project 2 · Classifier visualization — submission

[![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)](requirements.txt)
[![matplotlib](https://img.shields.io/badge/matplotlib-3.6%2B-orange.svg)](requirements.txt)

Matplotlib views of fitted classifiers on the Iris data: two 2D comparisons, two 3D views of a binary
decision surface, and an extension that replays the training run as an animation.

Figures are regenerated from source; nothing in `outputs/` is hand-edited.

Repository: <https://github.com/Anemoi-c/project2-visualization>

| Task | Lecture pages | Function(s) | Output |
| --- | --- | --- | --- |
| #1 · Compare classifiers | 43–49 | `plot_regions`, `plot_probabilities` | `logistic_regions.png`, `logistic_probabilities.png`, `forest_regions.png`, `forest_probabilities.png` |
| #2 · 3D boundary | 50–52 | `plot_boundary_3d` | `boundary_3d.png` |
| #3 · 3D probabilities | 53 | `plot_probability_3d` | `probability_3d.png` |
| #4 · Extension | 54–57 | `draw_frame` + `extension.py` | `learning_replay.gif`, `learning_summary.png` |

## Reproduce

```bash
python -m pip install -r requirements.txt
python main.py --completed      # six core figures -> outputs/
python extension.py             # Task 4: gif + summary -> outputs/
```

`--completed` exits non-zero if any required plotting call still raises `NotImplementedError`, so a successful run
is also a check that all four functions are implemented. A full run takes a few seconds; the animation takes about
40 s because 101 frames are rendered.

Deterministic: the split uses `random_state=42` and the forest uses `random_state=42`, so the accuracy printed by
`main.py` is reproducible:

```
logistic validation accuracy 0.9111111111111111
forest validation accuracy 0.9555555555555556
```

Optional flags: `python extension.py --stride 5 --fps 12` changes the replay density and playback speed.

## Files

```
main.py            supplied pipeline: loads Iris, splits, scales, fits, calls the plotting functions
tasks.py           the five functions written for this submission (four required + one extension hook)
extension.py       Task 4 driver: reads the saved states, renders the gif and the summary figure
data/              learning_states.npz (301 x (W, b)), learning_history.csv (301 epochs)
report/report.tex  the report (XeLaTeX, compile on Overleaf)
report/figs/       figures used by the report (copied from outputs/, plus pipeline.png)
report/make_pipeline.py  regenerates figs/pipeline.png (the overview illustration)
task-sources/      lecture PDFs for Tasks 1-4
outputs/           generated figures (created on first run)
```

## Design notes

* **Fitting and plotting are separate.** No function in `tasks.py` fits a model; each one receives arrays that
  `main.py` already computed. The same `plot_regions` therefore draws the logistic panel, the forest panel and every
  animation frame.
* **Class colours are shared.** `SPECIES_COLORS` in `tasks.py` is the single source of blue/orange/green, so a species
  keeps one colour across all eight figures.
* **The 2D comparison is a held-out comparison.** Both classifiers are fitted on 105 rows and scored on the same 45;
  the probe grid and the scaler are shared, so the difference between the two region maps is the classifiers' own.
* **The 3D views are in raw centimetres.** The binary model is fitted on all 100 non-setosa flowers in raw units, so
  the axes can be read directly and the coefficients are centimetres. These 3D numbers are in-sample and are not
  comparable with the 45-flower 2D accuracies.
* **Probability colours are fixed to 0–1** everywhere (`vmin=0, vmax=1`, 21 shared levels) so a shade means the same
  probability in every panel and every figure.

## The extension (Task 4)

Question it answers: *how does the classifier arrive at the regions drawn in Task 1?*

`data/learning_states.npz` stores the weights and biases of a softmax classifier after each of its 301
gradient-descent epochs; `data/learning_history.csv` stores the matching train/validation accuracy. `extension.py`
rebuilds the same split and scaler as `main.py`, then for each saved epoch index calls
`tasks.draw_frame(ax, state, grid, shape, X, y)`.

The forward pass in `draw_frame` is `softmax(((x - mean) / scale) @ W + b)` — the same arithmetic that produced the
logged accuracy. Nothing is re-fitted, so the sequence is a genuine replay: every frame is a state the optimiser
actually visited.

What it makes visible:

* `learning_replay.gif` — 101 frames (every 3rd epoch, 10 fps). The decision borders rotate into place; early frames
  cut the cloud along a diagonal that mixes versicolor and virginica.
* `learning_summary.png` — epochs 0, 10, 40 and 300 next to the accuracy curves. Validation accuracy starts at
  26.7 % (one class out of three), first reaches 90 % at epoch 81, and finishes at 91.1 %, with a best value of
  95.6 % at epoch 125.

## Report

`report/report.tex` uses the SZU template. Upload `report/` to Overleaf and compile with **XeLaTeX** (the template
loads `fontspec`/`xeCJK`). Regenerate the illustrations with `python main.py --completed && python extension.py`
followed by `cp outputs/*.png report/figs/` and `python report/make_pipeline.py`.
