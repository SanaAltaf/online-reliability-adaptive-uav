"""
run_phase2.py - predict what the sensors should see, and measure how much each frame disagrees.

Run from the repo root:
    python -m experiments.run_phase2                          # example images use range bias
    python -m experiments.run_phase2 --degradation pose_drift

The drone flies two laps of the fixed orbit (96 steps). The first lap is
clean, so the map can build up. In each degraded run, one degradation switches
on at step 48. Every step, BEFORE the frame updates the map, we predict the
range and RGB images from the map and compute the residual features from
models/residuals.py.

Prints a separability table and saves to experiments/outputs/:
  fig6_prediction_example.png   measured vs. predicted vs. residual images for one frame
  fig7_residual_features.png    every feature over time, clean vs. each degradation
  fig8_separability.png         how well each feature tells clean frames from degraded ones

Separability uses AUROC (Area Under the Receiver Operating Characteristic curve)
from scikit-learn, comparing steps 49-96 of the clean run with the same steps of
a degraded run (same viewpoints). AUROC = 0.5 means the feature can't tell them
apart at all; 1.0 means a single threshold would separate them perfectly. We show
max(AUROC, 1 - AUROC), so a feature that goes DOWN under degradation also counts.
"""

import argparse

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from sklearn.metrics import roc_auc_score

from experiments.mission import run_mission
from experiments.run_phase1 import (INK, INK_2, NOMINAL_COLOR, OUT_DIR, RANGE_CMAP, SERIES,
                                    SURFACE)
from models.residuals import FEATURE_NAMES
from planner.baselines import fixed_orbit
from simulator.degradations import DegradationConfig
from simulator.scene import Scene

N_STEPS, SWITCH_ON = 96, 48
EXAMPLE_STEP = 72  # a frame well after the degradation switched on

DEGRADATIONS = {
    "blur":        ("Blur (sigma 2 px)",          DegradationConfig(blur_sigma=2.0)),
    "range_bias":  ("Range bias +0.75 m",       DegradationConfig(range_bias=0.75)),
    "sparse":      ("Sparse returns (50%)",     DegradationConfig(sparse_fraction=0.5)),
    "dropped":     ("Dropped frames (40%)",     DegradationConfig(drop_prob=0.4)),
    "pose_drift":  ("Pose drift (0.08 m/step)", DegradationConfig(pose_drift_std=0.08)),
    "time_offset": ("Time offset (3 steps)",    DegradationConfig(time_offset_steps=3)),
}

FEATURE_LABELS = {
    "comparable_fraction": "Comparable pixels (share)",
    "median_abs_residual": "Median |range residual| (m)",
    "mean_signed_residual": "Mean signed range residual (m)",
    "large_residual_fraction": "Large residuals > 1 m (share)",
    "missing_fraction": "Missing range pixels (share)",
    "color_residual": "Colour residual (0..1)",
    "sharpness": "RGB sharpness",
    "frame_missing": "Frame missing (1 = yes)",
}

# measured - predicted: blue = shorter than expected, red = longer than expected, gray = agrees
RESIDUAL_CMAP = LinearSegmentedColormap.from_list("residual", ["#1c5cab", "#f0efec", "#e34948"])
SEPARABILITY_CMAP = LinearSegmentedColormap.from_list("separability", ["#f0efec", "#86b6ef", "#184f95"])
NO_VALUE = "#d6d5d0"


def run_all(scene, poses):
    results = {"Clean sensors": run_mission(scene, poses, predict=True, example_steps=(EXAMPLE_STEP,))}
    for key, (label, config) in DEGRADATIONS.items():
        switched = DegradationConfig(**{**config.__dict__, "start_step": SWITCH_ON})
        results[label] = run_mission(scene, poses, switched, predict=True, example_steps=(EXAMPLE_STEP,))
    return results


def feature_series(result, name):
    return np.array([f[name] for f in result.features], dtype=float)


def separability(clean, degraded, name):
    """max(AUROC, 1 - AUROC) for one feature, steps after the switch-on; NaN if it can't be computed."""
    a = feature_series(clean, name)[SWITCH_ON:]
    b = feature_series(degraded, name)[SWITCH_ON:]
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    if len(a) == 0 or len(b) == 0:
        return np.nan
    labels = np.r_[np.zeros(len(a)), np.ones(len(b))]
    auc = roc_auc_score(labels, np.r_[a, b])
    return max(auc, 1 - auc)


# ---- Figure 6 -----------------------------------------------------------------------------
def figure_prediction_example(results, degraded_label):
    rows = [("Clean sensors", results["Clean sensors"]), (degraded_label, results[degraded_label])]
    fig, axes = plt.subplots(2, 6, figsize=(17, 5.6), layout="constrained")
    range_cmap, res_cmap = RANGE_CMAP.copy(), RESIDUAL_CMAP.copy()
    range_cmap.set_bad(NO_VALUE), res_cmap.set_bad(NO_VALUE)
    for row, (name, result) in enumerate(rows):
        ex = result.examples.get(EXAMPLE_STEP)
        if ex is None:  # this frame happened to be dropped
            for ax in axes[row]:
                ax.text(0.5, 0.5, "frame dropped", ha="center", va="center", transform=ax.transAxes)
            continue
        finite = lambda a: np.where(np.isfinite(a), a, np.nan)
        residual = finite(ex["measured"]) - finite(ex["predicted"])
        im_r = axes[row, 0].imshow(finite(ex["measured"]), cmap=range_cmap, vmin=0, vmax=15)
        axes[row, 1].imshow(finite(ex["predicted"]), cmap=range_cmap, vmin=0, vmax=15)
        im_d = axes[row, 2].imshow(residual, cmap=res_cmap, vmin=-2, vmax=2)
        axes[row, 3].imshow(np.clip(ex["measured_rgb"], 0, 1))
        predicted_rgb = np.where(np.isfinite(ex["predicted_rgb"]), ex["predicted_rgb"], np.nan)
        shown = np.where(np.isnan(predicted_rgb), np.array([0.84, 0.835, 0.815]), predicted_rgb)
        axes[row, 4].imshow(np.clip(shown, 0, 1))
        color_diff = np.abs(ex["measured_rgb"] - ex["predicted_rgb"]).mean(axis=2)
        cmap_c = SEPARABILITY_CMAP.copy()
        cmap_c.set_bad(NO_VALUE)
        im_c = axes[row, 5].imshow(color_diff, cmap=cmap_c, vmin=0, vmax=0.3)
        axes[row, 0].set_ylabel(name, fontsize=11, color=INK)
    titles = ["Measured range", "Predicted range (from map)", "Range residual (meas. − pred.)",
              "Measured RGB (3×3 averaged)", "Predicted RGB (from colour map)", "|Colour residual|"]
    for ax, title in zip(axes[0], titles):
        ax.set_title(title, fontsize=10)
    for ax in axes.flat:
        ax.set_xticks([]), ax.set_yticks([]), ax.grid(False)
    fig.colorbar(im_r, ax=axes[:, 0:2], shrink=0.7, location="bottom", label="distance (m)")
    fig.colorbar(im_d, ax=axes[:, 2], shrink=0.9, location="bottom",
                 label="m: blue = shorter, red = longer than expected")
    fig.colorbar(im_c, ax=axes[:, 5], shrink=0.9, location="bottom", label="colour difference")
    fig.suptitle(f"Step {EXAMPLE_STEP}: what the map predicts vs. what the sensors report\n"
                 f"(gray = no value: no return, unknown, or missing)", fontsize=12)
    fig.savefig(OUT_DIR / "fig6_prediction_example.png", dpi=150)
    plt.close(fig)


# ---- Figure 7 -----------------------------------------------------------------------------
def figure_residual_features(results):
    fig, axes = plt.subplots(2, 4, figsize=(17, 7.5), layout="constrained", sharex=True)
    steps = np.arange(1, N_STEPS + 1)
    for ax, name in zip(axes.flat, FEATURE_NAMES):
        for i, (label, result) in enumerate(results.items()):
            values = feature_series(result, name)
            if name == "frame_missing":
                values = np.cumsum(np.nan_to_num(values))  # running count is easier to read than 0/1 blips
            ax.plot(steps, values, color=NOMINAL_COLOR if i == 0 else SERIES[i - 1],
                    lw=2.4 if i == 0 else 1.6, zorder=3 if i == 0 else 2, label=label)
        ax.axvline(SWITCH_ON, color=INK_2, lw=1, ls="--")
        title = "Frames missing (running count)" if name == "frame_missing" else FEATURE_LABELS[name]
        ax.set_title(title, loc="left", fontsize=10)
    for ax in axes[1]:
        ax.set_xlabel("time step")
    axes[0, 0].annotate("degradation\nswitches on", (SWITCH_ON, 0.22), xycoords=("data", "axes fraction"),
                        xytext=(4, 0), textcoords="offset points", va="top", fontsize=8, color=INK_2)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=7, fontsize=9)
    fig.suptitle("Residual features every step: clean first lap, then one degradation from step 48",
                 fontsize=12)
    fig.savefig(OUT_DIR / "fig7_residual_features.png", dpi=150)
    plt.close(fig)


# ---- Figure 8 -----------------------------------------------------------------------------
def figure_separability(table):
    fig, ax = plt.subplots(figsize=(13, 4.6), layout="constrained")
    cmap = SEPARABILITY_CMAP.copy()
    cmap.set_bad(NO_VALUE)
    im = ax.imshow(table, cmap=cmap, vmin=0.5, vmax=1.0, aspect="auto")
    for (r, c), v in np.ndenumerate(table):
        text = "–" if np.isnan(v) else f"{v:.2f}"
        ax.text(c, r, text, ha="center", va="center", fontsize=9,
                color=SURFACE if np.isfinite(v) and v > 0.85 else INK)
    ax.set_xticks(range(len(FEATURE_NAMES)), [FEATURE_LABELS[n] for n in FEATURE_NAMES],
                  rotation=25, ha="right", fontsize=9)
    ax.set_yticks(range(len(DEGRADATIONS)), [label for label, _ in DEGRADATIONS.values()])
    ax.grid(False)
    fig.colorbar(im, ax=ax, label="max(AUROC, 1 − AUROC)\n0.5 = chance, 1 = perfect")
    ax.set_title("How well each feature separates clean from degraded frames (steps 49–96)", loc="left")
    fig.savefig(OUT_DIR / "fig8_separability.png", dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--degradation", choices=DEGRADATIONS, default="range_bias",
                        help="which degradation to show in the example images (Figure 6)")
    args = parser.parse_args()
    OUT_DIR.mkdir(exist_ok=True)

    scene = Scene()
    poses = fixed_orbit(scene, n_steps=N_STEPS, laps=2)
    print(f"Running {1 + len(DEGRADATIONS)} two-lap flights with predictions (about 30 s)...")
    results = run_all(scene, poses)

    clean = results["Clean sensors"]
    table = np.array([[separability(clean, results[label], name) for name in FEATURE_NAMES]
                      for label, _ in DEGRADATIONS.values()])
    short = ["comp", "med|r|", "mean r", "large", "missing", "colour", "sharp", "f.miss"]
    print("\nSeparability, max(AUROC, 1-AUROC), steps 49-96 (0.5 = chance, 1.0 = perfect):")
    print(f"{'':<26}" + "".join(f"{s:>8}" for s in short))
    for (label, _), row in zip(DEGRADATIONS.values(), table):
        print(f"{label:<26}" + "".join("       -" if np.isnan(v) else f"{v:8.2f}" for v in row))

    print("\nDrawing figures...")
    figure_prediction_example(results, DEGRADATIONS[args.degradation][0])
    figure_residual_features(results)
    figure_separability(table)
    for name in ("fig6_prediction_example.png", "fig7_residual_features.png", "fig8_separability.png"):
        print(f"  saved experiments/outputs/{name}")


if __name__ == "__main__":
    main()
