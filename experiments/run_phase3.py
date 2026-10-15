"""
run_phase3.py - does weighting each sensor by its trust protect the map?

Run from the repo root:
    python -m experiments.run_phase3

What it does
------------
1. TRAINING (only clean flights or training seeds; never the test flights)
   * Calibration: 4 clean random-walk flights (seeds 1-4) teach what normal
     residual features look like (models/calibration.py).
   * Threshold for "Threshold rejection": the 99th percentile of the clean
     anomaly scores, i.e. about 1 in 100 clean frames would be rejected.
   * Weight for "Static weight": the single fixed weight (0.25, 0.5, 0.75 or 1)
     that gives the best average map on training flights (seeds 1-2) across all
     conditions.
2. TESTING on 5 held-out flights: the two-lap orbit and random walks with seeds
   101-104 (96 steps each). Every flight is run clean and with each of the 6
   degradations switched on at step 48, for each of the 5 fusion methods
   (models/fusion.py). That's 175 runs, spread over all CPU cores.
3. Reports map quality (final occupied IoU, phantom voxels) and, for the methods
   that flag sensors (threshold, adaptive), detection quality: false alarms on
   clean flights, detection rate after the switch-on, and response delay.

Saves to experiments/outputs/:
  fig9_map_quality_by_method.png   final IoU and phantom voxels per method and condition
  fig10_trust_over_time.png        adaptive trust of each sensor during the orbit flight
"""

import os
from concurrent.futures import ProcessPoolExecutor

import matplotlib.pyplot as plt
import numpy as np

from experiments.mission import run_mission
from experiments.run_phase1 import INK, INK_2, NOMINAL_COLOR, OUT_DIR, SERIES
from models.calibration import Calibration, clean_training_features
from models.fusion import (AdaptiveTrust, EqualWeight, Oracle, StaticWeight, ThresholdRejection,
                           score_thresholds)
from planner.baselines import fixed_orbit, random_trajectory
from simulator.degradations import DegradationConfig
from simulator.scene import Scene

N_STEPS, SWITCH_ON, WARMUP = 96, 48, 16
TRAIN_SEEDS, STATIC_TUNE_SEEDS, TEST_SEEDS = (1, 2, 3, 4), (1, 2), (101, 102, 103, 104)
STATIC_CHOICES = (0.25, 0.5, 0.75, 1.0)

CONDITIONS = {
    "Clean":           DegradationConfig(),
    "Blur":            DegradationConfig(blur_sigma=2.0, start_step=SWITCH_ON),
    "Range bias":      DegradationConfig(range_bias=0.75, start_step=SWITCH_ON),
    "Sparse returns":  DegradationConfig(sparse_fraction=0.5, start_step=SWITCH_ON),
    "Dropped frames":  DegradationConfig(drop_prob=0.4, start_step=SWITCH_ON),
    "Pose drift":      DegradationConfig(pose_drift_std=0.08, start_step=SWITCH_ON),
    "Time offset":     DegradationConfig(time_offset_steps=3, start_step=SWITCH_ON),
}
METHODS = ["Equal weight", "Threshold rejection", "Static weight", "Adaptive trust", "Oracle"]
METHOD_COLORS = dict(zip(METHODS, [NOMINAL_COLOR, SERIES[1], SERIES[3], SERIES[0], SERIES[2]]))


def trajectory(name):
    scene = Scene()
    if name == "orbit":
        return fixed_orbit(scene, n_steps=N_STEPS, laps=2)
    return random_trajectory(scene, n_steps=N_STEPS, seed=int(name.split("_")[1]))


def make_policy(method, condition, setup):
    if method == "Equal weight":
        return EqualWeight()
    if method == "Threshold rejection":
        return ThresholdRejection(setup["calibration"], setup["thresholds"])
    if method == "Static weight":
        return StaticWeight(setup["static_weight"], setup["static_weight"])
    if method == "Adaptive trust":
        return AdaptiveTrust(setup["calibration"])
    return Oracle(CONDITIONS[condition])


def run_one(job):
    """One flight (runs in a worker process). Returns only small, picklable summaries."""
    traj_name, condition, method, setup = job
    result = run_mission(Scene(), trajectory(traj_name), CONDITIONS[condition], seed=0,
                         policy=make_policy(method, condition, setup))
    final = result.metrics[-1]
    return {
        "trajectory": traj_name, "condition": condition, "method": method,
        "iou": final["occupied_iou"], "phantom": final["false_occupied"],
        "trust_range": [w["trust_range"] for w in result.weights],
        "trust_rgb": [w["trust_rgb"] for w in result.weights],
        "w_range": [w["w_range"] for w in result.weights],
        "w_rgb": [w["w_rgb"] for w in result.weights],
    }


def run_parallel(jobs):
    with ProcessPoolExecutor(max_workers=os.cpu_count()) as pool:
        return list(pool.map(run_one, jobs))


# ---- detection metrics -------------------------------------------------------------------
AFFECTED = {"Blur": ("rgb",), "Range bias": ("range",), "Sparse returns": ("range",),
            "Dropped frames": (), "Pose drift": ("range", "rgb"), "Time offset": ("range", "rgb")}


def flagged(run, sensor):
    """Per-step True where the method treats the sensor as degraded."""
    if run["method"] == "Adaptive trust":
        return np.array(run[f"trust_{sensor}"]) < 0.5
    return np.array(run[f"w_{sensor}"]) == 0.0  # threshold rejection


def detection_summary(runs, method):
    mine = [r for r in runs if r["method"] == method]
    false_alarm = np.mean([flagged(r, s)[WARMUP:].mean()
                           for r in mine if r["condition"] == "Clean" for s in ("range", "rgb")])
    rows = {}
    for condition, sensors in AFFECTED.items():
        if not sensors:
            continue
        rates, delays = [], []
        for r in (r for r in mine if r["condition"] == condition):
            hit = np.any([flagged(r, s)[SWITCH_ON:] for s in sensors], axis=0)
            rates.append(hit.mean())
            delays.append(np.argmax(hit) if hit.any() else np.nan)
        rows[condition] = (np.mean(rates), np.nanmedian(delays) if np.any(np.isfinite(delays)) else np.nan)
    return false_alarm, rows


# ---- figures -------------------------------------------------------------------------------
def figure_map_quality(runs):
    conditions = list(CONDITIONS)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2), layout="constrained", sharey=True)
    for ax, key, title in [(axes[0], "iou", "Final occupied IoU (higher is better)"),
                           (axes[1], "phantom", "Phantom voxels (lower is better)")]:
        for m, method in enumerate(METHODS):
            offset = (m - 2) * 0.14
            for c, condition in enumerate(conditions):
                values = [r[key] for r in runs if r["method"] == method and r["condition"] == condition]
                y = c + offset
                ax.plot([np.min(values), np.max(values)], [y, y], color=METHOD_COLORS[method], lw=1.2, alpha=0.6)
                ax.plot(np.mean(values), y, "o", ms=7, color=METHOD_COLORS[method],
                        mec="white", mew=1.2, label=method if c == 0 else None)
        ax.set_title(title, loc="left")
        ax.grid(axis="y", visible=False)
    axes[1].set_xscale("symlog", linthresh=10)
    axes[0].set_yticks(range(len(conditions)), conditions)
    axes[0].invert_yaxis()
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=5)
    fig.suptitle("Map quality by fusion method (dot = mean of 5 test flights, line = min to max)", fontsize=12)
    fig.savefig(OUT_DIR / "fig9_map_quality_by_method.png", dpi=150)
    plt.close(fig)


def figure_trust_over_time(runs):
    conditions = [c for c in CONDITIONS if c != "Clean"]
    fig, axes = plt.subplots(2, 3, figsize=(15, 6.5), layout="constrained", sharex=True, sharey=True)
    steps = np.arange(1, N_STEPS + 1)
    clean = next(r for r in runs if r["method"] == "Adaptive trust" and r["condition"] == "Clean"
                 and r["trajectory"] == "orbit")
    for ax, condition in zip(axes.flat, conditions):
        run = next(r for r in runs if r["method"] == "Adaptive trust" and r["condition"] == condition
                   and r["trajectory"] == "orbit")
        ax.plot(steps, clean["trust_range"], color=INK_2, lw=1, ls=":", label="range trust, clean run")
        ax.plot(steps, run["trust_range"], color=SERIES[0], label="range camera trust")
        ax.plot(steps, run["trust_rgb"], color=SERIES[1], label="RGB camera trust")
        ax.axvline(SWITCH_ON, color=INK_2, lw=1, ls="--")
        ax.set_title(f"{condition}  (affects: {', '.join(AFFECTED[condition]) or 'no data at all'})",
                     loc="left", fontsize=10)
        ax.set_ylim(-0.03, 1.03)
    for ax in axes[1]:
        ax.set_xlabel("time step")
    for ax in axes[:, 0]:
        ax.set_ylabel("trust (P healthy)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=3)
    fig.suptitle("Adaptive trust during the two-lap orbit; degradation switches on at step 48 (dashed)",
                 fontsize=12)
    fig.savefig(OUT_DIR / "fig10_trust_over_time.png", dpi=150)
    plt.close(fig)


def main():
    OUT_DIR.mkdir(exist_ok=True)
    scene = Scene()

    print("Training: calibrating on clean random walks (seeds 1-4)...")
    train_features = clean_training_features(scene, [trajectory(f"walk_{s}") for s in TRAIN_SEEDS],
                                             warmup_steps=WARMUP)
    calibration = Calibration.fit(train_features)
    thresholds = score_thresholds(calibration, train_features, percentile=99)
    print(f"  rejection thresholds (99th percentile of clean scores): "
          f"range {thresholds['range']:.2f}, rgb {thresholds['rgb']:.2f}")

    print("Training: choosing the static weight on training seeds 1-2...")
    setup = {"calibration": calibration, "thresholds": thresholds, "static_weight": 1.0}
    tune_jobs = [(f"walk_{s}", c, "Static weight", {**setup, "static_weight": w})
                 for w in STATIC_CHOICES for s in STATIC_TUNE_SEEDS for c in CONDITIONS]
    tune_runs = run_parallel(tune_jobs)
    mean_iou = {w: np.mean([r["iou"] for r, job in zip(tune_runs, tune_jobs) if job[3]["static_weight"] == w])
                for w in STATIC_CHOICES}
    setup["static_weight"] = max(mean_iou, key=mean_iou.get)
    print("  mean IoU by static weight: " + ", ".join(f"{w}: {v:.3f}" for w, v in mean_iou.items())
          + f"  -> chosen {setup['static_weight']}")

    test_trajectories = ["orbit"] + [f"walk_{s}" for s in TEST_SEEDS]
    jobs = [(t, c, m, setup) for t in test_trajectories for c in CONDITIONS for m in METHODS]
    print(f"Testing: {len(jobs)} runs on held-out flights using {os.cpu_count()} processes...")
    runs = run_parallel(jobs)

    print("\nFinal occupied IoU, mean over 5 test flights (higher is better):")
    print(f"{'condition':<16}" + "".join(f"{m:>21}" for m in METHODS))
    for condition in CONDITIONS:
        row = [np.mean([r["iou"] for r in runs if r["method"] == m and r["condition"] == condition]) for m in METHODS]
        print(f"{condition:<16}" + "".join(f"{v:>21.3f}" for v in row))
    print("\nPhantom voxels, mean over 5 test flights (lower is better):")
    print(f"{'condition':<16}" + "".join(f"{m:>21}" for m in METHODS))
    for condition in CONDITIONS:
        row = [np.mean([r["phantom"] for r in runs if r["method"] == m and r["condition"] == condition]) for m in METHODS]
        print(f"{condition:<16}" + "".join(f"{v:>21.0f}" for v in row))

    print("\nDetection (a frame counts as flagged if trust < 0.5, or if it was rejected):")
    for method in ("Threshold rejection", "Adaptive trust"):
        false_alarm, rows = detection_summary(runs, method)
        print(f"  {method}: false alarms on clean flights {false_alarm:.1%} of frames")
        for condition, (rate, delay) in rows.items():
            delay_text = "never" if np.isnan(delay) else f"{delay:.0f} steps"
            print(f"      {condition:<15} flagged {rate:6.1%} of frames after switch-on, median delay {delay_text}")

    figure_map_quality(runs)
    figure_trust_over_time(runs)
    print("\n  saved experiments/outputs/fig9_map_quality_by_method.png")
    print("  saved experiments/outputs/fig10_trust_over_time.png")


if __name__ == "__main__":
    main()
