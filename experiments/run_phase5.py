"""
run_phase5.py - how robust is the system across degradation types and severities, which parts
of it matter (ablations), and are the differences statistically reliable?

Run from the repo root:
    python -m experiments.run_phase5                 # both parts, about 2 hours on 8 cores
    python -m experiments.run_phase5 --part sweep    # only part A (about 65 minutes)
    python -m experiments.run_phase5 --part closed   # only part B (about 60 minutes)
    python -m experiments.run_phase5 --from-cache    # re-print tables and figures from saved results

What it does
------------
PART A: severity sweep on pre-planned flights (the Phase 3 set-up, extended)
  * 8 degradations, each at 3 severities (mild, moderate, severe). "Moderate" is the
    Phase 3/4 setting. New in Phase 5: low light and overexposure (RGB camera).
  * 6 fusion methods: equal weight, threshold rejection, static weight, adaptive trust,
    adaptive trust WITHOUT temporal smoothing (ablation), oracle.
  * 20 held-out test flights (the two-lap orbit and random walks with seeds 101-119).
    20 are needed so that paired tests can survive the Holm correction over 100 tests:
    the smallest possible Wilcoxon p-value is 2 / 2^n (0.0625 for 5 flights, 0.002 for
    10, which Holm x 100 turns into 0.2; 0.000002 for 20).
  * Training exactly as in Phase 3 (clean random walks, seeds 1-4; static weight tuned
    on seeds 1-2 at the moderate severities).
  * Reports map IoU, precision, recall, phantom voxels and COLOUR-map error (the only
    map metric that RGB problems can change), detection precision/recall/F1/AUROC
    and response delay, and paired comparisons with Holm-corrected Wilcoxon tests.
  25 conditions x 20 flights x 6 methods = 3,000 runs.

PART B: closed-loop ablation and smoothness (the Phase 4 set-up, extended)
  * Next-best-view planner, energy weight lambda = 0.001 per joule (chosen in Phase 4).
  * Smoothness weight mu (per radian of turning, planner/nbv.py) chosen on the 4 Phase 4
    TUNING starts, clean: the smallest mu that at least halves the mean heading change per
    step compared with mu = 0. (A first run used lambda's rule, "best clean IoU", which
    can only ever pick mu = 0: smoothness never helps a clean map. The question here is
    what a smoother flight costs or buys under degradation.)
  * 4 systems: NBV + equal weight, NBV + adaptive, NBV + adaptive without temporal
    smoothing, smooth NBV + adaptive. Clean and the 5 degradations that affect the range
    camera or the pose, at moderate severity from step 20. (RGB-only problems change
    neither the occupancy map nor the planner's choices, so their flights are exact
    copies of the clean ones; Part A covers them.) 16 test starts: the 5 Phase 4 test
    starts and 11 new ones, so that paired tests can reach significance.
  4 systems x 6 conditions x 16 starts = 384 flights.

Saves to experiments/outputs/:
  fig14_severity_sweep.png         primary map metric against severity, per degradation and method
  fig15_detection.png              detection F1 and AUROC against severity
  fig16_smoothing_ablation.png     trust over time with and without temporal smoothing
  fig17_closed_loop_ablation.png   closed-loop IoU, closest approach and turning per system
  phase5_sweep.pkl, phase5_closed.pkl   raw summaries (for --from-cache; not tracked by git)
"""

import argparse
import os
import pickle
from concurrent.futures import ProcessPoolExecutor

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_auc_score

from experiments.mission import run_closed_loop, run_mission
from experiments.run_phase1 import INK_2, NOMINAL_COLOR, OUT_DIR, SERIES
from experiments.run_phase4 import TEST_STARTS as PHASE4_TEST_STARTS
from experiments.run_phase4 import TUNING_STARTS, at_energy
from experiments.stats import holm, paired_difference, wilcoxon_p
from models.calibration import Calibration, clean_training_features
from models.fusion import (AFFECTS, AdaptiveTrust, EqualWeight, HybridGate, Oracle, StaticWeight, ThresholdRejection,
                           score_thresholds)
from models.metrics import color_view_error
from models.trust import W_MIN
from planner.baselines import SAFETY_MARGIN, RandomSafeMoves, fixed_orbit, random_trajectory
from planner.frontier import FrontierPlanner
from planner.nbv import NextBestView
from simulator.degradations import DegradationConfig
from simulator.scene import Scene
from simulator.sensors import Pose

# ---- shared settings ---------------------------------------------------------------------------
LEVELS = ("mild", "moderate", "severe")
SEVERITIES = {  # degradation -> settings at each level (moderate = the Phase 3/4 value)
    "Blur":           [{"blur_sigma": v} for v in (1.0, 2.0, 3.5)],
    "Low light":      [{"exposure_gain": g, "pixel_noise_std": n} for g, n in ((0.5, 0.01), (0.3, 0.02), (0.15, 0.04))],
    "Overexposure":   [{"exposure_gain": v} for v in (1.5, 2.5, 4.0)],
    "Range bias":     [{"range_bias": v} for v in (0.25, 0.75, 1.5)],
    "Sparse returns": [{"sparse_fraction": v} for v in (0.25, 0.5, 0.8)],
    "Dropped frames": [{"drop_prob": v} for v in (0.2, 0.4, 0.7)],
    "Pose drift":     [{"pose_drift_std": v} for v in (0.03, 0.08, 0.15)],
    "Time offset":    [{"time_offset_steps": v} for v in (1, 3, 6)],
}
DEGRADATIONS = list(SEVERITIES)
RGB_ONLY = ("Blur", "Low light", "Overexposure")  # these cannot change the occupancy map


def condition_config(degradation, level, start_step):
    if degradation == "Clean":
        return DegradationConfig()
    return DegradationConfig(**SEVERITIES[degradation][LEVELS.index(level)], start_step=start_step)


def affected_sensors(degradation):
    fields = SEVERITIES[degradation][0]
    return tuple(sorted({s for f in fields for s in AFFECTS[f]}))


def primary_metric(degradation):
    """The map metric each degradation can actually change: colour error for RGB-only problems, else IoU."""
    return ("color_err", "colour-map error (lower is better)") if degradation in RGB_ONLY \
        else ("iou", "occupied IoU (higher is better)")


def check_poses():
    """Fixed viewpoints for the colour-map error: two rings that no test flight uses."""
    scene = Scene()
    return (fixed_orbit(scene, n_steps=12, radius=8.5, altitude=3.0)
            + fixed_orbit(scene, n_steps=12, radius=8.5, altitude=6.5))


def run_parallel(fn, jobs):
    with ProcessPoolExecutor(max_workers=os.cpu_count()) as pool:
        return list(pool.map(fn, jobs, chunksize=1))


def stars(p):
    return "**" if p < 0.01 else "*" if p < 0.05 else ""


# =================================================================================================
# PART A: severity sweep on pre-planned flights
# =================================================================================================
N_STEPS, SWITCH_ON, WARMUP = 96, 48, 16
TRAIN_SEEDS, STATIC_TUNE_SEEDS = (1, 2, 3, 4), (1, 2)
TEST_FLIGHTS = ["orbit"] + [f"walk_{s}" for s in range(101, 120)]
STATIC_CHOICES = (0.25, 0.5, 0.75, 1.0)
# Minimum-evidence cut-off (log-odds a voxel needs to count as occupied; one full-weight hit = 0.85) and
# fusion-weight floor, chosen together for adaptive trust on the training flights (see sweep_train). The
# first pair is the original setting (p > 0.5, floor 0.1) and wins ties.
EVIDENCE_CHOICES = (0.0, 0.1, 0.2, 0.425)
FLOOR_CHOICES = (W_MIN, 0.0)
METHODS = ["Equal weight", "Threshold rejection", "Static weight", "Adaptive trust",
           "Adaptive, no smoothing", "Oracle"]
METHOD_COLORS = dict(zip(METHODS, [NOMINAL_COLOR, SERIES[1], SERIES[3], SERIES[0], SERIES[4], SERIES[2]]))
SWEEP_CONDITIONS = [("Clean", "-")] + [(d, lv) for d in DEGRADATIONS for lv in LEVELS]


def trajectory(name):
    scene = Scene()
    if name == "orbit":
        return fixed_orbit(scene, n_steps=N_STEPS, laps=2)
    return random_trajectory(scene, n_steps=N_STEPS, seed=int(name.split("_")[1]))


def make_policy(method, config, setup):
    if method == "Equal weight":
        return EqualWeight()
    if method == "Threshold rejection":
        return ThresholdRejection(setup["calibration"], setup["thresholds"])
    if method == "Static weight":
        return StaticWeight(setup["static_weight"], setup["static_weight"])
    if method == "Adaptive trust":
        return AdaptiveTrust(setup["calibration"], w_min=setup.get("w_min", W_MIN))
    if method == "Hybrid gate":  # v2 method (experiments/run_hybrid_v2.py); existing names unchanged
        return HybridGate(setup["calibration"], w_min=setup.get("w_min", W_MIN), gate=setup["gate"])
    if method == "Adaptive, no smoothing":
        return AdaptiveTrust(setup["calibration"], w_min=setup.get("w_min", W_MIN), memory=False)
    return Oracle(config, w_min=setup.get("w_min", W_MIN))


def sweep_one(job):
    """One pre-planned flight (worker process). Returns small, picklable summaries."""
    flight, degradation, level, method, setup = job
    config = condition_config(degradation, level, SWITCH_ON)
    scene = Scene()
    r = run_mission(scene, trajectory(flight), config, seed=0, policy=make_policy(method, config, setup),
                    occupied_threshold=setup.get("tau", 0.0))
    final = r.metrics[-1]
    return {
        "flight": flight, "degradation": degradation, "level": level, "method": method,
        "iou": final["occupied_iou"], "phantom": final["false_occupied"],
        "precision": final["precision"], "recall": final["recall"],
        "color_err": color_view_error(r.grid, r.colors, scene, check_poses()),
        **{f"{k}_{s}": np.array([w[f"{k}_{s}"] for w in r.weights]) for k in ("trust", "w") for s in ("range", "rgb")},
    }


def flagged(run, sensor):
    """Per-step True where the method treats the sensor as degraded."""
    if run["method"].startswith("Adaptive"):
        return run[f"trust_{sensor}"] < 0.5
    return run[f"w_{sensor}"] == 0.0  # threshold rejection


def suspicion(run):
    """Per-step score, higher = more suspicious of some sensor (for AUROC)."""
    if run["method"].startswith("Adaptive"):
        return 1.0 - np.minimum(run["trust_range"], run["trust_rgb"])
    return 1.0 - np.minimum(run["w_range"], run["w_rgb"])


def detection_rows(runs, method):
    """Frame-level detection quality per (degradation, level) for one method.

    Positive frames: steps after the switch-on in degraded flights. Negative frames: every
    post-warm-up step of the clean flights, and the steps before the switch-on in degraded
    flights. "Alert" = any sensor flagged. "Right sensor" = among alerted positive frames,
    the share where a sensor that the degradation really affects is flagged.
    """
    mine = [r for r in runs if r["method"] == method]
    clean = [r for r in mine if r["degradation"] == "Clean"]
    clean_alert = np.concatenate([(flagged(r, "range") | flagged(r, "rgb"))[WARMUP:] for r in clean])
    clean_score = np.concatenate([suspicion(r)[WARMUP:] for r in clean])
    rows = {"false_alarm": float(clean_alert.mean())}
    for degradation in DEGRADATIONS:
        sensors = affected_sensors(degradation)
        if not sensors:
            continue  # dropped frames: no data arrive to judge, so nothing to detect
        for level in LEVELS:
            group = [r for r in mine if r["degradation"] == degradation and r["level"] == level]
            alerts, scores, labels, right, delays = [clean_alert], [clean_score], [np.zeros(clean_alert.size)], [], []
            for r in group:
                alert = flagged(r, "range") | flagged(r, "rgb")
                right_sensor = np.any([flagged(r, s) for s in sensors], axis=0)
                alerts.append(alert[WARMUP:])
                scores.append(suspicion(r)[WARMUP:])
                labels.append(np.arange(WARMUP, len(alert)) >= SWITCH_ON)
                after = alert[SWITCH_ON:]
                right.append(right_sensor[SWITCH_ON:][after])
                delays.append(np.argmax(right_sensor[SWITCH_ON:]) if right_sensor[SWITCH_ON:].any() else np.nan)
            a, y, sc = np.concatenate(alerts), np.concatenate(labels).astype(bool), np.concatenate(scores)
            tp, fp, fn = np.sum(a & y), np.sum(a & ~y), np.sum(~a & y)
            precision = tp / (tp + fp) if tp + fp else np.nan
            recall = tp / (tp + fn) if tp + fn else np.nan
            right = np.concatenate(right)
            rows[(degradation, level)] = {
                "precision": precision, "recall": recall,
                "f1": 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else np.nan,
                "auroc": roc_auc_score(y, sc) if np.isfinite(sc).all() else np.nan,
                "right_sensor": float(right.mean()) if right.size else np.nan,
                "delay": float(np.nanmedian(delays)) if np.any(np.isfinite(delays)) else np.nan,
            }
    return rows


def values(runs, key, **match):
    """Values of `key` for runs matching `match`, ordered by test flight (so methods pair up)."""
    mine = sorted((r for r in runs if all(r[k] == v for k, v in match.items())), key=lambda r: r["flight"])
    return np.array([r[key] for r in mine], dtype=float)


def sweep_train():
    scene = Scene()
    print("Part A training: calibrating on clean random walks (seeds 1-4)...")
    conditions = [("Clean", "-")] + [(d, "moderate") for d in DEGRADATIONS]
    calibrated = {}
    for tau in EVIDENCE_CHOICES:  # the map's evidence cut-off changes the predictions, so calibrate per value
        feats = clean_training_features(scene, [trajectory(f"walk_{s}") for s in TRAIN_SEEDS],
                                        warmup_steps=WARMUP, occupied_threshold=tau)
        cal = Calibration.fit(feats)
        calibrated[tau] = (cal, score_thresholds(cal, feats, percentile=99))
    # Evidence cut-off and weight floor: best mean IoU of adaptive trust on seeds 1-2, clean + moderate.
    settings = [(t, fl) for t in EVIDENCE_CHOICES for fl in FLOOR_CHOICES]
    jobs = [(f"walk_{s}", d, lv, "Adaptive trust", {"calibration": calibrated[t][0], "thresholds": calibrated[t][1],
                                                    "static_weight": 1.0, "tau": t, "w_min": fl})
            for t, fl in settings for s in STATIC_TUNE_SEEDS for d, lv in conditions]
    tune = run_parallel(sweep_one, jobs)
    by_setting = {(t, fl): np.mean([r["iou"] for r, j in zip(tune, jobs) if (j[4]["tau"], j[4]["w_min"]) == (t, fl)])
                  for t, fl in settings}
    best = settings[0]
    for s in settings[1:]:
        if by_setting[s] > by_setting[best] + 1e-9:
            best = s
    tau, w_min = best
    print("  adaptive-trust IoU by (evidence cut-off, weight floor): "
          + ", ".join(f"({t}, {fl}): {v:.3f}" for (t, fl), v in by_setting.items()) + f"  -> chosen {best}")
    calibration, thresholds = calibrated[tau]
    print(f"  rejection thresholds: range {thresholds['range']:.2f}, rgb {thresholds['rgb']:.2f}")
    setup = {"calibration": calibration, "thresholds": thresholds, "static_weight": 1.0, "tau": tau,
             "w_min": w_min, "evidence_tuning": {f"{t}/{fl}": v for (t, fl), v in by_setting.items()}}
    jobs = [(f"walk_{s}", d, lv, "Static weight", {**setup, "static_weight": w})
            for w in STATIC_CHOICES for s in STATIC_TUNE_SEEDS for d, lv in conditions]
    tune = run_parallel(sweep_one, jobs)
    mean_iou = {w: np.mean([r["iou"] for r, j in zip(tune, jobs) if j[4]["static_weight"] == w])
                for w in STATIC_CHOICES}
    setup["static_weight"] = max(mean_iou, key=mean_iou.get)
    print("  mean IoU by static weight: " + ", ".join(f"{w}: {v:.3f}" for w, v in mean_iou.items())
          + f"  -> chosen {setup['static_weight']}")
    return setup


def sweep_run():
    setup = sweep_train()
    jobs = [(f, d, lv, m, setup) for f in TEST_FLIGHTS for d, lv in SWEEP_CONDITIONS for m in METHODS]
    print(f"Part A testing: {len(jobs)} runs on {len(TEST_FLIGHTS)} held-out flights, {os.cpu_count()} processes...")
    runs = run_parallel(sweep_one, jobs)
    return {"setup": {k: v for k, v in setup.items() if k != "calibration"}, "runs": runs}


def sweep_report(data):
    runs = data["runs"]
    n = len(TEST_FLIGHTS)
    print(f"\n=== PART A: severity sweep (pre-planned flights, {n} test flights, switch-on at step {SWITCH_ON}) ===")
    print(f"Static weight chosen in training: {data['setup']['static_weight']}")
    st = data["setup"]
    print(f"Map evidence cut-off (log-odds) {st.get('tau', 0.0)} and adaptive weight floor {st.get('w_min', W_MIN)}, "
          "chosen in training (adaptive-trust IoU by cut-off/floor: "
          + ", ".join(f"{k}: {float(v):.3f}" for k, v in st.get("evidence_tuning", {}).items()) + ")")

    for key, label, fmt in [("iou", "Final occupied IoU, mean (std); higher is better", "{:.3f} ({:.3f})"),
                            ("precision", "Occupancy precision, mean; phantom obstacles lower it", "{:.3f}"),
                            ("recall", "Occupancy recall, mean; missed surfaces lower it", "{:.3f}"),
                            ("color_err", "Colour-map error, mean (std); lower is better", "{:.4f} ({:.4f})")]:
        print(f"\n{label}:")
        width = 17 if "std" in label else 11
        print(f"{'condition':<26}" + "".join(f"{m[:width - 1]:>{width}}" for m in METHODS))
        for d, lv in SWEEP_CONDITIONS:
            cells = []
            for m in METHODS:
                v = values(runs, key, degradation=d, level=lv, method=m)
                cells.append(fmt.format(np.nanmean(v), np.nanstd(v)) if "std" in label else fmt.format(np.nanmean(v)))
            print(f"{d + ' ' + ('' if lv == '-' else lv):<26}" + "".join(f"{c:>{width}}" for c in cells))

    # Paired comparisons: adaptive trust vs each alternative, on each condition's primary metric.
    others = ["Equal weight", "Threshold rejection", "Static weight", "Adaptive, no smoothing"]
    tests = []
    for d, lv in SWEEP_CONDITIONS:
        key = "iou" if d == "Clean" else primary_metric(d)[0]
        sign = -1.0 if key == "color_err" else 1.0  # report every difference as "positive = adaptive is better"
        a = values(runs, key, degradation=d, level=lv, method="Adaptive trust")
        for m in others:
            b = values(runs, key, degradation=d, level=lv, method=m)
            mean, low, high = paired_difference(sign * a, sign * b)
            tests.append(((d, lv, m), mean, low, high, wilcoxon_p(a, b)))
    adjusted = holm([t[-1] for t in tests])
    print("\nAdaptive trust minus each alternative, paired over the test flights "
          "(positive = adaptive better; IoU, or colour error with the sign flipped for RGB problems).")
    print(f"Mean [95% bootstrap interval]; * Holm-corrected Wilcoxon p < 0.05, ** p < 0.01 ({len(tests)} tests).")
    print(f"{'condition':<26}" + "".join(f"{'vs ' + m[:20]:>30}" for m in others))
    for d, lv in SWEEP_CONDITIONS:
        cells = []
        for (key, mean, low, high, _), p in zip(tests, adjusted):
            if key[:2] == (d, lv):
                scale = 1000 if d in RGB_ONLY else 1
                cells.append(f"{mean * scale:+.3f} [{low * scale:+.3f},{high * scale:+.3f}]{stars(p):<2}")
        print(f"{d + ' ' + ('' if lv == '-' else lv):<26}" + "".join(f"{c:>30}" for c in cells))
    print("(RGB-only rows are in thousandths of colour error.)")

    print("\nDetection, frame level. Alert = any sensor flagged (trust < 0.5, or frame rejected).")
    detection = {m: detection_rows(runs, m) for m in ("Threshold rejection", "Adaptive trust", "Adaptive, no smoothing")}
    for m, rows in detection.items():
        print(f"  {m}: false alarms on clean flights {rows['false_alarm']:.1%} of frames")
    print(f"{'condition':<26}" + "".join(f"{m[:22]:>34}" for m in detection))
    print(f"{'':<26}" + "".join(f"{'F1   AUROC  right  delay':>34}" for _ in detection))
    for d in DEGRADATIONS:
        if not affected_sensors(d):
            continue
        for lv in LEVELS:
            cells = []
            for rows in detection.values():
                r = rows[(d, lv)]
                delay = "never" if np.isnan(r["delay"]) else f"{r['delay']:.0f}"
                cells.append(f"{r['f1']:.2f}  {r['auroc']:.2f}  {r['right_sensor']:5.0%}  {delay:>5}")
            print(f"{d + ' ' + lv:<26}" + "".join(f"{c:>34}" for c in cells))
    print("  right = share of alerted degraded frames that flag a truly affected sensor; "
          "delay = median steps to flag one")
    return detection


def figure_severity(runs):
    fig, axes = plt.subplots(2, 4, figsize=(17, 8), layout="constrained")
    x = np.arange(len(LEVELS))
    for ax, d in zip(axes.flat, DEGRADATIONS):
        key, label = primary_metric(d)
        for k, m in enumerate(METHODS):
            means = [np.nanmean(values(runs, key, degradation=d, level=lv, method=m)) for lv in LEVELS]
            stds = [np.nanstd(values(runs, key, degradation=d, level=lv, method=m)) for lv in LEVELS]
            ax.errorbar(x + (k - 2.5) * 0.06, means, yerr=stds, color=METHOD_COLORS[m], marker="o", ms=5,
                        lw=1.6, capsize=2, label=m)
        clean = np.nanmean(values(runs, key, degradation="Clean", method="Equal weight"))
        ax.axhline(clean, color=INK_2, lw=1, ls=":")
        ax.set_xticks(x, LEVELS)
        ax.set_title(f"{d}\n{label}", loc="left", fontsize=10)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=6)
    fig.suptitle(f"Map quality against severity (dot = mean of {len(TEST_FLIGHTS)} test flights, bar = 1 std; "
                 "dotted = clean)", fontsize=12)
    fig.savefig(OUT_DIR / "fig14_severity_sweep.png", dpi=150)
    plt.close(fig)


def figure_detection(detection):
    shown = [d for d in DEGRADATIONS if affected_sensors(d)]
    colors = {"Threshold rejection": METHOD_COLORS["Threshold rejection"],
              "Adaptive trust": METHOD_COLORS["Adaptive trust"],
              "Adaptive, no smoothing": METHOD_COLORS["Adaptive, no smoothing"]}
    fig, axes = plt.subplots(2, len(shown), figsize=(18, 6.5), layout="constrained", sharey="row")
    x = np.arange(len(LEVELS))
    for c, d in enumerate(shown):
        for row, (key, label) in enumerate([("f1", "F1"), ("auroc", "AUROC")]):
            ax = axes[row, c]
            for m, rows in detection.items():
                ax.plot(x, [rows[(d, lv)][key] for lv in LEVELS], color=colors[m], marker="o", ms=5, label=m)
            ax.set_xticks(x, LEVELS, fontsize=8)
            ax.set_ylim(0, 1.03)
            if row == 0:
                ax.set_title(d, loc="left", fontsize=10)
            if c == 0:
                ax.set_ylabel(label)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=3)
    fig.suptitle("Frame-level detection of each degradation against severity (higher is better)", fontsize=12)
    fig.savefig(OUT_DIR / "fig15_detection.png", dpi=150)
    plt.close(fig)


def figure_smoothing(runs):
    shown = [("Range bias", "moderate", "range"), ("Pose drift", "moderate", "range"),
             ("Low light", "mild", "rgb"), ("Clean", "-", "range")]
    fig, axes = plt.subplots(1, 4, figsize=(17, 3.8), layout="constrained", sharey=True)
    steps = np.arange(1, N_STEPS + 1)
    for ax, (d, lv, sensor) in zip(axes, shown):
        for m in ("Adaptive trust", "Adaptive, no smoothing"):
            run = next(r for r in runs if r["method"] == m and r["degradation"] == d and r["level"] == lv
                       and r["flight"] == "orbit")
            ax.plot(steps, run[f"trust_{sensor}"], color=METHOD_COLORS[m], lw=1.4, label=m)
        if d != "Clean":
            ax.axvline(SWITCH_ON, color=INK_2, lw=1, ls="--")
        ax.axhline(0.5, color=INK_2, lw=0.8, ls=":")
        ax.set_title(f"{d} {'' if lv == '-' else lv}: {sensor} trust", loc="left", fontsize=10)
        ax.set_xlabel("time step")
        ax.set_ylim(-0.03, 1.03)
    axes[0].set_ylabel("trust (P healthy)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=2)
    fig.suptitle("Ablation: trust with and without temporal smoothing (orbit flight; dashed = switch-on, "
                 "dotted = alert level)", fontsize=12)
    fig.savefig(OUT_DIR / "fig16_smoothing_ablation.png", dpi=150)
    plt.close(fig)


# =================================================================================================
# PART B: closed-loop ablation and smoothness
# =================================================================================================
BUDGET, HALF = 20_000.0, 10_000.0
CL_SWITCH_ON, CL_WARMUP = 20, 16
LAMBDA = 0.001  # chosen in Phase 4
MUS = (0.0, 0.25, 0.5, 1.0)
CL_TEST_STARTS = list(PHASE4_TEST_STARTS) + [(4, 12, 3), (12, 17, 6), (17, 10, 5), (2, 8, 7), (2, 12, 7),
                                              (6, 2, 7), (6, 8, 3), (6, 14, 5), (6, 18, 7), (8, 6, 5), (12, 2, 7)]
SYSTEMS = ["NBV + equal", "NBV + adaptive", "NBV + adaptive, no smoothing", "Smooth NBV + adaptive"]
SYSTEM_COLORS = dict(zip(SYSTEMS, [NOMINAL_COLOR, SERIES[0], SERIES[4], SERIES[2]]))
CL_CONDITIONS = [("Clean", "-")] + [(d, "moderate") for d in DEGRADATIONS if d not in RGB_ONLY]


def closed_one(job):
    """One closed-loop flight (worker process)."""
    planner_name, starts, start_index, degradation, level, fusion, mu, calibration, predict, opts = job
    scene = Scene()
    pose = Pose(*starts[start_index], yaw=0.0)
    if planner_name == "Random":
        planner = RandomSafeMoves(scene.size, pose.position, seed=start_index)
    elif planner_name == "Frontier":
        planner = FrontierPlanner(scene.size, pose.position)
    else:
        planner = NextBestView(scene.size, pose.position, energy_per_joule=LAMBDA, turn_per_rad=mu)
    if fusion == "rejection":    # v2 baseline (experiments/run_closed_baselines_v2.py); old names unchanged
        policy = ThresholdRejection(calibration, opts["thresholds"])
    elif fusion == "hybrid":     # v2 method
        policy = HybridGate(calibration, w_min=opts["w_min"], gate=opts["gate"])
    elif fusion == "static":     # v2 baseline
        policy = StaticWeight(opts["static_weight"], opts["static_weight"])
    else:
        policy = None if fusion == "equal" else AdaptiveTrust(calibration, w_min=opts["w_min"],
                                                              memory=(fusion == "adaptive"))
    r = run_closed_loop(scene, planner, pose, BUDGET, condition_config(degradation, level, CL_SWITCH_ON),
                        seed=start_index, policy=policy, predict=predict, occupied_threshold=opts["tau"])
    energy = np.array(r.energy)
    iou = np.array([m["occupied_iou"] for m in r.metrics])
    path = np.array(r.true_path)
    moves = np.diff(path[:, :2], axis=0)
    moving = np.linalg.norm(moves, axis=1) > 0.5
    heading = np.arctan2(moves[moving, 1], moves[moving, 0])
    bends = np.abs(np.angle(np.exp(1j * np.diff(heading)))) if heading.size > 1 else np.array([0.0])
    final = r.metrics[-1]
    return {
        "planner": planner_name, "start": start_index, "degradation": degradation, "level": level,
        "fusion": fusion, "mu": mu,
        "iou_half": at_energy(energy, iou, HALF), "iou": iou[-1],
        "precision": final["precision"], "recall": final["recall"], "phantom": final["false_occupied"],
        "min_clearance": min(r.clearance), "collided": r.collided, "steps": len(r.metrics),
        "path_length": float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum()),
        "bend_deg": float(np.degrees(bends.mean())),
        "yaw_turn_deg": float(np.degrees(np.mean(np.abs(np.angle(np.exp(1j * np.diff(r.yaws)))))))
        if len(r.yaws) > 1 else 0.0,
        "plan_time": float(np.median(r.plan_time)), "features": r.features if predict else None,
    }


def system_job(system, start_index, degradation, level, mu, calibration, opts):
    fusion = {"NBV + equal": "equal", "NBV + adaptive, no smoothing": "adaptive_nomem"}.get(system, "adaptive")
    return ("NBV", CL_TEST_STARTS, start_index, degradation, level, fusion,
            mu if system.startswith("Smooth") else 0.0, calibration, False, opts)


def closed_run(opts):
    """opts: {"tau"} chosen in Part A (the closed loop uses the same map rule). The weight floor is chosen here,
    on the closed-loop tuning starts: in closed loop a zero weight on a distrusted sensor also starves the
    planner of new information, which open-loop replay cannot show."""
    print(f"\nPart B uses Part A's evidence cut-off {opts['tau']}")
    n_tune = len(TUNING_STARTS)
    print(f"\nPart B tuning: smoothness weight mu on {n_tune} tuning starts (clean, equal weight)...")
    jobs = ([("NBV", TUNING_STARTS, s, "Clean", "-", "equal", mu, None, True, opts)
             for mu in MUS for s in range(n_tune)]
            + [(p, TUNING_STARTS, s, "Clean", "-", "equal", 0.0, None, True, opts)
               for p in ("Random", "Frontier") for s in range(n_tune)])
    tune = run_parallel(closed_one, jobs)
    turning = {}
    for mu in MUS:
        mine = [r for r in tune if r["planner"] == "NBV" and r["mu"] == mu]
        turning[mu] = np.mean([r["yaw_turn_deg"] for r in mine])
        print(f"  mu {mu:<5} IoU 10 kJ {np.mean([r['iou_half'] for r in mine]):.3f}, "
              f"20 kJ {np.mean([r['iou'] for r in mine]):.3f}, "
              f"bend {np.mean([r['bend_deg'] for r in mine]):5.1f} deg/move, "
              f"heading change {np.mean([r['yaw_turn_deg'] for r in mine]):5.1f} deg/step")
    mu = min((m for m in MUS if turning[m] <= turning[0.0] / 2), default=max(MUS))
    print(f"  -> chosen mu = {mu} per radian (smallest that halves the heading change)")

    clean_features = [f for r in tune if r["planner"] != "NBV" or r["mu"] in (0.0, mu)
                      for f in r["features"][CL_WARMUP:]]
    calibration = Calibration.fit(clean_features)
    print(f"  calibration from {len(clean_features)} clean tuning frames (random, frontier, NBV)")

    # Weight floor for adaptive trust: best mean final IoU of NBV + adaptive on the tuning starts,
    # clean + moderate faults (ties keep the original floor, listed first).
    print(f"Part B tuning: adaptive weight floor on {n_tune} tuning starts (clean + moderate faults)...")
    floor_jobs = [("NBV", TUNING_STARTS, s, d, lv, "adaptive", 0.0, calibration, False, {**opts, "w_min": fl})
                  for fl in FLOOR_CHOICES for d, lv in CL_CONDITIONS for s in range(n_tune)]
    floor_runs = run_parallel(closed_one, floor_jobs)
    by_floor = {fl: float(np.mean([r["iou"] for r, j in zip(floor_runs, floor_jobs) if j[9]["w_min"] == fl]))
                for fl in FLOOR_CHOICES}
    by_floor_path = {fl: float(np.mean([r["path_length"] for r, j in zip(floor_runs, floor_jobs)
                                        if j[9]["w_min"] == fl])) for fl in FLOOR_CHOICES}
    w_min = FLOOR_CHOICES[0]
    for fl in FLOOR_CHOICES[1:]:
        if by_floor[fl] > by_floor[w_min] + 1e-9:
            w_min = fl
    print("  NBV + adaptive by weight floor: "
          + ", ".join(f"{fl}: IoU {by_floor[fl]:.3f}, path {by_floor_path[fl]:.0f} m" for fl in FLOOR_CHOICES)
          + f"  -> chosen {w_min}")
    opts = {**opts, "w_min": w_min, "floor_tuning": by_floor}

    labels = [(sys, s, d, lv) for sys in SYSTEMS for d, lv in CL_CONDITIONS for s in range(len(CL_TEST_STARTS))]
    jobs = [system_job(sys, s, d, lv, mu, calibration, opts) for sys, s, d, lv in labels]
    print(f"Part B testing: {len(jobs)} closed-loop flights from {len(CL_TEST_STARTS)} test starts...")
    runs = run_parallel(closed_one, jobs)
    for (system, *_), r in zip(labels, runs):
        r["system"] = system
    tune_summary = [{k: v for k, v in r.items() if k != "features"} for r in tune]
    return {"mu": mu, "tune": tune_summary, "runs": runs, "opts": opts}


def closed_values(runs, key, **match):
    mine = sorted((r for r in runs if all(r[k] == v for k, v in match.items())), key=lambda r: r["start"])
    return np.array([r[key] for r in mine], dtype=float)


def closed_report(data):
    runs, n = data["runs"], len(CL_TEST_STARTS)
    print(f"\n=== PART B: closed-loop ablation ({n} test starts, 20 kJ, moderate severity from step "
          f"{CL_SWITCH_ON}; smooth NBV mu = {data['mu']}) ===")
    opts = data.get("opts") or {}
    if "w_min" in opts:
        print(f"Evidence cut-off {opts['tau']} (from Part A); adaptive weight floor {opts['w_min']} chosen on the "
              "tuning starts (mean IoU: " + ", ".join(f"{k}: {v:.3f}" for k, v in opts.get("floor_tuning", {}).items())
              + ")")
    for key, label, fmt in [("iou", "Final occupied IoU, mean (std)", "{:.3f} ({:.3f})"),
                            ("phantom", "Phantom voxels, mean", "{:.0f}"),
                            ("bend_deg", "Bend in direction of travel, degrees per move, mean", "{:.1f}"),
                            ("yaw_turn_deg", "Heading change, degrees per step, mean", "{:.1f}"),
                            ("path_length", "Path length, m, mean", "{:.0f}")]:
        print(f"\n{label}:")
        print(f"{'condition':<18}" + "".join(f"{s[:27]:>30}" for s in SYSTEMS))
        for d, lv in CL_CONDITIONS:
            cells = []
            for s in SYSTEMS:
                v = closed_values(runs, key, system=s, degradation=d)
                cells.append(fmt.format(np.nanmean(v), np.nanstd(v)) if "std" in label else fmt.format(np.nanmean(v)))
            print(f"{d:<18}" + "".join(f"{c:>30}" for c in cells))
    print("\nClosest TRUE distance to any object (m), worst start; collisions in brackets:")
    print(f"{'condition':<18}" + "".join(f"{s[:27]:>30}" for s in SYSTEMS))
    for d, lv in CL_CONDITIONS:
        cells = []
        for s in SYSTEMS:
            mine = [r for r in runs if r["system"] == s and r["degradation"] == d]
            hits = sum(r["collided"] for r in mine)
            cells.append(f"{min(r['min_clearance'] for r in mine):.2f}" + (f" [{hits} hit]" if hits else ""))
        print(f"{d:<18}" + "".join(f"{c:>30}" for c in cells))

    pairs = [("NBV + adaptive", "NBV + equal", "iou"),
             ("NBV + adaptive", "NBV + adaptive, no smoothing", "iou"),
             ("Smooth NBV + adaptive", "NBV + adaptive", "iou"),
             ("Smooth NBV + adaptive", "NBV + adaptive", "min_clearance")]
    tests = []
    for d, lv in CL_CONDITIONS:
        for a, b, key in pairs:
            va, vb = closed_values(runs, key, system=a, degradation=d), closed_values(runs, key, system=b, degradation=d)
            tests.append(((d, a, b, key),) + paired_difference(va, vb) + (wilcoxon_p(va, vb),))
    adjusted = holm([t[-1] for t in tests])
    print(f"\nPaired differences over the {n} starts, mean [95% bootstrap interval]; "
          f"* Holm-corrected Wilcoxon p < 0.05 ({len(tests)} tests):")
    header = ["adaptive - equal (IoU)", "adaptive - no smoothing (IoU)", "smooth - plain (IoU)",
              "smooth - plain (clearance m)"]
    print(f"{'condition':<18}" + "".join(f"{h:>32}" for h in header))
    for d, lv in CL_CONDITIONS:
        cells = [f"{m:+.3f} [{lo:+.3f},{hi:+.3f}]{stars(p):<2}"
                 for (key, m, lo, hi, _), p in zip(tests, adjusted) if key[0] == d]
        print(f"{d:<18}" + "".join(f"{c:>32}" for c in cells))
    times = [r["plan_time"] for r in runs]
    print(f"\nMedian planning time per step: {np.median(times):.2f} s (this PC, one core per flight)")


def figure_closed(runs):
    conditions = [d for d, _ in CL_CONDITIONS]
    fig, axes = plt.subplots(1, 3, figsize=(17, 6), layout="constrained", sharey=True)
    for ax, key, title in [(axes[0], "iou", "Final occupied IoU (higher is better)"),
                           (axes[1], "min_clearance", "Closest TRUE distance to an object, m"),
                           (axes[2], "yaw_turn_deg", "Heading change per step, degrees")]:
        for k, s in enumerate(SYSTEMS):
            for c, d in enumerate(conditions):
                v = closed_values(runs, key, system=s, degradation=d)
                y = c + (k - 1.5) * 0.17
                ax.plot([v.min(), v.max()], [y, y], color=SYSTEM_COLORS[s], lw=1.2, alpha=0.6)
                ax.plot(v.mean(), y, "o", ms=6.5, color=SYSTEM_COLORS[s], mec="white", mew=1.1,
                        label=s if c == 0 else None)
        ax.set_title(title, loc="left")
        ax.grid(axis="y", visible=False)
    axes[1].axvline(SAFETY_MARGIN, color=INK_2, lw=1, ls="--")
    axes[0].set_yticks(range(len(conditions)), conditions)
    axes[0].invert_yaxis()
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=4)
    fig.suptitle(f"Closed-loop ablation, moderate severity from step {CL_SWITCH_ON} "
                 f"(dot = mean of {len(CL_TEST_STARTS)} test starts, line = min to max; dashed = required margin)",
                 fontsize=12)
    fig.savefig(OUT_DIR / "fig17_closed_loop_ablation.png", dpi=150)
    fig.savefig(OUT_DIR / "fig17_closed_loop_ablation.pdf")  # vector copy for the paper
    plt.close(fig)


# =================================================================================================
def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("--part", choices=("sweep", "closed", "all"), default="all")
    parser.add_argument("--from-cache", action="store_true", help="re-report saved results without re-running")
    args = parser.parse_args()
    OUT_DIR.mkdir(exist_ok=True)

    if args.part in ("sweep", "all"):
        cache = OUT_DIR / "phase5_sweep.pkl"
        if args.from_cache:
            data = pickle.loads(cache.read_bytes())
        else:
            data = sweep_run()
            cache.write_bytes(pickle.dumps(data))
        detection = sweep_report(data)
        figure_severity(data["runs"])
        figure_detection(detection)
        figure_smoothing(data["runs"])
        for name in ("fig14_severity_sweep", "fig15_detection", "fig16_smoothing_ablation"):
            print(f"  saved experiments/outputs/{name}.png")

    if args.part in ("closed", "all"):
        cache = OUT_DIR / "phase5_closed.pkl"
        if args.from_cache:
            data = pickle.loads(cache.read_bytes())
        else:
            sweep_setup = pickle.loads((OUT_DIR / "phase5_sweep.pkl").read_bytes())["setup"]
            data = closed_run({"tau": sweep_setup.get("tau", 0.0)})
            cache.write_bytes(pickle.dumps(data))
        closed_report(data)
        figure_closed(data["runs"])
        print("  saved experiments/outputs/fig17_closed_loop_ablation.png")


if __name__ == "__main__":
    main()
