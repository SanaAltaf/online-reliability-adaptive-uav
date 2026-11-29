"""
run_phase4.py - does choosing where to look (next-best-view) map more per joule, and does it
still work when sensors degrade?

Run from the repo root:
    python -m experiments.run_phase4

What it does
------------
Every flight is CLOSED-LOOP: the planner picks each move from the drone's own map
(experiments/mission.py, run_closed_loop) and the flight ends when a 20 kJ battery
budget is used up (about 2.5 minutes of flying a 1.5 kg quadrotor; planner/energy.py).

1. TUNING (on 4 tuning start positions, never the test ones)
   * The NBV energy weight lambda is chosen from 0, 0.0005, 0.001 and 0.002 per joule
     on clean flights. Rule, fixed in advance: highest mean IoU (at 10 kJ and at 20 kJ);
     if several are within 0.01 of the best, take the largest lambda (most energy-conscious).
   * Calibration of "normal" residual features for adaptive trust (models/calibration.py)
     uses clean flights of the random, frontier and NBV planners from the tuning starts.
     (Phase 3 calibrated on random walks; NBV flights look different, e.g. they often stare
     into unexplored space, so a calibration from other flights caused false alarms.)
2. TESTING on 5 different start positions, clean and with each of the 6 degradations
   switched on at step 20, for 6 systems (planner + fusion method):
     Orbit + adaptive trust              pre-planned path; it is the same path from every start,
                                         and it is checked against the TRUE scene (privileged)
     Random (map-safe) + adaptive trust  random safe moves
     Frontier + adaptive trust           go to the nearest edge of the explored space
     NBV geometry + equal weight         no reliability adaptation at all
     NBV geometry + adaptive trust       adaptive fusion only
     NBV trust-aware + adaptive trust    adaptive fusion, and the planner uses trust too
   That is 6 x 7 x 5 = 210 runs, spread over all CPU cores (about 15 minutes on 8 cores).
3. Reports map quality at half and full budget, energy needed to reach 60% coverage,
   phantom voxels, the closest TRUE distance to any object, collisions, and planning time.

Saves to experiments/outputs/:
  fig11_planner_paths.png             where each planner flew from one test start (clean)
  fig12_map_quality_vs_energy.png     IoU and coverage against energy used (clean)
  fig13_degraded_systems.png          final IoU and closest approach for every system and condition
"""

import os
from concurrent.futures import ProcessPoolExecutor

import matplotlib.pyplot as plt
import numpy as np

from experiments.mission import run_closed_loop
from experiments.run_phase1 import INK, INK_2, NOMINAL_COLOR, OUT_DIR, SERIES, draw_footprints
from models.calibration import Calibration
from models.fusion import AdaptiveTrust
from planner.baselines import SAFETY_MARGIN, FollowPath, RandomSafeMoves, fixed_orbit
from planner.frontier import FrontierPlanner
from planner.nbv import NextBestView
from simulator.degradations import DegradationConfig
from simulator.scene import Scene
from simulator.sensors import Pose

BUDGET = 20_000.0   # joules per flight
HALF = BUDGET / 2
SWITCH_ON, WARMUP = 20, 16
COVERAGE_TARGET = 0.60
TUNING_STARTS = [(2, 10, 4), (17, 3, 3), (10, 18, 5), (3, 4, 6)]
TEST_STARTS = [(17, 17, 4), (3, 17, 5), (10, 2, 4), (6, 9, 7), (14, 14, 7)]
LAMBDAS = (0.0, 0.0005, 0.001, 0.002)

CONDITIONS = {
    "Clean":           DegradationConfig(),
    "Blur":            DegradationConfig(blur_sigma=2.0, start_step=SWITCH_ON),
    "Range bias":      DegradationConfig(range_bias=0.75, start_step=SWITCH_ON),
    "Sparse returns":  DegradationConfig(sparse_fraction=0.5, start_step=SWITCH_ON),
    "Dropped frames":  DegradationConfig(drop_prob=0.4, start_step=SWITCH_ON),
    "Pose drift":      DegradationConfig(pose_drift_std=0.08, start_step=SWITCH_ON),
    "Time offset":     DegradationConfig(time_offset_steps=3, start_step=SWITCH_ON),
}
SYSTEMS = ["Orbit + adaptive", "Random + adaptive", "Frontier + adaptive",
           "NBV geometry + equal", "NBV geometry + adaptive", "NBV trust-aware + adaptive"]
SYSTEM_COLORS = dict(zip(SYSTEMS, [SERIES[3], SERIES[4], SERIES[5], NOMINAL_COLOR, SERIES[1], SERIES[0]]))
PLANNER_OF = {"Orbit + adaptive": "Orbit", "Random + adaptive": "Random (map-safe)",
              "Frontier + adaptive": "Frontier", "NBV geometry + equal": "NBV",
              "NBV geometry + adaptive": "NBV", "NBV trust-aware + adaptive": "NBV trust-aware"}


def make_planner(name, start, lam, seed):
    """Returns (planner, true take-off pose)."""
    scene = Scene()
    if name == "Orbit":
        poses = fixed_orbit(scene, n_steps=48, laps=1)
        return FollowPath("Orbit", poses), poses[0]
    pose = Pose(*start, yaw=0.0)
    if name == "Random (map-safe)":
        return RandomSafeMoves(scene.size, pose.position, seed=seed), pose
    if name == "Frontier":
        return FrontierPlanner(scene.size, pose.position), pose
    return NextBestView(scene.size, pose.position, trust_aware=(name == "NBV trust-aware"),
                        energy_per_joule=lam), pose


def at_energy(run_energy, values, joules):
    """Value of a per-step series at the last step whose cumulative energy is <= joules."""
    i = np.searchsorted(run_energy, joules, side="right") - 1
    return values[min(max(i, 0), len(values) - 1)]


def run_one(job):
    """One closed-loop flight (runs in a worker process). Returns small, picklable summaries."""
    planner_name, start_index, starts, condition, fusion, lam, calibration, predict = job
    planner, pose = make_planner(planner_name, starts[start_index], lam, seed=start_index)
    policy = AdaptiveTrust(calibration) if fusion == "adaptive" else None
    r = run_closed_loop(Scene(), planner, pose, BUDGET, CONDITIONS[condition], seed=start_index,
                        policy=policy, predict=predict)
    energy = np.array(r.energy)
    iou = np.array([m["occupied_iou"] for m in r.metrics])
    coverage = np.array([m["coverage"] for m in r.metrics])
    reached = np.flatnonzero(coverage >= COVERAGE_TARGET)
    return {
        "planner": planner_name, "start": start_index, "condition": condition, "fusion": fusion, "lam": lam,
        "energy": energy, "iou": iou, "coverage": coverage,
        "iou_half": at_energy(energy, iou, HALF), "iou_final": iou[-1],
        "coverage_half": at_energy(energy, coverage, HALF), "coverage_final": coverage[-1],
        "energy_to_target": energy[reached[0]] if reached.size else np.nan,
        "phantom": r.metrics[-1]["false_occupied"], "min_clearance": min(r.clearance),
        "collided": r.collided, "end_reason": r.end_reason, "steps": len(r.metrics),
        "plan_time": np.array(r.plan_time), "path": np.array(r.true_path),
        "trust_range": [w["trust_range"] for w in r.weights],
        "features": r.features,
    }


def run_parallel(jobs):
    with ProcessPoolExecutor(max_workers=os.cpu_count()) as pool:
        return list(pool.map(run_one, jobs))


def system_job(system, start_index, condition, lam, calibration):
    fusion = "equal" if system.endswith("equal") else "adaptive"
    return (PLANNER_OF[system], start_index, TEST_STARTS, condition, fusion, lam, calibration, False)


# ---- figures -------------------------------------------------------------------------------
def figure_paths(scene, runs):
    """Top-down view of where each planner flew from the first test start (clean)."""
    shown = ["Orbit + adaptive", "Random + adaptive", "Frontier + adaptive", "NBV geometry + adaptive"]
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.6), layout="constrained")
    for ax, system in zip(axes, shown):
        run = next(r for r in runs if r["system"] == system and r["condition"] == "Clean" and r["start"] == 0)
        path = run["path"]
        draw_footprints(ax, scene)
        ax.plot(path[:, 0], path[:, 1], color=SYSTEM_COLORS[system], lw=1.2)
        ax.plot(path[0, 0], path[0, 1], "o", color=INK, ms=6)
        ax.set_xlim(0, scene.size[0]), ax.set_ylim(0, scene.size[1]), ax.set_aspect("equal")
        ax.set_xticks([]), ax.set_yticks([]), ax.grid(False)
        ax.set_title(f"{PLANNER_OF[system]}\nIoU {run['iou_final']:.2f}, coverage {run['coverage_final']:.2f}, "
                     f"{run['steps']} views", loc="left", fontsize=10)
    fig.suptitle("Where each planner flew on the same 20 kJ budget (top view; dot = take-off; boxes = objects)",
                 fontsize=12)
    fig.savefig(OUT_DIR / "fig11_planner_paths.png", dpi=150)
    plt.close(fig)


def figure_quality_vs_energy(runs):
    shown = ["Orbit + adaptive", "Random + adaptive", "Frontier + adaptive", "NBV geometry + adaptive"]
    grid_kj = np.linspace(0, BUDGET, 81)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), layout="constrained")
    for ax, key, title in [(axes[0], "iou", "Occupied IoU (higher is better)"),
                           (axes[1], "coverage", "Coverage: share of voxels observed")]:
        for system in shown:
            mine = [r for r in runs if r["system"] == system and r["condition"] == "Clean"]
            curves = np.array([[at_energy(r["energy"], r[key], e) for e in grid_kj] for r in mine])
            ax.plot(grid_kj / 1000, curves.mean(axis=0), color=SYSTEM_COLORS[system], label=PLANNER_OF[system])
            ax.fill_between(grid_kj / 1000, curves.min(axis=0), curves.max(axis=0),
                            color=SYSTEM_COLORS[system], alpha=0.12, lw=0)
        ax.set_xlabel("energy used (kJ)")
        ax.set_title(title, loc="left")
        ax.set_xlim(0, BUDGET / 1000)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=4)
    fig.suptitle("Map quality against battery energy, clean sensors (line = mean of 5 test starts, band = min to max)",
                 fontsize=12)
    fig.savefig(OUT_DIR / "fig12_map_quality_vs_energy.png", dpi=150)
    plt.close(fig)


def figure_degraded(runs):
    conditions = list(CONDITIONS)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.6), layout="constrained", sharey=True)
    for ax, key, title in [(axes[0], "iou_final", "Final occupied IoU (higher is better)"),
                           (axes[1], "min_clearance", "Closest TRUE distance to any object, m (higher is safer)")]:
        for s, system in enumerate(SYSTEMS):
            offset = (s - 2.5) * 0.13
            for c, condition in enumerate(conditions):
                values = [r[key] for r in runs if r["system"] == system and r["condition"] == condition]
                y = c + offset
                ax.plot([np.min(values), np.max(values)], [y, y], color=SYSTEM_COLORS[system], lw=1.2, alpha=0.6)
                ax.plot(np.mean(values), y, "o", ms=6.5, color=SYSTEM_COLORS[system],
                        mec="white", mew=1.1, label=system if c == 0 else None)
        ax.set_title(title, loc="left")
        ax.grid(axis="y", visible=False)
    axes[1].axvline(SAFETY_MARGIN, color=INK_2, lw=1, ls="--")
    axes[1].annotate("required margin", (SAFETY_MARGIN, len(CONDITIONS) - 0.45), color=INK_2, fontsize=9,
                     ha="left", xytext=(4, 0), textcoords="offset points")
    axes[0].set_yticks(range(len(conditions)), conditions)
    axes[0].invert_yaxis()
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=3)
    fig.suptitle(f"Systems under degradation switched on at step {SWITCH_ON} (dot = mean of 5 test starts, "
                 "line = min to max)", fontsize=12)
    fig.savefig(OUT_DIR / "fig13_degraded_systems.png", dpi=150)
    plt.close(fig)


# ---- main -----------------------------------------------------------------------------------
def mean_of(runs, key, **match):
    values = [r[key] for r in runs if all(r[k] == v for k, v in match.items())]
    return float(np.nanmean(values)) if values else np.nan


def main():
    OUT_DIR.mkdir(exist_ok=True)
    scene = Scene()
    n_starts = len(TUNING_STARTS)

    print(f"Tuning lambda on {n_starts} tuning starts (clean, equal weight)...")
    tune = run_parallel([("NBV", s, TUNING_STARTS, "Clean", "equal", lam, None, True)
                         for lam in LAMBDAS for s in range(n_starts)]
                        + [(p, s, TUNING_STARTS, "Clean", "equal", 0.0, None, True)
                           for p in ("Random (map-safe)", "Frontier") for s in range(n_starts)])
    score = {}
    for lam in LAMBDAS:
        mine = [r for r in tune if r["planner"] == "NBV" and r["lam"] == lam]
        score[lam] = np.mean([(r["iou_half"] + r["iou_final"]) / 2 for r in mine])
        print(f"  lambda {lam:<7} mean IoU at 10 kJ {np.mean([r['iou_half'] for r in mine]):.3f}, "
              f"at 20 kJ {np.mean([r['iou_final'] for r in mine]):.3f}")
    best = max(score.values())
    lam = max(l for l in LAMBDAS if score[l] >= best - 0.01)
    print(f"  -> chosen lambda = {lam} per joule")

    print("Calibrating adaptive trust on the clean tuning flights (random, frontier, NBV)...")
    clean_features = [f for r in tune if r["planner"] != "NBV" or r["lam"] == lam for f in r["features"][WARMUP:]]
    calibration = Calibration.fit(clean_features)
    print(f"  {len(clean_features)} clean frames")

    jobs = [system_job(sys, s, c, lam, calibration)
            for sys in SYSTEMS for c in CONDITIONS for s in range(len(TEST_STARTS))]
    print(f"Testing: {len(jobs)} closed-loop flights from {len(TEST_STARTS)} new start positions "
          f"using {os.cpu_count()} processes...")
    runs = run_parallel(jobs)
    for job, r in zip(jobs, runs):
        r["system"] = next(sys for sys in SYSTEMS if PLANNER_OF[sys] == job[0]
                           and sys.endswith("equal") == (job[4] == "equal"))

    print("\nClean sensors, mean of 5 test starts:")
    print(f"{'system':<28}{'IoU 10 kJ':>10}{'IoU 20 kJ':>10}{'cov 10 kJ':>10}{'cov 20 kJ':>10}"
          f"{'kJ to 60% cov':>15}{'closest m':>11}{'plan s':>8}")
    for system in SYSTEMS:
        mine = [r for r in runs if r["system"] == system and r["condition"] == "Clean"]
        to_target = [r["energy_to_target"] for r in mine]
        reached = sum(np.isfinite(to_target))
        target_text = f"{np.nanmean(to_target) / 1000:.1f} ({reached}/5)" if reached else "never"
        print(f"{system:<28}{mean_of(mine, 'iou_half'):>10.3f}{mean_of(mine, 'iou_final'):>10.3f}"
              f"{mean_of(mine, 'coverage_half'):>10.3f}{mean_of(mine, 'coverage_final'):>10.3f}"
              f"{target_text:>15}{min(r['min_clearance'] for r in mine):>11.2f}"
              f"{np.mean(np.concatenate([r['plan_time'] for r in mine])):>8.2f}")

    print("\nFinal occupied IoU under degradation, mean of 5 test starts (higher is better):")
    print(f"{'condition':<16}" + "".join(f"{s:>28}" for s in SYSTEMS))
    for condition in CONDITIONS:
        print(f"{condition:<16}" + "".join(f"{mean_of(runs, 'iou_final', system=s, condition=condition):>28.3f}"
                                           for s in SYSTEMS))
    print("\nPhantom voxels at the end, mean of 5 test starts (lower is better):")
    print(f"{'condition':<16}" + "".join(f"{s:>28}" for s in SYSTEMS))
    for condition in CONDITIONS:
        print(f"{condition:<16}" + "".join(f"{mean_of(runs, 'phantom', system=s, condition=condition):>28.0f}"
                                           for s in SYSTEMS))
    print("\nClosest TRUE distance to any object (m), worst of 5 test starts; collisions in brackets:")
    print(f"{'condition':<16}" + "".join(f"{s:>28}" for s in SYSTEMS))
    for condition in CONDITIONS:
        cells = []
        for s in SYSTEMS:
            mine = [r for r in runs if r["system"] == s and r["condition"] == condition]
            hits = sum(r["collided"] for r in mine)
            cells.append(f"{min(r['min_clearance'] for r in mine):.2f}" + (f" [{hits} hit]" if hits else ""))
        print(f"{condition:<16}" + "".join(f"{c:>28}" for c in cells))

    times = np.concatenate([r["plan_time"] for r in runs if r["planner"].startswith("NBV")])
    print(f"\nNBV planning time per step: median {np.median(times):.2f} s, 95th percentile "
          f"{np.percentile(times, 95):.2f} s, max {times.max():.2f} s (this PC, one core)")
    reasons = {}
    for r in runs:
        reasons[r["end_reason"]] = reasons.get(r["end_reason"], 0) + 1
    print("Why flights ended: " + ", ".join(f"{k}: {v}" for k, v in reasons.items()))

    figure_paths(scene, runs)
    figure_quality_vs_energy(runs)
    figure_degraded(runs)
    for name in ("fig11_planner_paths", "fig12_map_quality_vs_energy", "fig13_degraded_systems"):
        print(f"  saved experiments/outputs/{name}.png")


if __name__ == "__main__":
    main()
