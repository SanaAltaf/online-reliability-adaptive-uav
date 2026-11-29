"""
run_closed_baselines_v2.py - closed-loop fault experiment with stronger baselines (v2, Phase 1).

Adds "NBV + threshold rejection" and "NBV + static weight" to the closed-loop fault table (paper Table VIII),
next to NBV + equal and NBV + adaptive, under the SAME set-up as run_phase5 Part B: next-best-view planner
(lambda = 0.001, no smoothing), 20 kJ budget, 16 test starts, clean + the 5 range/pose degradations at
moderate severity from step 20, evidence cut-off 0 (Part A).

Run from the repo root:
    python -u -m experiments.run_closed_baselines_v2 --smoke          # 1 test start, every method (~5 min)
    python -u -m experiments.run_closed_baselines_v2 --workers 4      # full run (~1 h)
    python -u -m experiments.run_closed_baselines_v2 --report         # re-print the report from saved runs

Fair tuning (closed-loop TUNING starts only, never the test starts; same rule as the adaptive floor)
    * Calibration: as Part B, clean tuning flights (NBV mu 0 and 1, random, frontier).
    * Adaptive trust: weight floor chosen by Part B on the tuning starts (0.1); not re-tuned.
    * Threshold rejection: percentile of clean calibration anomaly scores in {99, 95, 99.5}.
    * Static weight: in {0.25, 0.5, 0.75, 1.0}.
    Each is the best mean final IoU of that NBV system on the 4 tuning starts x (clean + 5 moderate faults);
    ties keep the first-listed (default) value.

Saves every flight to its own file in results/closed_loop_baselines_v2/runs/ (a restart skips finished
flights), the chosen settings to results/closed_loop_baselines_v2/settings.yaml, and the report to
results/closed_loop_baselines_v2/report.txt. Older results in experiments/outputs/ are not touched.
"""

import argparse
import pickle
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import yaml

from experiments.run_phase4 import TUNING_STARTS
from experiments.run_phase5 import (CL_CONDITIONS, CL_TEST_STARTS, CL_WARMUP, MUS, STATIC_CHOICES, closed_one)
from experiments.stats import paired_difference, wilcoxon_p
from models.calibration import Calibration
from models.fusion import score_thresholds

OUT = Path(__file__).resolve().parents[1] / "results" / "closed_loop_baselines_v2"
RUNS = OUT / "runs"
TAU = 0.0          # Part A evidence cut-off (unchanged)
W_MIN = 0.1        # Part B adaptive weight floor, chosen on the tuning starts
MU = 1.0           # Part B smoothness weight (only used to rebuild the identical calibration)
PERCENTILES = (99.0, 95.0, 99.5)
SYSTEMS = {"NBV + equal": "equal", "NBV + adaptive": "adaptive",
           "NBV + threshold rejection": "rejection", "NBV + static weight": "static"}
WORKERS = 4


def key_name(key):
    return "__".join(str(k).replace(" ", "_").replace("+", "p").replace(",", "") for k in key) + ".pkl"


def run_cached(items):
    """items: list of (key, job). Runs closed_one on each missing job, one result file per flight."""
    RUNS.mkdir(parents=True, exist_ok=True)
    todo = [(k, j) for k, j in items if not (RUNS / key_name(k)).exists()]
    print(f"  {len(items) - len(todo)} flights already saved, {len(todo)} to run", flush=True)
    if todo:
        with ProcessPoolExecutor(max_workers=WORKERS) as pool:
            futures = {pool.submit(closed_one, j): k for k, j in todo}
            for n, fut in enumerate(as_completed(futures), 1):
                k = futures[fut]
                r = fut.result()
                r.pop("features", None) if k[0] != "calib" else None
                (RUNS / key_name(k)).write_bytes(pickle.dumps(r))
                if n % 10 == 0 or n == len(todo):
                    print(f"  {n}/{len(todo)} flights finished", flush=True)
    return [pickle.loads((RUNS / key_name(k)).read_bytes()) for k, _ in items]


def base_opts():
    return {"tau": TAU, "w_min": W_MIN, "thresholds": None, "static_weight": 1.0}


def calibrate():
    """Rebuild Part B's calibration exactly (clean tuning flights; deterministic)."""
    n = len(TUNING_STARTS)
    items = ([(("calib", "NBV", mu, s), ("NBV", TUNING_STARTS, s, "Clean", "-", "equal", mu, None, True, base_opts()))
              for mu in (0.0, MU) for s in range(n)]
             + [(("calib", p, 0.0, s), (p, TUNING_STARTS, s, "Clean", "-", "equal", 0.0, None, True, base_opts()))
                for p in ("Random", "Frontier") for s in range(n)])
    runs = run_cached(items)
    features = [f for r in runs for f in r["features"][CL_WARMUP:]]
    return Calibration.fit(features), features


def tune(calibration, features, quick=False):
    n = 1 if quick else len(TUNING_STARTS)
    conds = CL_CONDITIONS[:2] if quick else CL_CONDITIONS
    thresholds = {p: score_thresholds(calibration, features, percentile=p) for p in PERCENTILES}
    items = []
    for p in PERCENTILES:
        opts = {**base_opts(), "thresholds": thresholds[p]}
        items += [(("tune", "rejection", p, s, d), ("NBV", TUNING_STARTS, s, d, lv, "rejection", 0.0, calibration,
                                                   False, opts)) for d, lv in conds for s in range(n)]
    for w in STATIC_CHOICES:
        opts = {**base_opts(), "static_weight": w}
        items += [(("tune", "static", w, s, d), ("NBV", TUNING_STARTS, s, d, lv, "static", 0.0, calibration,
                                                False, opts)) for d, lv in conds for s in range(n)]
    print(f"Tuning rejection percentile and static weight on {n} tuning start(s): {len(items)} flights", flush=True)
    runs = run_cached(items)
    score = {}
    for (k, _), r in zip(items, runs):
        score.setdefault(k[1:3], []).append(r["iou"])
    score = {k: float(np.mean(v)) for k, v in score.items()}
    pick = {}
    for name, choices in (("rejection", PERCENTILES), ("static", STATIC_CHOICES)):
        best = choices[0]
        for c in choices[1:]:
            if score[(name, c)] > score[(name, best)] + 1e-9:
                best = c
        pick[name] = best
        print(f"  {name}: " + ", ".join(f"{c}: IoU {score[(name, c)]:.3f}" for c in choices) + f" -> chosen {best}",
              flush=True)
    settings = {"evidence_cutoff": TAU, "adaptive_weight_floor": W_MIN,
                "rejection_percentile": pick["rejection"],
                "rejection_thresholds": {s: float(v) for s, v in thresholds[pick["rejection"]].items()},
                "static_weight": float(pick["static"]),
                "tuning_mean_iou": {f"{k[0]} {k[1]}": v for k, v in score.items()},
                "tuning_starts": [list(t) for t in TUNING_STARTS]}
    return settings


def test(calibration, settings, starts):
    opts = {**base_opts(), "thresholds": settings["rejection_thresholds"], "static_weight": settings["static_weight"]}
    items = [(("test", sys, s, d), ("NBV", CL_TEST_STARTS, s, d, lv, fusion, 0.0, calibration, False, opts))
             for sys, fusion in SYSTEMS.items() for d, lv in CL_CONDITIONS for s in starts]
    print(f"Testing: {len(items)} closed-loop flights ({len(starts)} test start(s))", flush=True)
    runs = run_cached(items)
    for (k, _), r in zip(items, runs):
        r["system"] = k[1]
    return runs


def report(runs):
    starts = sorted({r["start"] for r in runs})

    def vals(sys, d, key):
        mine = sorted((r for r in runs if r["system"] == sys and r["degradation"] == d), key=lambda r: r["start"])
        return np.array([float(r[key]) for r in mine])

    lines = [f"Closed-loop fault experiment v2 ({len(starts)} test starts, 20 kJ, moderate severity from step 20)"]
    for key, title, fmt in (("iou", "Final IoU (higher is better)", "{:.3f}+-{:.3f}"),
                            ("path_length", "Distance flown, m", "{:.0f}+-{:.0f}"),
                            ("phantom", "Phantom voxels (lower is better)", "{:.0f}+-{:.0f}")):
        lines.append(f"\n{title}, mean +- std:")
        lines.append(f"{'condition':<16}" + "".join(f"{s:>28}" for s in SYSTEMS))
        for d, _ in CL_CONDITIONS:
            lines.append(f"{d:<16}" + "".join(f"{fmt.format(vals(s, d, key).mean(), vals(s, d, key).std()):>28}"
                                              for s in SYSTEMS))
    lines.append("\nCollisions (count of flights):")
    for d, _ in CL_CONDITIONS:
        lines.append(f"{d:<16}" + "".join(f"{int(vals(s, d, 'collided').sum()):>28}" for s in SYSTEMS))
    lines.append("\nNBV + adaptive minus each baseline, paired over test starts: mean [95% bootstrap interval], "
                 "Wilcoxon p (positive = adaptive better for IoU and distance; negative = better for phantoms)")
    for other in [s for s in SYSTEMS if s != "NBV + adaptive"]:
        lines.append(f"  vs {other}:")
        for d, _ in CL_CONDITIONS:
            cells = []
            for key in ("iou", "path_length", "phantom"):
                a, b = vals("NBV + adaptive", d, key), vals(other, d, key)
                m, lo, hi = paired_difference(a, b)
                cells.append(f"{key} {m:+.3f} [{lo:+.3f},{hi:+.3f}] p={wilcoxon_p(a, b):.3g}")
            lines.append(f"    {d:<15}" + " | ".join(cells))
    return "\n".join(lines)


def main():
    global WORKERS
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--smoke", action="store_true", help="1 tuning start, 2 conditions, 1 test start")
    ap.add_argument("--report", action="store_true", help="re-print the report from saved runs")
    args = ap.parse_args()
    WORKERS = args.workers
    global RUNS, OUT
    if args.smoke:
        OUT = OUT.parent / "closed_loop_baselines_v2_smoke"
        RUNS = OUT / "runs"
    OUT.mkdir(parents=True, exist_ok=True)
    calibration, features = calibrate()
    print(f"Calibration from {len(features)} clean tuning frames", flush=True)
    if args.report and (OUT / "settings.yaml").exists():
        settings = yaml.safe_load((OUT / "settings.yaml").read_text())
    else:
        settings = tune(calibration, features, quick=args.smoke)
        (OUT / "settings.yaml").write_text(yaml.safe_dump(settings, sort_keys=False))
    runs = test(calibration, settings, [0] if args.smoke else range(len(CL_TEST_STARTS)))
    text = report(runs)
    print(text)
    (OUT / "report.txt").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
