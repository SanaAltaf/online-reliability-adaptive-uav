"""
run_euroc_wmin.py - weight-floor sensitivity check on the real EuRoC flights (open loop).

Run from the repo root, AFTER experiments/run_euroc_eval.py (it reuses that run's calibration, thresholds and
results, from experiments/outputs/euroc_eval.pkl):
    python -u -m experiments.run_euroc_wmin --workers 4
    python -u -m experiments.run_euroc_wmin --from-cache      # re-print the report

Question: adaptive trust never weights a sensor below W_MIN = 0.1, so 10 % of a bad sensor's data still
reaches the map; threshold rejection drops it entirely and beat adaptive (and the oracle) at moderate / severe
geometric faults. Does a floor of 0 close that gap, and at what cost (mild faults, clean maps, false alarms)?

Re-runs, with the floor at 0 and everything else identical (same calibration, overlap check, flights,
conditions, replicates, seeds and switch-on steps, so every run pairs with run_euroc_eval's):
    Adaptive trust, floor 0;  Adaptive, no smoothing, floor 0;  Oracle, floor 0.
The other methods' runs are taken from run_euroc_eval unchanged.
"""

import argparse
import contextlib
import io
import os
import pickle

import numpy as np

from experiments import run_euroc_eval as E
from experiments.run_phase1 import OUT_DIR
from experiments.run_phase5 import RGB_ONLY, affected_sensors, make_policy
from experiments.run_real_eval import stars
from experiments.stats import holm, paired_difference, wilcoxon_p
from models.fusion import AdaptiveTrust, Oracle

FLOOR0 = {"Adaptive trust, floor 0": "Adaptive trust", "Adaptive, no smoothing, floor 0": "Adaptive, no smoothing",
          "Oracle, floor 0": "Oracle"}
COLUMNS = [("Equal weight", "Equal"), ("Threshold rejection", "Reject"),
           ("Adaptive trust", "Adapt .1"), ("Adaptive trust, floor 0", "Adapt 0"),
           ("Adaptive, no smoothing", "NoSm .1"), ("Adaptive, no smoothing, floor 0", "NoSm 0"),
           ("Oracle", "Oracle .1"), ("Oracle, floor 0", "Oracle 0")]
MAIN = "Adaptive trust, floor 0"
COMPARE = ["Threshold rejection", "Adaptive trust", "Equal weight"]


def floor_policy(method, config, setup):
    """Policy factory used by run_euroc_eval.run_one for the floor-0 methods (module level: picklable)."""
    if method == "Adaptive trust, floor 0":
        return AdaptiveTrust(setup["calibration"], w_min=0.0)
    if method == "Adaptive, no smoothing, floor 0":
        return AdaptiveTrust(setup["calibration"], w_min=0.0, memory=False)
    if method == "Oracle, floor 0":
        return Oracle(config, w_min=0.0)
    return make_policy(method, config, setup)


def evaluate():
    base = pickle.loads((OUT_DIR / "euroc_eval.pkl").read_bytes())
    setup = {**base["setup"], "policy_factory": floor_policy}
    print(f"Using run_euroc_eval's calibration (overlap check {setup['calibration'].min_coverage:.3f}, thresholds "
          f"range {setup['thresholds']['range']:.2f}, rgb {setup['thresholds']['rgb']:.2f})", flush=True)
    jobs = [(name, cond, method, rep, setup) for name in E.TEST for cond in E.CONDITIONS for method in FLOOR0
            for rep in ([0] if cond == E.CLEAN else range(E.REPLICATES))]
    print(f"Testing: {len(jobs)} runs on {len(E.TEST)} flights with {E.WORKERS} processes...", flush=True)
    new = E.run_resumable(jobs, OUT_DIR / "euroc_wmin_partial.pkl")
    return {"setup": {k: v for k, v in setup.items() if k != "policy_factory"}, "runs": base["runs"] + new}


def report(data):
    runs = data["runs"]
    n_pairs = len(E.TEST) * E.REPLICATES
    print("=" * 110)
    print("EuRoC weight-floor check: adaptive trust and oracle with the fusion-weight floor at 0 instead of 0.1")
    print("Open loop, real flights; same calibration, conditions, seeds and switch-on as run_euroc_eval. "
          f"Degraded: {n_pairs} paired runs (4 flights x 5); clean: n = 4.")
    print("Columns: Equal = equal weight; Reject = threshold rejection; Adapt / NoSm = adaptive trust with / without "
          "smoothing; Oracle; .1 / 0 = weight floor.")
    tables = [("scan_iou", "Laser-scan IoU (higher is better)", "{:.3f}"),
              ("ref_iou", "Reference-map IoU (higher is better)", "{:.3f}"),
              ("color_err", "Held-out-view brightness error (lower is better)", "{:.4f}"),
              ("phantom", "Phantom voxels (occupied in the map, not in the laser-scan truth)", "{:.0f}")]
    for key, title, fmt in tables:
        print(f"\n{title}, mean:")
        print(f"{'condition':<32}" + "".join(f"{short:>10}" for _, short in COLUMNS))
        for cond in E.CONDITIONS:
            cells = [fmt.format(np.nanmean(E.values(runs, key, cond, method=m))) for m, _ in COLUMNS]
            print(f"{E.label(cond):<32}" + "".join(f"{c:>10}" for c in cells))

    tests = []
    for cond in E.CONDITIONS[1:]:
        key = E.primary(cond[1])[0]
        sign = -1.0 if key == "color_err" else 1.0
        a_runs = E.match(runs, cond, method=MAIN)
        a = sign * np.array([r[key] for r in a_runs])
        for other in COMPARE:
            b = sign * E.values(runs, key, cond, method=other)
            mean, lo, hi = paired_difference(a, b)
            by = {f: float(np.mean([x - y for x, y, r in zip(a, b, a_runs) if r["flight"] == f])) for f in E.TEST}
            tests.append({"cond": cond, "other": other, "mean": mean, "lo": lo, "hi": hi, "p": wilcoxon_p(a, b),
                          "by": by})
    for t, q in zip(tests, holm([t["p"] for t in tests])):
        t["p_holm"] = q
    print(f"\nAdaptive trust with floor 0 minus each alternative, paired (positive = floor 0 better). Primary metric "
          f"as in run_euroc_eval (RGB-only rows: brightness error x 1000, sign flipped). Holm over {len(tests)} tests.")
    print("Cell: mean [95% bootstrap interval] stars (per-flight means: "
          + " / ".join(E.short(f) for f in E.TEST) + ")")
    for other in COMPARE:
        print(f"\n  vs {other}:")
        for t in (t for t in tests if t["other"] == other):
            k = 1000 if t["cond"][1] in RGB_ONLY else 1
            print(f"    {E.label(t['cond']):<32} {t['mean'] * k:+.3f} [{t['lo'] * k:+.3f},{t['hi'] * k:+.3f}]"
                  f"{stars(t['p_holm']):<2}  (" + " / ".join(f"{t['by'][f] * k:+.3f}" for f in E.TEST) + ")")
    agree = [t for t in tests if len({np.sign(round(v, 6)) for v in t["by"].values()}) == 1]
    print(f"\nSummary of {len(tests)} tests: Holm p < 0.05 in {sum(t['p_holm'] < 0.05 for t in tests)}; "
          f"all four flights agree in sign in {len(agree)}.")

    print("\nDetection (alert = trust < 0.5). The floor changes only the weights, but the map (and so later "
          "residuals) depends on them, so detection can shift a little.")
    dets = {m: E.detection(runs, m) for m in ("Threshold rejection", "Adaptive trust", MAIN)}
    for m, rows in dets.items():
        by = ", ".join(f"{E.short(f)} {v:.1%}" for f, v in rows["false_alarm_by_flight"].items())
        print(f"  {m}: false alarms on clean test flights {rows['false_alarm']:.1%} ({by})")
    print(f"{'condition':<32}" + "".join(f"{m[:24]:>26}" for m in dets))
    print(f"{'':<32}" + "".join(f"{'F1  AUROC  missed':>26}" for _ in dets))
    for cond in E.CONDITIONS[1:]:
        if not affected_sensors(cond[1]):
            continue
        cells = [f"{r[cond]['f1']:.2f}  {r[cond]['auroc']:.2f}  {r[cond]['missed_runs']:>3}" for r in dets.values()]
        print(f"{E.label(cond):<32}" + "".join(f"{c:>26}" for c in cells))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("--from-cache", action="store_true")
    parser.add_argument("--workers", type=int, default=os.cpu_count(),
                        help="parallel processes (fewer = less memory); an interrupted run resumes from its checkpoint")
    args = parser.parse_args()
    E.WORKERS = args.workers
    cache = OUT_DIR / "euroc_wmin.pkl"
    if args.from_cache:
        data = pickle.loads(cache.read_bytes())
    else:
        data = evaluate()
        cache.write_bytes(pickle.dumps(data))
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        report(data)
    print(buf.getvalue())
    (OUT_DIR / "euroc_wmin_report.txt").write_text(buf.getvalue(), encoding="utf-8")
    E.write_csv([r for r in data["runs"] if r["method"] in FLOOR0], OUT_DIR / "euroc_wmin_runs.csv")
    print("saved experiments/outputs/euroc_wmin_report.txt, euroc_wmin_runs.csv")


if __name__ == "__main__":
    main()
