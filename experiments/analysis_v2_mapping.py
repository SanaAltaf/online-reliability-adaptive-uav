"""
analysis_v2_mapping.py - Phase 2d / 2e from saved results (no new runs).

2d  EuRoC tolerance-based scores against the laser scan, within ONE voxel (10 cm; the only tolerance saved -
    5 cm is below the voxel size, 20 cm needs final maps, which were not saved): accuracy (precision),
    completeness (recall), F-score. And "share of gap closed" = (adaptive - best baseline) / (oracle - best
    baseline), best baseline = the better of equal / rejection / static on the TEST mean (generous to baselines).
2e  Evidence cut-off ablation: adaptive trust at cut-off 0 vs the tuned value, from the calibration-flight
    tuning runs (true runs at each cut-off), plus the readout of finished test maps (diagnostic only).
Writes results/analysis_v2/mapping.txt.
"""
import pickle
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "analysis_v2"
FAULTS = ("Range bias", "Pose drift", "Time offset")
BASE = ("Equal weight", "Threshold rejection", "Static weight")


def mean(runs, method, fault, key):
    v = [(key(r) if callable(key) else r[key]) for r in runs if r["method"] == method and r["set"] in ("paper", "-")
         and r["degradation"] == fault and (r["level"] == "moderate" or fault == "Clean")]
    return float(np.mean(v))


def f10(r):
    p, q = r["scan_precision_10cm"], r["scan_recall_10cm"]
    return 2 * p * q / max(p + q, 1e-12)


def main():
    L = []
    eu = pickle.loads((ROOT / "experiments/outputs/euroc_eval.pkl").read_bytes())
    runs = eu["runs"]
    L.append("== 2d EuRoC, within 10 cm of the laser scan (test flights, moderate) ==")
    L.append(f"{'condition':<14}" + "".join(f"{m[:20]:>22}" for m in BASE + ("Adaptive trust", "Oracle")))
    for name, key in (("accuracy", "scan_precision_10cm"), ("completeness", "scan_recall_10cm"), ("F-score", f10),
                      ("IoU (exact)", "scan_iou")):
        L.append(f"  {name}")
        for f in ("Clean",) + FAULTS:
            L.append(f"{f:<14}" + "".join(f"{mean(runs, m, f, key):>22.3f}" for m in BASE + ("Adaptive trust", "Oracle")))
    L.append("\n== 2d share of gap closed = (adaptive - best baseline) / (oracle - best baseline) ==")
    for ds, pkl, metrics in (("EuRoC", "euroc_eval.pkl", (("laser-scan IoU", "scan_iou"), ("F-score 10 cm", f10))),
                             ("TUM", "real_eval.pkl", (("reference-map IoU", "iou"),))):
        rr = pickle.loads((ROOT / "experiments/outputs" / pkl).read_bytes())["runs"]
        for mname, key in metrics:
            for f in FAULTS:
                b = {m: mean(rr, m, f, key) for m in BASE}
                best = max(b, key=b.get)
                a, o = mean(rr, "Adaptive trust", f, key), mean(rr, "Oracle", f, key)
                L.append(f"  {ds:<6}{mname:<19}{f:<13} best baseline {best:<20} {b[best]:.3f}  adaptive {a:.3f}  "
                         f"oracle {o:.3f}  -> gap closed {(a - b[best]) / (o - b[best]):+.0%}")
    L.append("\n== 2e evidence cut-off: adaptive trust, mean IoU over clean + moderate faults ==")
    for ds, pkl, metric, tuned in (("EuRoC calibration flights (laser-scan IoU)", "euroc_eval_evidence_partial.pkl", "scan_iou", 0.1),
                                   ("TUM calibration sequences (reference-map IoU)", "real_eval_evidence_partial.pkl", "iou", 0.0)):
        ev = pickle.loads((ROOT / "experiments/outputs" / pkl).read_bytes())
        by = {}
        for k, r in ev.items():
            by.setdefault(k[4], []).append(r[metric])
        L.append(f"  {ds}: " + ", ".join(f"{t}: {np.mean(v):.3f}" for t, v in sorted(by.items())) + f"  (tuned cut-off {tuned})")
    L.append("  EuRoC test flights, readout of finished adaptive maps at each cut-off (diagnostic, not a re-run):")
    for f in ("Clean",) + FAULTS:
        v = [r["scan_iou_readout"] for r in runs if r["method"] == "Adaptive trust" and r["set"] in ("paper", "-")
             and r["degradation"] == f and (r["level"] == "moderate" or f == "Clean")]
        L.append(f"    {f:<14}" + "  ".join(f"cut-off {t}: {np.mean([x[t] for x in v]):.3f}" for t in v[0]))
    text = "\n".join(L)
    print(text)
    (OUT / "mapping.txt").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
