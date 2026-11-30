"""
reproduce.py - one command to regenerate and check every table and figure in the paper.

    python reproduce.py            # from the saved runs (~1 min): rebuilds all reports and figures, then checks
                                   # that every report is identical to the one used in the paper
    python reproduce.py --quick    # re-runs a few experiments FROM RAW DATA (~4 min, needs the EuRoC data):
                                   # 3 EuRoC replays + 1 closed-loop flight, compared with the saved results

Nothing is lost: before anything is regenerated, every report is copied to results/reproduce_check/<time>/before/.
The saved runs (experiments/outputs/*.pkl and results/**/*.pkl, ~210 MB) are not in git; download them from the
GitHub release (see README) and unpack them in this folder. A full re-run from raw data is described in the README.
"""

import argparse
import difflib
import pickle
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUTS = ROOT / "experiments" / "outputs"

# (what the paper uses it for, command, report files it writes)
STEPS = [
    ("EuRoC tables, sweep and trust figures (Tables II, III, V; Figs. 3-4)",
     ["experiments.run_euroc_eval", "--from-cache"], ["experiments/outputs/euroc_eval_report.txt"]),
    ("TUM results (Sec. V-C)", ["experiments.run_real_eval", "--from-cache"], ["experiments/outputs/real_eval_report.txt"]),
    ("Simulation and closed-loop ablation (Fig. 5)", ["experiments.run_phase5", "--from-cache"], []),
    ("Closed loop with all baselines (Table VII)", ["experiments.run_closed_baselines_v2", "--report"],
     ["results/closed_loop_baselines_v2/report.txt"]),
    ("Main comparisons (Table IV)", ["experiments.analysis_v2_stats"], ["results/analysis_v2/main_comparisons.txt"]),
    ("Detection at equal false alarms", ["experiments.analysis_v2_detection"], ["results/analysis_v2/detection_equal_fa.txt"]),
    ("10 cm F-score, gap closed, cut-off readout", ["experiments.analysis_v2_mapping"], ["results/analysis_v2/mapping.txt"]),
    ("Separation of clean vs faulty frames (TUM discussion)", ["experiments.analysis_v2_separation"],
     ["results/analysis_v2/separation.txt"]),
]
NEEDED = ["experiments/outputs/euroc_eval.pkl", "experiments/outputs/real_eval.pkl",
          "experiments/outputs/phase5_closed.pkl", "experiments/outputs/phase5_sweep.pkl",
          "results/closed_loop_baselines_v2/runs"]


def run(module_args, log):
    t = time.time()
    with open(log, "w", encoding="utf-8") as f:
        code = subprocess.call([sys.executable, "-u", "-m", *module_args], cwd=ROOT, stdout=f, stderr=subprocess.STDOUT)
    return code, time.time() - t


def full(check):
    missing = [p for p in NEEDED if not (ROOT / p).exists()]
    if missing:
        sys.exit("Saved runs not found: " + ", ".join(missing) + "\nDownload them from the GitHub release (README).")
    before = check / "before"
    for _, _, files in STEPS:
        for f in files:
            if (ROOT / f).exists():
                (before / f).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(ROOT / f, before / f)
    rows = []
    for title, cmd, files in STEPS:
        print(f"- {title} ...", flush=True)
        code, sec = run(cmd, check / f"{cmd[0].split('.')[-1]}.log")
        for f in files or [None]:
            if code != 0:
                status = f"FAILED (exit {code}; see {check.name}/{cmd[0].split('.')[-1]}.log)"
            elif f is None:
                status = "figures rebuilt"
            elif not (before / f).exists():
                status = "new (no earlier copy to compare)"
            else:
                a = (before / f).read_text(encoding="utf-8").splitlines()
                b = (ROOT / f).read_text(encoding="utf-8").splitlines()
                n = sum(1 for d in difflib.ndiff(a, b) if d[:1] in "+-")
                status = "IDENTICAL to the paper's version" if n == 0 else f"DIFFERS ({n} lines; earlier copy in {before})"
            rows.append((title, f or "-", status, sec))
            print(f"    {f or ''} {status}  ({sec:.0f} s)", flush=True)
    return rows


def quick(check):
    """Re-run a few experiments from raw data and compare with the saved runs."""
    from experiments import run_euroc_eval as ev
    from experiments.run_closed_baselines_v2 import base_opts, calibrate
    from experiments.run_phase5 import CL_TEST_STARTS, closed_one
    data = pickle.loads((OUTS / "euroc_eval.pkl").read_bytes())
    setup, saved = data["setup"], data["runs"]
    flight, cond = "V1_02_medium", ("paper", "Range bias", "moderate")
    rows = []
    for method in ("Equal weight", "Threshold rejection", "Adaptive trust"):
        t = time.time()
        r = ev.run_one((flight, cond, method, 0, setup))
        old = next(s for s in saved if s["flight"] == flight and s["degradation"] == "Range bias"
                   and s["level"] == "moderate" and s["set"] == "paper" and s["method"] == method and s["rep"] == 0)
        same = abs(r["scan_iou"] - old["scan_iou"]) < 1e-9
        rows.append((f"EuRoC {flight}, moderate range bias, {method}", f"laser-scan IoU {r['scan_iou']:.4f} "
                     f"(saved {old['scan_iou']:.4f})", "MATCHES" if same else "DIFFERS", time.time() - t))
        print("   ", *rows[-1][:3], flush=True)
    t = time.time()
    calibration, _ = calibrate()
    r = closed_one(("NBV", CL_TEST_STARTS, 0, "Range bias", "moderate", "adaptive", 0.0, calibration, False, base_opts()))
    old = pickle.loads((ROOT / "results" / "closed_loop_baselines_v2" / "runs" /
                        "test__NBV_p_adaptive__0__Range_bias.pkl").read_bytes())
    same = abs(r["iou"] - old["iou"]) < 1e-9
    rows.append(("Closed loop, test start 0, range bias, NBV + adaptive", f"final IoU {r['iou']:.4f} "
                 f"(saved {old['iou']:.4f})", "MATCHES" if same else "DIFFERS", time.time() - t))
    print("   ", *rows[-1][:3], flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--quick", action="store_true", help="re-run 3 EuRoC replays + 1 closed-loop flight from raw data")
    args = ap.parse_args()
    check = ROOT / "results" / "reproduce_check" / (time.strftime("%Y%m%d_%H%M%S") + ("_quick" if args.quick else ""))
    check.mkdir(parents=True, exist_ok=True)
    rows = quick(check) if args.quick else full(check)
    lines = [f"{'quick check from raw data' if args.quick else 'Rebuilt from saved runs'} - {time.ctime()}", ""]
    lines += [f"{a:<62} {b:<48} {c}  ({d:.0f} s)" for a, b, c, d in rows]
    ok = all(("IDENTICAL" in c or "MATCHES" in c or "rebuilt" in c or c.startswith("new")) for _, _, c, _ in rows)
    lines += ["", "ALL CHECKS PASSED" if ok else "SOME CHECKS DID NOT PASS - see above"]
    (check / "summary.txt").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print(f"\nsummary: {check / 'summary.txt'}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
