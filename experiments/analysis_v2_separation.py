"""
analysis_v2_separation.py - Phase 2b: how well do raw residuals separate clean from faulty frames?

Calibration / tuning data ONLY (EuRoC V1_01, V2_01; TUM desk, desk2). For each geometric fault at moderate
severity, replays the calibration sequence with equal weighting (so no method's decisions shape the map)
and records every frame's residual features. Area under the ROC curve (AUROC) for "clean frame vs faulty
frame" is computed from (a) the range anomaly score used by both rejection and adaptive trust, and
(b) each raw range feature on its own. 0.5 = no separation, 1.0 = perfect.

Hypothesis (stated before looking): sharp separation favours hard rejection (TUM, Kinect depth); overlap
favours soft adaptive weighting (EuRoC, stereo depth).

    python -u -m experiments.analysis_v2_separation --workers 2
Writes results/analysis_v2/separation.txt and one file per replay in results/analysis_v2/separation_runs/.
"""

import argparse
import pickle
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "analysis_v2"
RUNS = OUT / "separation_runs"
FAULTS = ("Range bias", "Pose drift", "Time offset", "Sparse returns")
DATASETS = {"EuRoC": ("experiments.run_euroc_eval", "euroc_eval.pkl", ("V1_01_easy", "V2_01_easy")),
            "TUM": ("experiments.run_real_eval", "real_eval.pkl", ("desk", "desk2"))}


def one(job):
    ds, name, fault, setup = job
    import importlib
    mod = importlib.import_module(DATASETS[ds][0])
    cond = mod.CLEAN if fault == "Clean" else ("paper", fault, "moderate")
    r = mod.run_one((name, cond, "Equal weight", 2, {**setup, "keep_features": True}))
    return {"features": r["features"], "switch_on": r["switch_on"], "n_steps": r["n_steps"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()
    RUNS.mkdir(parents=True, exist_ok=True)
    lines = ["SEPARATION OF CLEAN vs FAULTY FRAMES on calibration data (AUROC; 0.5 = none, 1.0 = perfect)",
             "Faulty frames: after the fault switches on; clean frames: the clean replay of the same sequence "
             "(after warm-up).", ""]
    for ds, (modname, pkl, seqs) in DATASETS.items():
        setup = pickle.loads((ROOT / "experiments" / "outputs" / pkl).read_bytes())["setup"]
        setup = {k: setup[k] for k in ("calibration", "thresholds", "static_weight", "tau", "w_min") if k in setup}
        cal = setup["calibration"]
        jobs = [(ds, s, f, setup) for s in seqs for f in ("Clean",) + FAULTS]
        todo = [j for j in jobs if not (RUNS / f"{ds}_{j[1]}_{j[2].replace(' ', '_')}.pkl").exists()]
        print(f"{ds}: {len(todo)} replays to run", flush=True)
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for j, r in zip(todo, pool.map(one, todo)):
                (RUNS / f"{ds}_{j[1]}_{j[2].replace(' ', '_')}.pkl").write_bytes(pickle.dumps(r))
        res = {(j[1], j[2]): pickle.loads((RUNS / f"{ds}_{j[1]}_{j[2].replace(' ', '_')}.pkl").read_bytes())
               for j in jobs}
        warm = 10
        names = [n for n in cal.centre if n in res[(seqs[0], "Clean")]["features"][warm] and not n.startswith("rgb")]
        names = [n for n in names if n not in ("frame_missing",)]
        lines.append(f"== {ds} (calibration sequences: {', '.join(seqs)}) ==")
        lines.append(f"{'fault':<16}{'range score':>12}" + "".join(f"{n[:18]:>20}" for n in names))
        for f in FAULTS:
            row_vals = {}
            for key in ["score"] + names:
                y, x = [], []
                for s in seqs:
                    clean = res[(s, "Clean")]["features"][warm:]
                    bad = res[(s, f)]["features"][res[(s, f)]["switch_on"]:]
                    for lab, frames in ((0, clean), (1, bad)):
                        for fr in frames:
                            v = cal.sensor_scores(fr)["range"] if key == "score" else fr.get(key, np.nan)
                            if np.isfinite(v):
                                y.append(lab), x.append(v)
                auc = roc_auc_score(y, x) if len(set(y)) == 2 else np.nan
                row_vals[key] = max(auc, 1 - auc) if key != "score" else auc  # raw features: either direction
            lines.append(f"{f:<16}{row_vals['score']:>12.3f}" + "".join(f"{row_vals[n]:>20.3f}" for n in names))
        lines.append("")
    lines.append("Raw-feature columns use whichever direction separates better (max(AUROC, 1 - AUROC)); "
                 "the range-score column is one-directional (higher = more anomalous).")
    text = "\n".join(lines)
    print(text)
    (OUT / "separation.txt").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
