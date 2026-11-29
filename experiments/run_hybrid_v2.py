"""
run_hybrid_v2.py - Phase 3a: tune the HYBRID GATE on calibration data only, then freeze it.

Hybrid gate = adaptive trust, but the fusion weight is 0 whenever trust < gate (models.fusion.HybridGate).
Gate in {0 (= plain adaptive trust), 0.1, 0.2, 0.3, 0.5}; ties keep the first-listed value, so the gate is only
switched on if it helps on the tuning data.

Tuning data and criterion (same as each experiment's adaptive-trust tuning):
    EuRoC        V1_01, V2_01; clean + 8 degradations at moderate; mean laser-scan IoU
    TUM          desk, desk2;  clean + 8 degradations at moderate; mean reference-map IoU
    closed loop  4 tuning starts; clean + 5 range/pose degradations at moderate; mean final IoU
Every other setting (calibration, evidence cut-off, weight floor) is the one already frozen for that experiment.

    python -u -m experiments.run_hybrid_v2 --workers 3            # tune all three, write configs/frozen_v2.yaml
    python -u -m experiments.run_hybrid_v2 --smoke --workers 3    # 1 sequence / start, 2 conditions
Each run is saved to its own file in results/hybrid_v2/tune_runs/ (restart skips finished runs).
"""

import argparse
import importlib
import pickle
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "hybrid_v2"
GATES = (0.0, 0.1, 0.2, 0.3, 0.5)
REPLAY = {"EuRoC": ("experiments.run_euroc_eval", "euroc_eval.pkl", ("V1_01_easy", "V2_01_easy"), "scan_iou"),
          "TUM": ("experiments.run_real_eval", "real_eval.pkl", ("desk", "desk2"), "iou")}


def replay_job(job):
    ds, name, cond, setup = job
    mod = importlib.import_module(REPLAY[ds][0])
    r = mod.run_one((name, cond, "Hybrid gate", 2, setup))
    return {k: r[k] for k in (REPLAY[ds][3], "phantom")} | {"trust_range": r["trust_range"], "w_range": r["w_range"]}


def closed_job(job):
    from experiments.run_phase5 import closed_one
    r = closed_one(job)
    r.pop("features", None)
    return r


def fname(key):
    return "__".join(str(k).replace(" ", "_") for k in key) + ".pkl"


def run_all(fn, items, runs_dir, workers):
    runs_dir.mkdir(parents=True, exist_ok=True)
    todo = [(k, j) for k, j in items if not (runs_dir / fname(k)).exists()]
    print(f"  {len(items) - len(todo)} runs saved, {len(todo)} to run", flush=True)
    if todo:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(fn, j): k for k, j in todo}
            for n, fut in enumerate(as_completed(futures), 1):
                (runs_dir / fname(futures[fut])).write_bytes(pickle.dumps(fut.result()))
                if n % 10 == 0 or n == len(todo):
                    print(f"  {n}/{len(todo)} finished", flush=True)
    return [pickle.loads((runs_dir / fname(k)).read_bytes()) for k, _ in items]


def pick(score):
    best = GATES[0]
    for g in GATES[1:]:
        if score[g] > score[best] + 1e-9:
            best = g
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    out = OUT.parent / "hybrid_v2_smoke" if args.smoke else OUT
    runs_dir = out / "tune_runs"
    frozen = {"method": "Hybrid gate (adaptive trust; weight 0 when trust < gate)", "gate_choices": list(GATES),
              "rule": "best mean IoU on tuning data; ties keep the first-listed (0 = plain adaptive)"}
    for ds, (modname, pkl, seqs, metric) in REPLAY.items():
        mod = importlib.import_module(modname)
        setup = pickle.loads((ROOT / "experiments" / "outputs" / pkl).read_bytes())["setup"]
        base = {k: setup[k] for k in ("calibration", "thresholds", "static_weight", "tau", "w_min")}
        conds = [mod.CLEAN] + [("paper", d, "moderate") for d in mod.DEGRADATIONS]
        if args.smoke:
            seqs, conds = seqs[:1], [mod.CLEAN, ("paper", "Range bias", "moderate")]
        items = [((ds, g, s, c[1]), (ds, s, c, {**base, "gate": g, "tag": f"gate {g}"}))
                 for g in GATES for s in seqs for c in conds]
        print(f"{ds}: tuning the gate, {len(items)} replays", flush=True)
        runs = run_all(replay_job, items, runs_dir, args.workers)
        score = {g: float(np.mean([r[metric] for (k, _), r in zip(items, runs) if k[1] == g])) for g in GATES}
        g = pick(score)
        print(f"  {ds}: " + ", ".join(f"gate {k}: {v:.4f}" for k, v in score.items()) + f" -> chosen {g}", flush=True)
        frozen[ds] = {"gate": g, "tuning_mean_iou": score, "tuning_data": list(seqs),
                      "evidence_cutoff": float(base["tau"]), "weight_floor": float(base["w_min"])}

    from experiments.run_closed_baselines_v2 import base_opts, calibrate
    from experiments.run_phase4 import TUNING_STARTS
    from experiments.run_phase5 import CL_CONDITIONS
    import experiments.run_closed_baselines_v2 as cb
    cb.WORKERS = args.workers
    calibration, _ = calibrate()  # reuses the saved Phase 1 calibration flights
    starts = range(1) if args.smoke else range(len(TUNING_STARTS))
    conds = CL_CONDITIONS[:2] if args.smoke else CL_CONDITIONS
    items = [(("closed", g, s, d), ("NBV", TUNING_STARTS, s, d, lv, "hybrid", 0.0, calibration, False,
                                    {**base_opts(), "gate": g}))
             for g in GATES for d, lv in conds for s in starts]
    print(f"Closed loop: tuning the gate, {len(items)} flights", flush=True)
    runs = run_all(closed_job, items, runs_dir, args.workers)
    score = {g: float(np.mean([r["iou"] for (k, _), r in zip(items, runs) if k[1] == g])) for g in GATES}
    g = pick(score)
    print("  closed loop: " + ", ".join(f"gate {k}: {v:.4f}" for k, v in score.items()) + f" -> chosen {g}", flush=True)
    frozen["closed_loop"] = {"gate": g, "tuning_mean_iou": score, "tuning_starts": [list(t) for t in TUNING_STARTS],
                             "evidence_cutoff": 0.0, "weight_floor": 0.1}
    target = (out / "frozen_v2.yaml") if args.smoke else (ROOT / "configs" / "frozen_v2.yaml")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(yaml.safe_dump(frozen, sort_keys=False))
    print(f"wrote {target}", flush=True)


if __name__ == "__main__":
    main()
