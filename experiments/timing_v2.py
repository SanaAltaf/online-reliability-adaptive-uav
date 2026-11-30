"""
timing_v2.py - runtime per frame (Phase 7c). Measurement only: no method or setting is changed.

Real data: one clean EuRoC test replay (V1_02, every 4th frame, 10 cm voxels) per method, run in ONE process
on this laptop. Each stage of realdata.replay.ReplayMapper.step is timed by wrapping the functions it calls:
    predict  = ray-cast the map to predict the range image + colour prediction
    features = residual features (range + colour)
    trust    = the fusion policy's step (anomaly score + trust filter / rejection)
    update   = log-odds map update (+ colour map)
Closed loop: the planner's time per step is already saved in every closed-loop run (median per flight).

    python -u -m experiments.timing_v2        # ~3-5 min; writes results/timing_v2/timing.txt
"""

import pickle
import platform
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

import realdata.replay as rp
from experiments import run_euroc_eval as ev

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "timing_v2"
FLIGHT = "V1_02_medium"
METHODS = ("Equal weight", "Threshold rejection", "Adaptive trust")


def timed(fn, bucket, name):
    def wrapper(*a, **k):
        t = time.perf_counter()
        out = fn(*a, **k)
        bucket[name] += time.perf_counter() - t
        return out
    return wrapper


def time_replay(method, setup):
    bucket = defaultdict(float)
    orig = {n: getattr(rp, n) for n in ("predict_ranges", "range_features", "rgb_features")}
    rp.predict_ranges = timed(orig["predict_ranges"], bucket, "predict")
    rp.range_features = timed(orig["range_features"], bucket, "features")
    rp.rgb_features = timed(orig["rgb_features"], bucket, "features")
    orig_step = rp.ReplayMapper.step

    def step(self, i, frame):
        if self.policy is not None and not hasattr(self.policy, "_timed"):
            self.policy.step = timed(self.policy.step, bucket, "trust")
            self.policy._timed = True
        if not hasattr(self.grid, "_timed"):
            self.grid.integrate_scan = timed(self.grid.integrate_scan, bucket, "update")
            self.colors.integrate = timed(self.colors.integrate, bucket, "update")
            self.grid._timed = True
        t = time.perf_counter()
        out = orig_step(self, i, frame)
        bucket["total"] += time.perf_counter() - t
        bucket["frames"] += 1
        return out

    rp.ReplayMapper.step = step
    try:
        ev.run_one((FLIGHT, ev.CLEAN, method, 0, setup))
    finally:
        rp.ReplayMapper.step = orig_step
        for n, f in orig.items():
            setattr(rp, n, f)
    n = bucket.pop("frames")
    return {k: 1000 * v / n for k, v in bucket.items()}, int(n)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    setup = pickle.loads((ROOT / "experiments" / "outputs" / "euroc_eval.pkl").read_bytes())["setup"]
    ev.load(FLIGHT)  # load once so disk reading is not timed
    lines = [f"RUNTIME PER FRAME ({platform.processor() or platform.machine()}, one process, Python "
             f"{platform.python_version()})", "",
             f"Real data: EuRoC {FLIGHT}, clean, 32x24 range rays, 10 cm voxels; milliseconds per frame",
             f"{'method':<22}{'predict':>9}{'features':>10}{'trust':>8}{'update':>8}{'total':>8}{'frames':>8}"]
    for m in METHODS:
        ms, n = time_replay(m, setup)
        lines.append(f"{m:<22}{ms.get('predict', 0):>9.1f}{ms.get('features', 0):>10.1f}{ms.get('trust', 0):>8.2f}"
                     f"{ms.get('update', 0):>8.1f}{ms['total']:>8.1f}{n:>8}")
        print(lines[-1], flush=True)
    runs = [pickle.loads(p.read_bytes()) for p in (ROOT / "results" / "closed_loop_baselines_v2" / "runs").glob("test__*.pkl")]
    pt = np.array([r["plan_time"] for r in runs if "plan_time" in r])
    if pt.size:
        lines += ["", f"Closed loop (simulation, NBV planner, 392 candidate views, two moves ahead): median planning "
                      f"time per step {1000 * np.median(pt):.0f} ms (median over {pt.size} test flights; "
                      f"range of flight medians {1000 * pt.min():.0f}-{1000 * pt.max():.0f} ms)"]
    text = "\n".join(lines)
    print(text)
    (OUT / "timing.txt").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
