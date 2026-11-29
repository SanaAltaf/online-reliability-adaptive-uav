"""
run_real_eval.py - Task 7: open-loop evaluation of mapping and reliability on REAL TUM RGB-D data.

Run from the repo root:
    python -m experiments.run_real_eval                 # everything, about 2 hours on 8 cores
    python -m experiments.run_real_eval --from-cache    # re-print tables and figures from saved results

Open loop only: every run replays the recorded camera path. Nothing here involves the planner, so
the paper's closed-loop results remain simulation-only.

Design
------
Data       TUM RGB-D freiburg1 (handheld Kinect, NOT a UAV), every 5th frame (6 Hz).
           Calibration / tuning sequences: desk, desk2.   Test sequences: xyz, room.
           Calibration never sees a test sequence.
Training   (as in the paper's Phase 3/5) Calibration = median / MAD of the 7 residual features over
           clean replays of desk and desk2 (equal weight, ground-truth pose, steps >= WARMUP).
           Threshold rejection = 99th percentile of the clean anomaly scores.
           Static weight = the choice in {0.25, 0.5, 0.75, 1} with the best mean reference-map IoU on
           desk and desk2 (clean + the 8 degradations at the paper's moderate severity).
           Overlap check (as on EuRoC): frames where the map can predict less than the 1st percentile
           of calibration coverage carry no range evidence (Calibration.min_coverage).
           Map evidence cut-off and weight floor (as on EuRoC): a voxel counts as occupied only if its
           log-odds exceed the cut-off. Cut-off in {0, 0.1, 0.2, 0.425} and adaptive weight floor in
           {0.1, 0} are chosen together as the best mean reference-map IoU of ADAPTIVE TRUST on desk and
           desk2 (clean + moderate degradations; ties keep the original 0 / 0.1). Calibration,
           thresholds and the static weight are then fitted at the chosen cut-off, used by every method.
           The reference map itself stays p > 0.5.
Reference  For each sequence, a REFERENCE MAP is built from ALL clean frames (30 Hz, about 5x more
           frames than any evaluated run) with ground-truth pose and equal weight. Voxels with
           p > 0.5 form the reference occupied set. Runs are scored against it:
             reference-map IoU, precision, recall, phantom voxels (occupied in the run, free or
             unknown in the reference).
           This is NOT ground truth of the world: it is what the same sensor and mapper produce
           from all the clean data. It is always called "reference-map IoU".
           Colour (the only map quantity that RGB-only degradations can change): held-out-view
           colour error. Predict the RGB image from the map at 24 frames that no run uses
           (frame index = 2 mod 5) with ground-truth pose, and compare with the real clean image
           there (mean |difference|, 0..1).
Conditions Clean; the paper's 8 degradations x 3 severities (imported from run_phase5); and a
           SCALE-MATCHED set for the 3 geometric degradations (range bias, pose drift, time offset),
           chosen so each severity has the same effect relative to scene depth as in the simulator
           (see Task 6). 1 + 24 + 9 = 34 conditions.
Methods    Equal weight, threshold rejection, static weight, adaptive trust, adaptive without
           temporal smoothing, oracle (run_phase5.make_policy, unchanged).
Replicates 5 per test sequence. Replicate j uses Degrader seed j AND switch-on at
           SWITCH_FRACS[j] of the sequence (40 % .. 60 %). The switch-on varies because several
           degradations are deterministic (range bias, blur, overexposure, time offset): with seeds
           alone their replicates would be identical. Every method sees exactly the same replicate,
           so comparisons are paired. 2 sequences x 5 replicates = 10 pairs per condition.
           CAVEAT (state it in the paper): replicates of one sequence share the same recording, so
           the 10 pairs are not 10 independent flights; p-values computed over them overstate the
           evidence. The per-sequence columns show whether the two independent recordings agree.
           Clean does not depend on seed or switch-on: n = 2 (one per sequence), no test.

Saves to experiments/outputs/:
  real_eval_report.txt      every table printed below
  real_eval_runs.csv        one row per run (scalar results)
  real_eval_sweep.png       primary map metric against severity, per degradation and method
  real_eval_detection.png   detection F1 and AUROC against severity
  real_eval_trust.png       trust over time, adaptive with and without smoothing (xyz)
  real_eval.pkl             raw results for --from-cache (not tracked by git)
"""

import argparse
import contextlib
import csv
import io
import os
import pickle
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_auc_score

from experiments.run_phase1 import INK_2, OUT_DIR
from experiments.run_phase5 import (DEGRADATIONS, EVIDENCE_CHOICES, FLOOR_CHOICES, LEVELS, METHOD_COLORS,
                                    METHODS, RGB_ONLY, SEVERITIES, affected_sensors, make_policy)
from experiments.stats import holm, paired_difference, wilcoxon_p
from models.calibration import Calibration
from models.color_map import block_average
from models.expected_observation import predict_ranges
from models.fusion import EqualWeight, score_thresholds
from models.occupancy_grid import OccupancyGrid
from realdata.replay import ReplayFrame, RgbdCamera, grid_for_frames, prepare_tum, run_replay
from realdata.tum_rgbd import TumSequence
from simulator.degradations import DegradationConfig

# ---- settings ----------------------------------------------------------------------------------
DATA = Path(__file__).resolve().parents[3] / "data" / "tum"
CALIB_SEQS, TEST_SEQS = ("desk", "desk2"), ("xyz", "room")
STRIDE, FPS = 5, 30.0
STEP_S = STRIDE / FPS                         # seconds per replay step
VOXEL, MAX_RANGE, LARGE_RESIDUAL = 0.05, 4.0, 0.10  # as in Task 5 (large residual = two voxels)
WARMUP = 10                                    # steps (1.7 s) before features are used / scored
REPLICATES = 5
SWITCH_FRACS = (0.40, 0.45, 0.50, 0.55, 0.60)
N_CHECK = 24
STATIC_CHOICES = (0.25, 0.5, 0.75, 1.0)
MIN_COVERAGE_PERCENTILE = 1
# Scale-matched severities (Task 6): same effect relative to scene depth as the simulator's
# mild / moderate / severe (sim: 6.3 m median range, 0.94 m per step; real: ~1.1-1.5 m, ~2-3 cm per step).
SCALED = {
    "Range bias":  [{"range_bias": v} for v in (0.05, 0.15, 0.29)],
    "Pose drift":  [{"pose_drift_std": v} for v in (0.0045, 0.012, 0.022)],
    "Time offset": [{"time_offset_steps": v} for v in (3, 9, 18)],
}
CLEAN = ("-", "Clean", "-")
CONDITIONS = ([CLEAN] + [("paper", d, lv) for d in DEGRADATIONS for lv in LEVELS]
              + [("scaled", d, lv) for d in SCALED for lv in LEVELS])
OTHERS = ["Equal weight", "Threshold rejection", "Static weight", "Adaptive, no smoothing", "Oracle"]
DETECTORS = ("Threshold rejection", "Adaptive trust", "Adaptive, no smoothing")


def label(cond):
    s, d, lv = cond
    return "Clean" if d == "Clean" else f"{d} {lv}" + (" (scaled)" if s == "scaled" else "")


def config_for(cond, start_step):
    s, d, lv = cond
    if d == "Clean":
        return DegradationConfig()
    table = SEVERITIES if s == "paper" else SCALED
    return DegradationConfig(**table[d][LEVELS.index(lv)], start_step=start_step)


def switch_on(n_steps, rep):
    return int(round(SWITCH_FRACS[rep] * n_steps))


def primary(d):
    return ("color_err", "held-out-view colour error (lower is better)") if d in RGB_ONLY \
        else ("iou", "reference-map IoU (higher is better)")


# ---- data: replay frames, reference map, colour check views ------------------------------------
def seq_path(name):
    return DATA / f"rgbd_dataset_freiburg1_{name}"


def prepare_reference(name):
    """Build (once) and cache: stride-5 frames, the reference map from all frames, check views."""
    out = DATA / "cache" / f"{seq_path(name).name}_reference.npz"
    if out.exists():
        return str(out)
    seq = TumSequence(seq_path(name))
    camera = RgbdCamera(seq.K)
    prepare_tum(seq, camera, STRIDE, DATA / "cache" / f"{seq_path(name).name}_32x24_s{STRIDE}.npz")
    full = prepare_tum(seq, camera, 1, DATA / "cache" / f"{seq_path(name).name}_32x24.npz")
    grid = grid_for_frames(full, camera, VOXEL, MAX_RANGE)
    ref = run_replay(full, grid, camera, MAX_RANGE, predict=False)
    candidates = np.arange(2, len(full), STRIDE)  # never used by a stride-5 run (those are 0 mod 5)
    checks = candidates[np.round(np.linspace(0, len(candidates) - 1, N_CHECK)).astype(int)]
    np.savez_compressed(out, shape=np.array(grid.shape), origin=grid.origin, K=seq.K,
                        truth=grid.probability() > 0.5, n_ref_frames=len(full),
                        check_index=checks, check_T=np.array([full[i].T_world_cam for i in checks]),
                        check_rgb=np.array([full[i].rgb for i in checks]))
    return str(out)


@lru_cache(maxsize=None)
def load(name):
    r = np.load(DATA / "cache" / f"{seq_path(name).name}_reference.npz")
    s = np.load(DATA / "cache" / f"{seq_path(name).name}_32x24_s{STRIDE}.npz")
    frames = [ReplayFrame(T, rg, c, t) for T, rg, c, t in zip(s["T"], s["ranges"], s["rgb"], s["t"])]
    checks = [ReplayFrame(T, None, c) for T, c in zip(r["check_T"], r["check_rgb"])]
    return {"frames": frames, "shape": tuple(r["shape"]), "origin": r["origin"], "truth": r["truth"],
            "camera": RgbdCamera(r["K"]), "checks": checks, "n_ref_frames": int(r["n_ref_frames"])}


def color_check_error(grid, colors, camera, checks):
    """models.metrics.color_view_error for recorded views: mean |predicted - real colour| over check pixels."""
    errors = []
    for f in checks:
        _, hits = predict_ranges(grid, f.T_world_cam[:3, 3], camera.ray_directions(f.T_world_cam), MAX_RANGE)
        predicted = colors.predict(hits)
        real = block_average(f.rgb, camera.rgb_factor).reshape(-1, 3)
        ok = np.all(np.isfinite(predicted), axis=1)
        errors.append(np.abs(predicted[ok] - real[ok]).mean(axis=1))
    errors = np.concatenate(errors)
    return float(errors.mean()) if errors.size else float("nan")


# ---- one run (worker process) ------------------------------------------------------------------
def run_one(job):
    name, cond, method, rep, setup = job
    d = load(name)
    n = len(d["frames"])
    on = switch_on(n, rep) if cond != CLEAN else n
    config = config_for(cond, on)
    grid = OccupancyGrid(d["shape"], VOXEL, origin=d["origin"], occupied_threshold=setup.get("tau", 0.0))
    r = run_replay(d["frames"], grid, d["camera"], MAX_RANGE, config, seed=rep,
                   policy=make_policy(method, config, setup), truth=d["truth"], large_residual=LARGE_RESIDUAL)
    m = r.metrics[-1]
    out = {"sequence": name, "set": cond[0], "degradation": cond[1], "level": cond[2], "method": method,
           "rep": rep, "switch_on": on, "n_steps": n,
           "iou": m["occupied_iou"], "precision": m["precision"], "recall": m["recall"],
           "phantom": m["false_occupied"], "color_err": color_check_error(r.grid, r.colors, d["camera"], d["checks"]),
           # Diagnostic: reference-map IoU if the FINISHED map were read with another cut-off (readout only).
           "iou_readout": {t: float(np.sum((r.grid.log_odds > t) & d["truth"])
                                    / max(np.sum((r.grid.log_odds > t) | d["truth"]), 1)) for t in EVIDENCE_CHOICES},
           **{f"{k}_{s}": np.array([w[f"{k}_{s}"] for w in r.weights]) for k in ("trust", "w") for s in ("range", "rgb")}}
    if setup.get("keep_features"):
        out["features"] = r.features
    return out


WORKERS = os.cpu_count()  # set by --workers


def run_parallel(fn, jobs):
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        return list(pool.map(fn, jobs, chunksize=1))


def job_key(job):
    name, cond, method, rep, setup = job
    return (name, cond, method, rep, setup.get("tag", ""))


def run_resumable(jobs, partial_path, save_every=50):
    """Run jobs in parallel, checkpointing finished results to `partial_path` so an interrupted run resumes."""
    done = pickle.loads(partial_path.read_bytes()) if partial_path.exists() else {}
    pending = [j for j in jobs if job_key(j) not in done]
    print(f"  {len(jobs) - len(pending)} runs already done (checkpoint), {len(pending)} to go", flush=True)
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        futures = {pool.submit(run_one, j): job_key(j) for j in pending}
        for n, fut in enumerate(as_completed(futures), 1):
            done[futures[fut]] = fut.result()
            if n % save_every == 0 or n == len(pending):
                partial_path.write_bytes(pickle.dumps(done))
                print(f"  {n}/{len(pending)} runs finished", flush=True)
    return [done[job_key(j)] for j in jobs]


# ---- training on the calibration sequences -----------------------------------------------------
def train():
    print(f"Training on {', '.join(CALIB_SEQS)} (clean replays, equal weight, ground-truth pose, steps >= {WARMUP})")
    # 1. Calibration at every candidate evidence cut-off (it changes the map's predictions, hence the features).
    cal_jobs = [(name, CLEAN, "Equal weight", 0, {"keep_features": True, "tau": t, "tag": f"calib tau={t}"})
                for t in EVIDENCE_CHOICES for name in CALIB_SEQS]
    cal_runs = run_parallel(run_one, cal_jobs)
    calibrated = {}
    for t in EVIDENCE_CHOICES:
        features = [f for r, j in zip(cal_runs, cal_jobs) if j[4]["tau"] == t for f in r["features"][WARMUP:]]
        min_coverage = float(np.percentile([f["map_coverage"] for f in features], MIN_COVERAGE_PERCENTILE))
        features = [f for f in features if f["map_coverage"] >= min_coverage]
        cal = Calibration.fit(features)
        cal.min_coverage = min_coverage
        calibrated[t] = (cal, score_thresholds(cal, features, percentile=99), len(features))
    del cal_runs
    tune_conds = [CLEAN] + [("paper", d, "moderate") for d in DEGRADATIONS]
    # 2. Evidence cut-off and weight floor for adaptive trust (ties keep the original pair, listed first).
    settings = [(t, fl) for t in EVIDENCE_CHOICES for fl in FLOOR_CHOICES]
    ev_jobs = [(name, c, "Adaptive trust", 2, {"calibration": calibrated[t][0], "thresholds": calibrated[t][1],
                                               "static_weight": 1.0, "tau": t, "w_min": fl, "tag": f"tau={t} floor={fl}"})
               for t, fl in settings for name in CALIB_SEQS for c in tune_conds]
    print(f"  choosing the evidence cut-off and weight floor: {len(ev_jobs)} runs", flush=True)
    ev = run_resumable(ev_jobs, OUT_DIR / "real_eval_evidence_partial.pkl")
    by_setting = {st: float(np.mean([r["iou"] for r, j in zip(ev, ev_jobs) if (j[4]["tau"], j[4]["w_min"]) == st]))
                  for st in settings}
    best = settings[0]
    for st in settings[1:]:
        if by_setting[st] > by_setting[best] + 1e-9:
            best = st
    tau, w_min = best
    print("  adaptive-trust reference-map IoU by (cut-off, floor): "
          + ", ".join(f"({t}, {fl}): {v:.3f}" for (t, fl), v in by_setting.items()) + f" -> chosen {best}", flush=True)
    calibration, thresholds, n_features = calibrated[tau]
    print(f"  {n_features} calibration frames; overlap check {calibration.min_coverage:.3f}; rejection thresholds: "
          f"range {thresholds['range']:.2f}, rgb {thresholds['rgb']:.2f}")
    for k in calibration.centre:
        print(f"    {k:<24} centre {calibration.centre[k]:7.3f}  spread {calibration.spread[k]:7.3f}")
    setup = {"calibration": calibration, "thresholds": thresholds, "static_weight": 1.0, "tau": tau, "w_min": w_min,
             "evidence_tuning": by_setting}
    # 3. Static weight at the chosen cut-off.
    jobs = [(name, c, "Static weight", 2, {**setup, "static_weight": w, "tag": f"static {w}"})  # rep 2 = switch-on 50 %
            for w in STATIC_CHOICES for name in CALIB_SEQS for c in tune_conds]
    tune = run_parallel(run_one, jobs)
    mean_iou = {w: np.mean([r["iou"] for r, j in zip(tune, jobs) if j[4]["static_weight"] == w])
                for w in STATIC_CHOICES}
    setup["static_weight"] = max(mean_iou, key=mean_iou.get)
    setup.pop("tag", None)
    print("  mean reference-map IoU by static weight: " + ", ".join(f"{w}: {v:.3f}" for w, v in mean_iou.items())
          + f"  -> chosen {setup['static_weight']}")
    return setup


def evaluate():
    names = list(CALIB_SEQS) + list(TEST_SEQS)
    print("Preparing reference maps (all clean frames, ground-truth pose, equal weight)...")
    run_parallel(prepare_reference, names)
    refs = {}
    for name in names:
        d = load(name)
        refs[name] = {"steps": len(d["frames"]), "ref_frames": d["n_ref_frames"],
                      "ref_occupied": int(d["truth"].sum()), "grid": d["shape"]}
        print(f"  {name:<6} {refs[name]['steps']} replay steps; reference map from {refs[name]['ref_frames']} "
              f"frames, {refs[name]['ref_occupied']} occupied voxels, grid {refs[name]['grid']}")
    setup = train()
    jobs = []
    for name in TEST_SEQS:
        for cond in CONDITIONS:
            for method in METHODS:
                for rep in ([0] if cond == CLEAN else range(REPLICATES)):
                    jobs.append((name, cond, method, rep, setup))
    print(f"Testing: {len(jobs)} runs on {', '.join(TEST_SEQS)} with {WORKERS} processes...", flush=True)
    runs = run_resumable(jobs, OUT_DIR / "real_eval_partial.pkl")
    return {"refs": refs, "setup": {k: v for k, v in setup.items()}, "runs": runs}


# ---- analysis ----------------------------------------------------------------------------------
def match(runs, cond, **kw):
    s, d, lv = cond
    return sorted((r for r in runs if r["set"] == s and r["degradation"] == d and r["level"] == lv
                   and all(r[k] == v for k, v in kw.items())), key=lambda r: (r["sequence"], r["rep"]))


def values(runs, key, cond, **kw):
    return np.array([r[key] for r in match(runs, cond, **kw)], dtype=float)


def flagged(run, sensor):
    if run["method"].startswith("Adaptive"):
        return run[f"trust_{sensor}"] < 0.5
    return run[f"w_{sensor}"] == 0.0


def suspicion(run):
    if run["method"].startswith("Adaptive"):
        return 1.0 - np.minimum(run["trust_range"], run["trust_rgb"])
    return 1.0 - np.minimum(run["w_range"], run["w_rgb"])


def detection(runs, method):
    """Frame-level detection, as run_phase5.detection_rows, with each run's own switch-on step."""
    clean = match(runs, CLEAN, method=method)
    clean_alert = [(flagged(r, "range") | flagged(r, "rgb"))[WARMUP:] for r in clean]
    rows = {"false_alarm": float(np.concatenate(clean_alert).mean()),
            "false_alarm_by_seq": {r["sequence"]: float(a.mean()) for r, a in zip(clean, clean_alert)}}
    neg_a = np.concatenate(clean_alert)
    neg_s = np.concatenate([suspicion(r)[WARMUP:] for r in clean])
    for cond in CONDITIONS[1:]:
        sensors = affected_sensors(cond[1])
        if not sensors:
            continue  # dropped frames: nothing arrives to judge
        alerts, scores, labels, right, delays = [neg_a], [neg_s], [np.zeros(neg_a.size, bool)], [], []
        for r in match(runs, cond, method=method):
            on = r["switch_on"]
            alert = flagged(r, "range") | flagged(r, "rgb")
            hit = np.any([flagged(r, s) for s in sensors], axis=0)
            alerts.append(alert[WARMUP:])
            scores.append(suspicion(r)[WARMUP:])
            labels.append(np.arange(WARMUP, len(alert)) >= on)
            right.append(hit[on:][alert[on:]])
            delays.append(np.argmax(hit[on:]) if hit[on:].any() else np.nan)
        a, y, sc = np.concatenate(alerts), np.concatenate(labels), np.concatenate(scores)
        tp, fp, fn = np.sum(a & y), np.sum(a & ~y), np.sum(~a & y)
        right = np.concatenate(right)
        rows[cond] = {"f1": 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else np.nan,
                      "precision": tp / (tp + fp) if tp + fp else np.nan,
                      "recall": tp / (tp + fn) if tp + fn else np.nan,
                      "auroc": roc_auc_score(y, sc) if np.isfinite(sc).all() and 0 < y.mean() < 1 else np.nan,
                      "right_sensor": float(right.mean()) if right.size else np.nan,
                      "delay": float(np.nanmedian(delays)) if np.any(np.isfinite(delays)) else np.nan,
                      "missed_runs": int(np.sum(np.isnan(delays)))}
    return rows


def stars(p):
    return "" if not np.isfinite(p) else "**" if p < 0.01 else "*" if p < 0.05 else ""


def report(data):
    runs, refs, setup = data["runs"], data["refs"], data["setup"]
    print("=" * 110)
    print("TASK 7: open-loop evaluation on real TUM RGB-D data (handheld Kinect, not a UAV)")
    print(f"Calibration / tuning: {', '.join(CALIB_SEQS)}; test: {', '.join(TEST_SEQS)}; every {STRIDE}th frame "
          f"({FPS / STRIDE:.0f} Hz, {STEP_S:.3f} s per step); {VOXEL * 100:.0f} cm voxels, max range {MAX_RANGE} m")
    print(f"Static weight chosen on the calibration sequences: {setup['static_weight']}; rejection thresholds "
          f"range {setup['thresholds']['range']:.2f}, rgb {setup['thresholds']['rgb']:.2f}")
    if getattr(setup["calibration"], "min_coverage", None) is not None:
        print(f"Overlap check: range evidence ignored when the map predicts < {setup['calibration'].min_coverage:.3f} "
              f"of rays ({MIN_COVERAGE_PERCENTILE}st percentile on calibration sequences)")
    if "tau" in setup:
        print(f"Map evidence cut-off (log-odds) {setup['tau']} and adaptive weight floor {setup['w_min']}, chosen on the "
              "calibration sequences; mean adaptive-trust reference-map IoU there by (cut-off, floor): "
              + ", ".join(f"({t}, {fl}): {v:.3f}" for (t, fl), v in setup["evidence_tuning"].items()))
    for name, r in refs.items():
        print(f"  {name:<6} {r['steps']:>4} replay steps; reference map from {r['ref_frames']} clean frames, "
              f"{r['ref_occupied']} occupied voxels")
    print(f"Degraded conditions: {REPLICATES} replicates x {len(TEST_SEQS)} sequences = {REPLICATES * len(TEST_SEQS)} "
          "paired runs (replicates share a recording; see the caveat in the script header). Clean: n = 2.")

    tables = [("iou", "Reference-map IoU, mean +- std (higher is better)", "{:.3f}+-{:.3f}"),
              ("precision", "Reference-map precision, mean (phantom voxels lower it)", "{:.3f}"),
              ("recall", "Reference-map recall, mean (missed surfaces lower it)", "{:.3f}"),
              ("phantom", "Phantom voxels (occupied in the run, not in the reference map), mean", "{:.0f}"),
              ("color_err", "Held-out-view colour error, mean +- std (lower is better)", "{:.4f}+-{:.4f}")]
    for key, title, fmt in tables:
        width = 16 if "std" in title else 11
        print(f"\n{title}:")
        print(f"{'condition':<34}" + "".join(f"{m[:width - 1]:>{width}}" for m in METHODS))
        for cond in CONDITIONS:
            cells = []
            for m in METHODS:
                v = values(runs, key, cond, method=m)
                cells.append(fmt.format(np.nanmean(v), np.nanstd(v)) if "std" in title else fmt.format(np.nanmean(v)))
            print(f"{label(cond):<34}" + "".join(f"{c:>{width}}" for c in cells))

    # Paired comparisons on each condition's primary metric: adaptive trust minus each alternative.
    tests = []
    for cond in CONDITIONS:
        key = "iou" if cond == CLEAN else primary(cond[1])[0]
        sign = -1.0 if key == "color_err" else 1.0
        a_runs = match(runs, cond, method="Adaptive trust")
        a = sign * np.array([r[key] for r in a_runs])
        for other in OTHERS:
            b = sign * values(runs, key, cond, method=other)
            mean, lo, hi = paired_difference(a, b)
            by_seq = {s: float(np.mean([x - y for x, y, r in zip(a, b, a_runs) if r["sequence"] == s]))
                      for s in TEST_SEQS}
            p = wilcoxon_p(a, b) if a.size >= 5 else np.nan
            tests.append({"cond": cond, "other": other, "mean": mean, "lo": lo, "hi": hi, "p": p, "by_seq": by_seq})
    testable = [t for t in tests if np.isfinite(t["p"])]
    for t, q in zip(testable, holm([t["p"] for t in testable])):
        t["p_holm"] = q
    print(f"\nAdaptive trust minus each alternative, paired (positive = adaptive better). Primary metric: "
          "reference-map IoU, or held-out-view colour error with the sign flipped for RGB-only degradations "
          "(those rows in thousandths).")
    print(f"Cell: mean [95% bootstrap interval] (xyz mean / room mean); * raw Wilcoxon p < 0.05, ** < 0.01; "
          f"Holm over all {len(testable)} tests in the next table. Clean: n = 2, no test.")
    for other in OTHERS:
        print(f"\n  vs {other}:")
        for t in tests:
            if t["other"] != other:
                continue
            k = 1000 if t["cond"][1] in RGB_ONLY else 1
            s = t["by_seq"]
            print(f"    {label(t['cond']):<32} {t['mean'] * k:+.3f} [{t['lo'] * k:+.3f},{t['hi'] * k:+.3f}]"
                  f"{stars(t['p']):<2}  ({s['xyz'] * k:+.3f} / {s['room'] * k:+.3f})")
    agree = [t for t in testable if np.sign(t["by_seq"]["xyz"]) == np.sign(t["by_seq"]["room"]) != 0]
    print(f"\nSummary of the {len(testable)} tests: raw p < 0.05 in {sum(t['p'] < 0.05 for t in testable)}, "
          f"Holm-adjusted p < 0.05 in {sum(t['p_holm'] < 0.05 for t in testable)}; both sequences agree in sign in "
          f"{len(agree)}.")
    print(f"  (With 10 pairs the smallest possible Wilcoxon p is {2 / 2 ** 10:.4f}; Holm over {len(testable)} tests "
          f"multiplies it by up to {len(testable)}, so Holm significance is out of reach at this sample size.)")

    print("\nDetection, frame level. Alert = any sensor flagged (trust < 0.5, or frame rejected). Negatives: clean "
          "runs after warm-up and pre-switch-on steps of degraded runs. Delay in seconds of recording.")
    det = {m: detection(runs, m) for m in DETECTORS}
    for m, rows in det.items():
        by = ", ".join(f"{s} {v:.1%}" for s, v in rows["false_alarm_by_seq"].items())
        print(f"  {m}: false alarms on clean test replays {rows['false_alarm']:.1%} of frames ({by})")
    print(f"{'condition':<34}" + "".join(f"{m[:24]:>36}" for m in det))
    print(f"{'':<34}" + "".join(f"{'F1   AUROC  right  delay(s) missed':>36}" for _ in det))
    for cond in CONDITIONS[1:]:
        if not affected_sensors(cond[1]):
            continue
        cells = []
        for rows in det.values():
            r = rows[cond]
            delay = "never" if np.isnan(r["delay"]) else f"{r['delay'] * STEP_S:.2f}"
            cells.append(f"{r['f1']:.2f}  {r['auroc']:.2f}  {r['right_sensor']:5.0%}  {delay:>6}  {r['missed_runs']:>3}")
        print(f"{label(cond):<34}" + "".join(f"{c:>36}" for c in cells))
    print("  right = share of alerted degraded frames that flag a truly affected sensor; delay = median time to flag "
          "one; missed = runs (of 10) where an affected sensor was never flagged")
    if runs and "iou_readout" in runs[0]:
        geo = [c for c in CONDITIONS if c == CLEAN or c[1] not in RGB_ONLY]
        print(f"\nFairness check: mean reference-map IoU over clean + geometric conditions when each finished map is "
              f"read with another evidence cut-off (readout only; the runs used {setup.get('tau', 0.0)}):")
        print(f"{'method':<26}" + "".join(f"{'cut-off ' + str(t):>14}" for t in EVIDENCE_CHOICES))
        for m in METHODS:
            mine = [r for c in geo for r in match(runs, c, method=m)]
            print(f"{m:<26}" + "".join(f"{np.mean([r['iou_readout'][t] for r in mine]):>14.3f}"
                                       for t in EVIDENCE_CHOICES))
    return tests, det


# ---- figures -----------------------------------------------------------------------------------
def figure_sweep(runs, path):
    panels = [("paper", d) for d in DEGRADATIONS] + [("scaled", d) for d in SCALED]
    fig, axes = plt.subplots(3, 4, figsize=(17, 11.5), layout="constrained")
    x = np.arange(len(LEVELS))
    for ax, (s, d) in zip(axes.flat, panels):
        key, ylabel = primary(d)
        for k, m in enumerate(METHODS):
            mean = [np.nanmean(values(runs, key, (s, d, lv), method=m)) for lv in LEVELS]
            std = [np.nanstd(values(runs, key, (s, d, lv), method=m)) for lv in LEVELS]
            ax.errorbar(x + (k - 2.5) * 0.06, mean, yerr=std, color=METHOD_COLORS[m], marker="o", ms=5, lw=1.6,
                        capsize=2, label=m)
        ax.axhline(np.nanmean(values(runs, key, CLEAN, method="Equal weight")), color=INK_2, lw=1, ls=":")
        ax.set_xticks(x, LEVELS)
        ax.set_title(f"{d}{' (scale-matched)' if s == 'scaled' else ''}\n{ylabel}", loc="left", fontsize=10)
    axes.flat[-1].axis("off")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=6)
    fig.suptitle("Real TUM RGB-D (xyz, room), open loop: map quality against severity. Rows 1-2: paper severities; "
                 "row 3: scale-matched.\nDot = mean of 10 paired runs (2 sequences x 5 replicates), bar = 1 std; "
                 "dotted = clean, equal weight. IoU is against the reference map built from all clean frames.",
                 fontsize=11)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def figure_detection(det, path):
    shown = [c for c in CONDITIONS[1:] if affected_sensors(c[1])]
    groups = []
    for c in shown:
        g = (c[0], c[1])
        if g not in groups:
            groups.append(g)
    fig, axes = plt.subplots(2, len(groups), figsize=(2.2 * len(groups) + 1, 6), layout="constrained", sharey=True)
    x = np.arange(len(LEVELS))
    for col, (s, d) in enumerate(groups):
        for row, (key, name) in enumerate([("f1", "F1"), ("auroc", "AUROC")]):
            ax = axes[row, col]
            for m, rows in det.items():
                ax.plot(x, [rows[(s, d, lv)][key] for lv in LEVELS], color=METHOD_COLORS[m], marker="o", ms=5,
                        label=m)
            ax.set_xticks(x, ["mild", "mod.", "sev."], fontsize=8)
            ax.set_ylim(0, 1.03)
            if row == 0:
                ax.set_title(d + ("\n(scaled)" if s == "scaled" else ""), loc="left", fontsize=9)
            if col == 0:
                ax.set_ylabel(name)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=3)
    fig.suptitle("Real TUM RGB-D (xyz, room): frame-level detection against severity (higher is better)", fontsize=12)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def figure_trust(runs, path):
    shown = [(("paper", "Range bias", "moderate"), "range"), (("scaled", "Range bias", "moderate"), "range"),
             (("paper", "Pose drift", "moderate"), "range"), (("paper", "Low light", "mild"), "rgb"),
             (CLEAN, "range")]
    fig, axes = plt.subplots(1, len(shown), figsize=(18, 3.8), layout="constrained", sharey=True)
    for ax, (cond, sensor) in zip(axes, shown):
        on = None
        for m in ("Adaptive trust", "Adaptive, no smoothing"):
            r = match(runs, cond, method=m, sequence="xyz", rep=2 if cond != CLEAN else 0)[0]
            t = np.arange(len(r[f"trust_{sensor}"])) * STEP_S
            ax.plot(t, r[f"trust_{sensor}"], color=METHOD_COLORS[m], lw=1.4, label=m)
            on = r["switch_on"]
        if cond != CLEAN:
            ax.axvline(on * STEP_S, color=INK_2, lw=1, ls="--")
        ax.axhline(0.5, color=INK_2, lw=0.8, ls=":")
        ax.set_title(f"{label(cond)}: {sensor} trust", loc="left", fontsize=10)
        ax.set_xlabel("time in recording (s)")
        ax.set_ylim(-0.03, 1.03)
    axes[0].set_ylabel("trust (P healthy)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=2)
    fig.suptitle("freiburg1_xyz: trust with and without temporal smoothing (dashed = switch-on, dotted = alert level)",
                 fontsize=12)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def write_csv(runs, path):
    keys = ["sequence", "set", "degradation", "level", "method", "rep", "switch_on", "n_steps",
            "iou", "precision", "recall", "phantom", "color_err"]
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(keys[:8] + ["reference_map_iou"] + keys[9:])
        for r in runs:
            w.writerow([r[k] for k in keys])


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("--from-cache", action="store_true")
    parser.add_argument("--workers", type=int, default=os.cpu_count(),
                        help="parallel processes (fewer = less memory); an interrupted run resumes from its checkpoint")
    args = parser.parse_args()
    global WORKERS
    WORKERS = args.workers
    OUT_DIR.mkdir(exist_ok=True)
    cache = OUT_DIR / "real_eval.pkl"
    if args.from_cache:
        data = pickle.loads(cache.read_bytes())
    else:
        data = evaluate()
        cache.write_bytes(pickle.dumps(data))
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        tests, det = report(data)
    print(buf.getvalue())
    (OUT_DIR / "real_eval_report.txt").write_text(buf.getvalue(), encoding="utf-8")
    write_csv(data["runs"], OUT_DIR / "real_eval_runs.csv")
    figure_sweep(data["runs"], OUT_DIR / "real_eval_sweep.png")
    figure_detection(det, OUT_DIR / "real_eval_detection.png")
    figure_trust(data["runs"], OUT_DIR / "real_eval_trust.png")
    for f in ("real_eval_report.txt", "real_eval_runs.csv", "real_eval_sweep.png", "real_eval_detection.png",
              "real_eval_trust.png"):
        print(f"saved experiments/outputs/{f}")


if __name__ == "__main__":
    main()
