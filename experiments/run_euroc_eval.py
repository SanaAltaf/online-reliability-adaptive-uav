"""
run_euroc_eval.py - open-loop evaluation of mapping and reliability on REAL EuRoC MAV flights.

Run from the repo root (in your own terminal, so a long run is not stopped):
    python -u -m experiments.run_euroc_eval --workers 4
    python -u -m experiments.run_euroc_eval --from-cache      # re-print tables and figures

It saves progress every 50 runs; if it stops, run the same command again and it resumes.

Open loop only: every run replays a recorded hexacopter flight with its ground-truth pose. Nothing here
involves the planner, so the paper's closed-loop results remain simulation-only.

Design (same as the TUM evaluation, experiments/run_real_eval.py, with UAV data and a laser-scan truth)
------
Data       EuRoC Vicon rooms (AscTec Firefly hexacopter; grayscale stereo -> depth by semi-global
           matching; Vicon 6-DoF ground truth; Leica laser scan of each room). Every 4th frame (5 Hz).
           Calibration / tuning flights: V1_01_easy, V2_01_easy. Test flights: V1_02_medium,
           V1_03_difficult, V2_02_medium, V2_03_difficult (two rooms, four independent recordings).
Training   Overlap check: min_coverage = 1st percentile of map coverage (share of rays the map can
           predict) on the calibration frames; below it the range check has no evidence (score NaN: threshold
           rejection accepts, the trust filter only predicts). Applies to every score-based method.
           Calibration = median / MAD of the residual features over clean replays of the two
           calibration flights (equal weight, steps >= WARMUP, coverage >= min_coverage); threshold rejection = 99th percentile of
           their anomaly scores; static weight = best mean laser-scan IoU over {0.25, 0.5, 0.75, 1} on
           the calibration flights (clean + the 8 degradations at the paper's moderate severity).
           Map evidence cut-off and weight floor: a voxel counts as occupied only if its log-odds exceed the
           cut-off (0 = the usual p > 0.5; one full-weight hit adds 0.85), so a few low-weight readings
           cannot create surfaces on their own. Cut-off in {0, 0.1, 0.2, 0.425} and adaptive weight floor in
           {0.1, 0} are chosen together as the best mean laser-scan IoU of ADAPTIVE TRUST on the calibration
           flights (clean + moderate degradations; ties keep the original 0 / 0.1). Calibration, thresholds
           and the static weight are then fitted at the chosen cut-off, which every method uses.
Scoring    * LASER-SCAN IoU (primary for range / pose problems): believed-occupied voxels vs the room's
             laser scan, restricted to the space a clean full-rate replay of that flight observed
             (realdata.euroc.scan_truth). Also its precision / recall, and precision / recall WITHIN ONE
             VOXEL (10 cm): stereo depth error (~7 cm) is close to the voxel size, so a surface often
             lands in the neighbouring voxel; the tolerant numbers separate "slightly off" from "wrong".
           * Reference-map IoU: against the map built from ALL clean frames (20 Hz) of that flight, as on
             TUM, so the two datasets can be compared.
           * Held-out-view brightness error (primary for blur / low light / overexposure): the map's
             predicted image at 24 frames no run uses vs the real clean image there.
Conditions Clean; the paper's 8 degradations x 3 severities; and a SCALE-MATCHED set for range bias,
           pose drift and time offset (same effect relative to scene depth as in the simulator; see
           run_euroc_degradations). 34 conditions.
Methods    Equal weight, threshold rejection, static weight, adaptive trust, adaptive without temporal
           smoothing, oracle (run_phase5.make_policy, unchanged).
Replicates 5 per test flight: Degrader seed j and switch-on at 40-60 % of the flight. Paired across
           methods. 4 flights x 5 = 20 pairs per condition (replicates of one flight share a recording;
           the per-flight columns show whether the four recordings agree). Clean: n = 4, no test.

Saves to experiments/outputs/: euroc_eval_report.txt, euroc_eval_runs.csv, euroc_eval_sweep.png,
euroc_eval_detection.png, euroc_eval_trust.png, euroc_eval.pkl (+ euroc_eval_partial.pkl while running).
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
from scipy.ndimage import binary_dilation
from sklearn.metrics import roc_auc_score

from experiments.run_phase1 import INK_2, OUT_DIR
from experiments.run_phase5 import (DEGRADATIONS, EVIDENCE_CHOICES, FLOOR_CHOICES, LEVELS, METHOD_COLORS,
                                    METHODS, RGB_ONLY, SEVERITIES, affected_sensors, make_policy)
from experiments.run_real_eval import flagged, stars, suspicion
from experiments.stats import holm, paired_difference, wilcoxon_p
from models.calibration import Calibration
from models.color_map import block_average
from models.expected_observation import predict_ranges
from models.fusion import EqualWeight, score_thresholds
from models.metrics import map_metrics
from models.occupancy_grid import OccupancyGrid
from realdata.euroc import EurocSequence, load_room_cloud, scan_truth
from realdata.replay import ReplayFrame, RgbdCamera, grid_for_frames, prepare_tum, run_replay
from simulator.degradations import DegradationConfig

DATA = Path(__file__).resolve().parents[3] / "data" / "euroc"
CALIB = ("V1_01_easy", "V2_01_easy")
TEST = ("V1_02_medium", "V1_03_difficult", "V2_02_medium", "V2_03_difficult")
STRIDE, FPS = 4, 20.0
STEP_S = STRIDE / FPS
VOXEL, MAX_RANGE, LARGE_RESIDUAL = 0.10, 6.0, 0.20
WARMUP = 10
REPLICATES = 5
MIN_COVERAGE_PERCENTILE = 1  # overlap check cut-off, from calibration flights only
SWITCH_FRACS = (0.40, 0.45, 0.50, 0.55, 0.60)
N_CHECK = 24
STATIC_CHOICES = (0.25, 0.5, 0.75, 1.0)
# Scale-matched severities for EuRoC (from run_euroc_degradations): the simulator's mild / moderate / severe
# effect relative to scene depth (sim median range 6.3 m; EuRoC test flights ~3.0 m, ~16 cm per step,
# ~250 steps after switch-on).
SCALED = {
    "Range bias":  [{"range_bias": v} for v in (0.12, 0.36, 0.72)],
    "Pose drift":  [{"pose_drift_std": v} for v in (0.0063, 0.017, 0.031)],
    "Time offset": [{"time_offset_steps": v} for v in (3, 8, 17)],
}
CLEAN = ("-", "Clean", "-")
CONDITIONS = ([CLEAN] + [("paper", d, lv) for d in DEGRADATIONS for lv in LEVELS]
              + [("scaled", d, lv) for d in SCALED for lv in LEVELS])
OTHERS = ["Equal weight", "Threshold rejection", "Static weight", "Adaptive, no smoothing", "Oracle"]
DETECTORS = ("Threshold rejection", "Adaptive trust", "Adaptive, no smoothing")
WORKERS = os.cpu_count()


def label(cond):
    s, d, lv = cond
    return "Clean" if d == "Clean" else f"{d} {lv}" + (" (scaled)" if s == "scaled" else "")


def short(name):
    return name.split("_")[0] + "_" + name.split("_")[1]  # V1_02_medium -> V1_02


def config_for(cond, start_step):
    s, d, lv = cond
    if d == "Clean":
        return DegradationConfig()
    table = SEVERITIES if s == "paper" else SCALED
    return DegradationConfig(**table[d][LEVELS.index(lv)], start_step=start_step)


def switch_on(n_steps, rep):
    return int(round(SWITCH_FRACS[rep] * n_steps))


def primary(d):
    return ("color_err", "held-out-view brightness error (lower is better)") if d in RGB_ONLY \
        else ("scan_iou", "laser-scan IoU (higher is better)")


# ---- data ----------------------------------------------------------------------------------------
def cache_path(name, stride):
    return DATA / "cache" / f"{name}_32x24_s{stride}.npz"


def prepare_reference(name):
    """Build (once) and cache the reference map, the laser-scan truth and the check views of one flight."""
    out = DATA / "cache" / f"{name}_reference.npz"
    if out.exists():
        return
    seq = EurocSequence(DATA / name)
    camera = RgbdCamera(seq.K, image_size=seq.stereo.size)
    prepare_tum(seq, camera, STRIDE, cache_path(name, STRIDE))
    full = prepare_tum(seq, camera, 1, cache_path(name, 1))
    template = grid_for_frames(full, camera, VOXEL, MAX_RANGE)
    ref = run_replay(full, OccupancyGrid(template.shape, VOXEL, origin=template.origin), camera, MAX_RANGE,
                     predict=False)
    truth = scan_truth(load_room_cloud(DATA / name), ref.grid, ref.grid.observed)
    candidates = np.arange(STRIDE // 2, len(full), STRIDE)  # never used by a stride-4 run (those are 0 mod 4)
    checks = candidates[np.round(np.linspace(0, len(candidates) - 1, N_CHECK)).astype(int)]
    np.savez_compressed(out, shape=np.array(template.shape), origin=template.origin, K=seq.K,
                        image_size=np.array(seq.stereo.size), ref=ref.grid.probability() > 0.5, scan=truth,
                        n_ref_frames=len(full), check_T=np.array([full[i].T_world_cam for i in checks]),
                        check_rgb=np.array([full[i].rgb for i in checks]))
    print(f"  prepared {name}: {len(full)} frames, grid {template.shape}, scan truth {int(truth.sum())} voxels",
          flush=True)


@lru_cache(maxsize=None)
def load(name):
    r = np.load(DATA / "cache" / f"{name}_reference.npz")
    s = np.load(cache_path(name, STRIDE))
    frames = [ReplayFrame(T, rg, c, t) for T, rg, c, t in zip(s["T"], s["ranges"], s["rgb"], s["t"])]
    checks = [ReplayFrame(T, None, c) for T, c in zip(r["check_T"], r["check_rgb"])]
    return {"frames": frames, "shape": tuple(r["shape"]), "origin": r["origin"], "ref": r["ref"], "scan": r["scan"],
            "camera": RgbdCamera(r["K"], image_size=tuple(r["image_size"])), "checks": checks,
            "n_ref_frames": int(r["n_ref_frames"])}


def color_check_error(grid, colors, camera, checks):
    errors = []
    for f in checks:
        _, hits = predict_ranges(grid, f.T_world_cam[:3, 3], camera.ray_directions(f.T_world_cam), MAX_RANGE)
        predicted = colors.predict(hits)
        real = block_average(f.rgb, camera.rgb_factor).reshape(-1, 3)
        ok = np.all(np.isfinite(predicted), axis=1)
        errors.append(np.abs(predicted[ok] - real[ok]).mean(axis=1))
    errors = np.concatenate(errors)
    return float(errors.mean()) if errors.size else float("nan")


def tolerant(believed, truth, tol=1):
    """Precision / recall when a voxel within `tol` voxels of the other set counts as a match."""
    p = float((believed & binary_dilation(truth, iterations=tol)).sum() / max(believed.sum(), 1))
    r = float((truth & binary_dilation(believed, iterations=tol)).sum() / max(truth.sum(), 1))
    return p, r


# ---- one run -------------------------------------------------------------------------------------
def run_one(job):
    name, cond, method, rep, setup = job
    d = load(name)
    n = len(d["frames"])
    on = switch_on(n, rep) if cond != CLEAN else n
    config = config_for(cond, on)
    grid = OccupancyGrid(d["shape"], VOXEL, origin=d["origin"], occupied_threshold=setup.get("tau", 0.0))
    r = run_replay(d["frames"], grid, d["camera"], MAX_RANGE, config, seed=rep,
                   policy=setup.get("policy_factory", make_policy)(method, config, setup),
                   large_residual=LARGE_RESIDUAL)
    believed = r.grid.believed_occupied()
    ms, mr = map_metrics(r.grid, d["scan"]), map_metrics(r.grid, d["ref"])
    p1, r1 = tolerant(believed, d["scan"])
    out = {"flight": name, "set": cond[0], "degradation": cond[1], "level": cond[2], "method": method, "rep": rep,
           "switch_on": on, "n_steps": n,
           "scan_iou": ms["occupied_iou"], "scan_precision": ms["precision"], "scan_recall": ms["recall"],
           "scan_precision_10cm": p1, "scan_recall_10cm": r1, "phantom": ms["false_occupied"],
           "ref_iou": mr["occupied_iou"], "color_err": color_check_error(r.grid, r.colors, d["camera"], d["checks"]),
           # Diagnostic: laser-scan IoU if the FINISHED map were read with another cut-off (readout only).
           "scan_iou_readout": {t: float(np.sum((r.grid.log_odds > t) & d["scan"])
                                         / max(np.sum((r.grid.log_odds > t) | d["scan"]), 1)) for t in EVIDENCE_CHOICES},
           **{f"{k}_{s}": np.array([w[f"{k}_{s}"] for w in r.weights]) for k in ("trust", "w") for s in ("range", "rgb")}}
    if setup.get("keep_features"):
        out["features"] = r.features
    return out


def job_key(job):
    return job[:4] + (job[4].get("tag", ""),)


def run_resumable(jobs, partial_path, save_every=50):
    done = pickle.loads(partial_path.read_bytes()) if partial_path.exists() else {}
    pending = [j for j in jobs if job_key(j) not in done]
    print(f"  {len(jobs) - len(pending)} runs already done (checkpoint), {len(pending)} to go", flush=True)
    if pending:
        with ProcessPoolExecutor(max_workers=WORKERS) as pool:
            futures = {pool.submit(run_one, j): job_key(j) for j in pending}
            for k, fut in enumerate(as_completed(futures), 1):
                done[futures[fut]] = fut.result()
                if k % save_every == 0 or k == len(pending):
                    partial_path.write_bytes(pickle.dumps(done))
                    print(f"  {k}/{len(pending)} runs finished", flush=True)
    return [done[job_key(j)] for j in jobs]


# ---- training + testing --------------------------------------------------------------------------
def evaluate():
    print("Preparing reference maps and laser-scan truth (one flight at a time, to keep memory low)...", flush=True)
    for name in CALIB + TEST:
        prepare_reference(name)
    refs = {}
    for name in CALIB + TEST:
        d = load(name)
        refs[name] = {"steps": len(d["frames"]), "ref_frames": d["n_ref_frames"], "ref_occupied": int(d["ref"].sum()),
                      "scan_voxels": int(d["scan"].sum()), "grid": d["shape"]}
    load.cache_clear()

    print(f"Training on {', '.join(CALIB)}", flush=True)
    # 1. Calibration at every candidate evidence cut-off (it changes the map's predictions, hence the features).
    cal_jobs = [(name, CLEAN, "Equal weight", 0, {"keep_features": True, "tau": t, "tag": f"calib tau={t}"})
                for t in EVIDENCE_CHOICES for name in CALIB]
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        cal_runs = list(pool.map(run_one, cal_jobs))
    calibrated = {}
    for t in EVIDENCE_CHOICES:
        features = [f for r, j in zip(cal_runs, cal_jobs) if j[4]["tau"] == t for f in r["features"][WARMUP:]]
        # Overlap check: frames where the map can predict less than the 1st percentile of calibration coverage
        # carry no range evidence (see Calibration.min_coverage); calibration statistics use the other frames.
        min_coverage = float(np.percentile([f["map_coverage"] for f in features], MIN_COVERAGE_PERCENTILE))
        features = [f for f in features if f["map_coverage"] >= min_coverage]
        calibration = Calibration.fit(features)
        calibration.min_coverage = min_coverage
        calibrated[t] = (calibration, score_thresholds(calibration, features, percentile=99), len(features))
    del cal_runs
    tune_conds = [CLEAN] + [("paper", d, "moderate") for d in DEGRADATIONS]
    # 2. Evidence cut-off and weight floor for adaptive trust (ties keep the original pair, listed first).
    settings = [(t, fl) for t in EVIDENCE_CHOICES for fl in FLOOR_CHOICES]
    ev_jobs = [(name, c, "Adaptive trust", 2, {"calibration": calibrated[t][0], "thresholds": calibrated[t][1],
                                               "static_weight": 1.0, "tau": t, "w_min": fl, "tag": f"tau={t} floor={fl}"})
               for t, fl in settings for name in CALIB for c in tune_conds]
    print(f"  choosing the evidence cut-off and weight floor: {len(ev_jobs)} runs", flush=True)
    ev = run_resumable(ev_jobs, OUT_DIR / "euroc_eval_evidence_partial.pkl")
    by_setting = {s: float(np.mean([r["scan_iou"] for r, j in zip(ev, ev_jobs)
                                    if (j[4]["tau"], j[4]["w_min"]) == s])) for s in settings}
    best = settings[0]
    for s in settings[1:]:
        if by_setting[s] > by_setting[best] + 1e-9:
            best = s
    tau, w_min = best
    print("  adaptive-trust laser-scan IoU by (cut-off, floor): "
          + ", ".join(f"({t}, {fl}): {v:.3f}" for (t, fl), v in by_setting.items()) + f" -> chosen {best}", flush=True)
    calibration, thresholds, n_features = calibrated[tau]
    setup = {"calibration": calibration, "thresholds": thresholds, "static_weight": 1.0, "tau": tau, "w_min": w_min,
             "evidence_tuning": by_setting}
    # 3. Static weight at the chosen cut-off.
    tune_jobs = [(name, c, "Static weight", 2, {**setup, "static_weight": w, "tag": f"static {w}"})
                 for w in STATIC_CHOICES for name in CALIB for c in tune_conds]
    tune = run_resumable(tune_jobs, OUT_DIR / "euroc_eval_tune_partial.pkl")
    mean_iou = {w: float(np.mean([r["scan_iou"] for r, j in zip(tune, tune_jobs) if j[4]["static_weight"] == w]))
                for w in STATIC_CHOICES}
    setup["static_weight"] = max(mean_iou, key=mean_iou.get)
    setup["static_tuning"] = mean_iou
    setup["n_calib_frames"] = n_features
    print(f"  {len(features)} calibration frames; thresholds range {thresholds['range']:.2f}, rgb {thresholds['rgb']:.2f}; "
          f"static weight {setup['static_weight']} (mean laser-scan IoU {mean_iou})", flush=True)

    jobs = [(name, cond, method, rep, setup) for name in TEST for cond in CONDITIONS for method in METHODS
            for rep in ([0] if cond == CLEAN else range(REPLICATES))]
    print(f"Testing: {len(jobs)} runs on {len(TEST)} flights with {WORKERS} processes...", flush=True)
    runs = run_resumable(jobs, OUT_DIR / "euroc_eval_partial.pkl")
    return {"refs": refs, "setup": setup, "runs": runs}


# ---- analysis ------------------------------------------------------------------------------------
def match(runs, cond, **kw):
    s, d, lv = cond
    return sorted((r for r in runs if r["set"] == s and r["degradation"] == d and r["level"] == lv
                   and all(r[k] == v for k, v in kw.items())), key=lambda r: (r["flight"], r["rep"]))


def values(runs, key, cond, **kw):
    return np.array([r[key] for r in match(runs, cond, **kw)], dtype=float)


def detection(runs, method):
    clean = match(runs, CLEAN, method=method)
    clean_alert = [(flagged(r, "range") | flagged(r, "rgb"))[WARMUP:] for r in clean]
    rows = {"false_alarm": float(np.concatenate(clean_alert).mean()),
            "false_alarm_by_flight": {r["flight"]: float(a.mean()) for r, a in zip(clean, clean_alert)}}
    neg_a = np.concatenate(clean_alert)
    neg_s = np.concatenate([suspicion(r)[WARMUP:] for r in clean])
    for cond in CONDITIONS[1:]:
        sensors = affected_sensors(cond[1])
        if not sensors:
            continue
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
                      "auroc": roc_auc_score(y, sc) if np.isfinite(sc).all() and 0 < y.mean() < 1 else np.nan,
                      "right_sensor": float(right.mean()) if right.size else np.nan,
                      "delay": float(np.nanmedian(delays)) if np.any(np.isfinite(delays)) else np.nan,
                      "missed_runs": int(np.sum(np.isnan(delays)))}
    return rows


def report(data):
    runs, refs, setup = data["runs"], data["refs"], data["setup"]
    n_pairs = REPLICATES * len(TEST)
    print("=" * 120)
    print("EuRoC MAV (AscTec Firefly hexacopter, Vicon rooms): open-loop evaluation on real UAV flights")
    print(f"Calibration / tuning: {', '.join(CALIB)} ({setup['n_calib_frames']} frames); test: {', '.join(TEST)}; "
          f"every {STRIDE}th frame ({FPS / STRIDE:.0f} Hz); {VOXEL * 100:.0f} cm voxels; max range {MAX_RANGE} m")
    print(f"Static weight: {setup['static_weight']} (mean laser-scan IoU on calibration flights: "
          + ", ".join(f"{w}: {v:.3f}" for w, v in setup["static_tuning"].items()) + ")")
    print(f"Rejection thresholds: range {setup['thresholds']['range']:.2f}, rgb {setup['thresholds']['rgb']:.2f}")
    print(f"Overlap check: range evidence ignored when the map predicts < {setup['calibration'].min_coverage:.3f} of rays "
          f"({MIN_COVERAGE_PERCENTILE}st percentile on calibration flights)")
    print(f"Map evidence cut-off (log-odds) {setup.get('tau', 0.0)} and adaptive weight floor {setup.get('w_min')}, "
          "chosen on the calibration flights; mean adaptive-trust laser-scan IoU there by (cut-off, floor): "
          + ", ".join(f"({t}, {fl}): {v:.3f}" for (t, fl), v in setup.get("evidence_tuning", {}).items()))
    for name, r in refs.items():
        print(f"  {name:<16} {r['steps']:>4} steps; reference map from {r['ref_frames']} frames ({r['ref_occupied']} "
              f"occupied voxels); laser-scan truth {r['scan_voxels']} voxels")
    print(f"Degraded conditions: {REPLICATES} replicates x {len(TEST)} flights = {n_pairs} paired runs. Clean: n = {len(TEST)}.")

    tables = [("scan_iou", "Laser-scan IoU, mean +- std (higher is better)", "{:.3f}+-{:.3f}"),
              ("scan_precision_10cm", "Laser-scan precision within 10 cm, mean", "{:.3f}"),
              ("scan_recall_10cm", "Laser-scan recall within 10 cm, mean", "{:.3f}"),
              ("ref_iou", "Reference-map IoU, mean +- std (higher is better)", "{:.3f}+-{:.3f}"),
              ("phantom", "Phantom voxels (occupied in the map, not in the laser-scan truth), mean", "{:.0f}"),
              ("color_err", "Held-out-view brightness error, mean +- std (lower is better)", "{:.4f}+-{:.4f}")]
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

    tests = []
    for cond in CONDITIONS:
        key = "scan_iou" if cond == CLEAN else primary(cond[1])[0]
        sign = -1.0 if key == "color_err" else 1.0
        a_runs = match(runs, cond, method="Adaptive trust")
        a = sign * np.array([r[key] for r in a_runs])
        for other in OTHERS:
            b = sign * values(runs, key, cond, method=other)
            mean, lo, hi = paired_difference(a, b)
            by = {f: float(np.mean([x - y for x, y, r in zip(a, b, a_runs) if r["flight"] == f])) for f in TEST}
            p = wilcoxon_p(a, b) if a.size >= 5 else np.nan
            tests.append({"cond": cond, "other": other, "mean": mean, "lo": lo, "hi": hi, "p": p, "by": by})
    testable = [t for t in tests if np.isfinite(t["p"])]
    for t, q in zip(testable, holm([t["p"] for t in testable])):
        t["p_holm"] = q
    print("\nAdaptive trust minus each alternative, paired (positive = adaptive better). Primary metric: laser-scan "
          "IoU, or held-out-view brightness error with the sign flipped for RGB-only problems (those rows x 1000).")
    print(f"Cell: mean [95% bootstrap interval] {{Holm-corrected Wilcoxon: * p < 0.05, ** p < 0.01 over "
          f"{len(testable)} tests}} (per-flight means: " + " / ".join(short(f) for f in TEST) + "). Clean: no test.")
    for other in OTHERS:
        print(f"\n  vs {other}:")
        for t in tests:
            if t["other"] != other:
                continue
            k = 1000 if t["cond"][1] in RGB_ONLY else 1
            s = stars(t.get("p_holm", np.nan))
            print(f"    {label(t['cond']):<32} {t['mean'] * k:+.3f} [{t['lo'] * k:+.3f},{t['hi'] * k:+.3f}]{s:<2}  ("
                  + " / ".join(f"{t['by'][f] * k:+.3f}" for f in TEST) + ")")
    agree = [t for t in testable if len({np.sign(round(v, 6)) for v in t["by"].values()}) == 1]
    print(f"\nSummary of {len(testable)} tests: raw p < 0.05 in {sum(t['p'] < 0.05 for t in testable)}, Holm p < 0.05 "
          f"in {sum(t['p_holm'] < 0.05 for t in testable)}; all four flights agree in sign in {len(agree)}.")
    print(f"  (smallest possible Wilcoxon p with {n_pairs} pairs: {2 / 2 ** n_pairs:.1e})")

    print("\nDetection, frame level. Alert = any sensor flagged (trust < 0.5, or frame rejected). Negatives: clean "
          "runs after warm-up and pre-switch-on steps of degraded runs. Delay in seconds of flight.")
    det = {m: detection(runs, m) for m in DETECTORS}
    for m, rows in det.items():
        by = ", ".join(f"{short(f)} {v:.1%}" for f, v in rows["false_alarm_by_flight"].items())
        print(f"  {m}: false alarms on clean test flights {rows['false_alarm']:.1%} of frames ({by})")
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
    print(f"  right = share of alerted degraded frames that flag a truly affected sensor; delay = median time to flag "
          f"one; missed = runs (of {n_pairs}) where an affected sensor was never flagged")
    # Fairness check: is any method handicapped by the shared cut-off? Re-read each FINISHED map with every
    # candidate cut-off (readout only; the run itself used the chosen one) and average over the geometric
    # conditions (clean + range / pose problems, all severities).
    geo = [c for c in CONDITIONS if c == CLEAN or c[1] not in RGB_ONLY]
    print(f"\nFairness check: mean laser-scan IoU over clean + geometric conditions when each finished map is read "
          f"with another evidence cut-off (readout only; the runs used {setup.get('tau', 0.0)}):")
    print(f"{'method':<26}" + "".join(f"{'cut-off ' + str(t):>14}" for t in EVIDENCE_CHOICES))
    for m in METHODS:
        mine = [r for c in geo for r in match(runs, c, method=m)]
        print(f"{m:<26}" + "".join(f"{np.mean([r['scan_iou_readout'][t] for r in mine]):>14.3f}"
                                   for t in EVIDENCE_CHOICES))
    return det


# ---- figures -------------------------------------------------------------------------------------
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
    fig.suptitle("Real EuRoC MAV flights (hexacopter; V1_02, V1_03, V2_02, V2_03), open loop: map quality against "
                 "severity. Rows 1-2: paper severities; row 3: scale-matched.\nDot = mean of 20 paired runs (4 flights x "
                 "5 replicates), bar = 1 std; dotted = clean, equal weight. IoU is against the room's laser scan.",
                 fontsize=11)
    fig.savefig(path, dpi=150)
    fig.savefig(str(path)[:-4] + ".pdf")  # vector copy for the paper
    plt.close(fig)


def figure_detection(det, path):
    groups = []
    for c in CONDITIONS[1:]:
        if affected_sensors(c[1]) and (c[0], c[1]) not in groups:
            groups.append((c[0], c[1]))
    fig, axes = plt.subplots(2, len(groups), figsize=(2.2 * len(groups) + 1, 6), layout="constrained", sharey=True)
    x = np.arange(len(LEVELS))
    for col, (s, d) in enumerate(groups):
        for row, (key, name) in enumerate([("f1", "F1"), ("auroc", "AUROC")]):
            ax = axes[row, col]
            for m, rows in det.items():
                ax.plot(x, [rows[(s, d, lv)][key] for lv in LEVELS], color=METHOD_COLORS[m], marker="o", ms=5, label=m)
            ax.set_xticks(x, ["mild", "mod.", "sev."], fontsize=8)
            ax.set_ylim(0, 1.03)
            if row == 0:
                ax.set_title(d + ("\n(scaled)" if s == "scaled" else ""), loc="left", fontsize=9)
            if col == 0:
                ax.set_ylabel(name)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=3)
    fig.suptitle("Real EuRoC MAV flights: frame-level detection against severity (higher is better)", fontsize=12)
    fig.savefig(path, dpi=150)
    fig.savefig(str(path)[:-4] + ".pdf")  # vector copy for the paper
    plt.close(fig)


def figure_trust(runs, path):
    shown = [(("paper", "Range bias", "moderate"), "range"), (("scaled", "Range bias", "moderate"), "range"),
             (("paper", "Pose drift", "moderate"), "range"), (("paper", "Low light", "mild"), "rgb"), (CLEAN, "range")]
    fig, axes = plt.subplots(1, len(shown), figsize=(18, 3.8), layout="constrained", sharey=True)
    for ax, (cond, sensor) in zip(axes, shown):
        on = None
        for m in ("Adaptive trust", "Adaptive, no smoothing"):
            r = match(runs, cond, method=m, flight="V1_02_medium", rep=2 if cond != CLEAN else 0)[0]
            t = np.arange(len(r[f"trust_{sensor}"])) * STEP_S
            ax.plot(t, r[f"trust_{sensor}"], color=METHOD_COLORS[m], lw=1.2, label=m)
            on = r["switch_on"]
        if cond != CLEAN:
            ax.axvline(on * STEP_S, color=INK_2, lw=1, ls="--")
        ax.axhline(0.5, color=INK_2, lw=0.8, ls=":")
        ax.set_title(f"{label(cond)}: {sensor} trust", loc="left", fontsize=10)
        ax.set_xlabel("time in flight (s)")
        ax.set_ylim(-0.03, 1.03)
    axes[0].set_ylabel("trust (P healthy)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=2)
    fig.suptitle("EuRoC V1_02_medium: trust with and without temporal smoothing (dashed = switch-on, dotted = alert "
                 "level)", fontsize=12)
    fig.savefig(path, dpi=150)
    fig.savefig(str(path)[:-4] + ".pdf")  # vector copy for the paper
    plt.close(fig)


def write_csv(runs, path):
    keys = ["flight", "set", "degradation", "level", "method", "rep", "switch_on", "n_steps", "scan_iou",
            "scan_precision", "scan_recall", "scan_precision_10cm", "scan_recall_10cm", "phantom", "ref_iou", "color_err"]
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(keys)
        for r in runs:
            w.writerow([r[k] for k in keys])


def main():
    global WORKERS
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("--from-cache", action="store_true")
    parser.add_argument("--workers", type=int, default=os.cpu_count(),
                        help="parallel processes (fewer = less memory); an interrupted run resumes from its checkpoint")
    args = parser.parse_args()
    WORKERS = args.workers
    OUT_DIR.mkdir(exist_ok=True)
    cache = OUT_DIR / "euroc_eval.pkl"
    if args.from_cache:
        data = pickle.loads(cache.read_bytes())
    else:
        data = evaluate()
        cache.write_bytes(pickle.dumps(data))
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        det = report(data)
    print(buf.getvalue())
    (OUT_DIR / "euroc_eval_report.txt").write_text(buf.getvalue(), encoding="utf-8")
    write_csv(data["runs"], OUT_DIR / "euroc_eval_runs.csv")
    figure_sweep(data["runs"], OUT_DIR / "euroc_eval_sweep.png")
    figure_detection(det, OUT_DIR / "euroc_eval_detection.png")
    figure_trust(data["runs"], OUT_DIR / "euroc_eval_trust.png")
    for f in ("euroc_eval_report.txt", "euroc_eval_runs.csv", "euroc_eval_sweep.png", "euroc_eval_detection.png",
              "euroc_eval_trust.png"):
        print(f"saved experiments/outputs/{f}")


if __name__ == "__main__":
    main()
