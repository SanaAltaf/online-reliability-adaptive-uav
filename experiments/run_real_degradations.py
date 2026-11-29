"""
run_real_degradations.py - Task 6: apply the paper's 8 degradations x 3 severities to REAL frames.

Run from the repo root:
    python -m experiments.run_real_degradations <seq> [<seq> ...] [--stride 5]
The first sequence is used for the figure; every sequence goes into the table.

The degradation code is the unchanged simulator.degradations.Degrader, and the settings are the
paper's Table I, imported from experiments.run_phase5 (SEVERITIES / condition_config), so the
numbers cannot drift apart. As in the paper, a degradation switches on halfway through the replay
(the paper: step 48 of 96) and stays on.

This script does not build maps. It checks, frame by frame, that each degradation does what it
says on real data, and measures what each severity MEANS PHYSICALLY here compared with the
simulator, because the same setting can be mild in one world and severe in another:
  * range bias is measured against the typical distance to the scene,
  * pose drift as the position error accumulated by the end of the run,
  * time offset as how far (cm) and how much (deg) the camera moved between the frame whose data
    is delivered and the pose it is labelled with (the misregistration it causes).

Saves:
  experiments/outputs/real_degradations.png   one example per degradation and severity
  experiments/outputs/real_degradations.csv   the measured effect of every condition, per sequence
"""

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from experiments.run_phase1 import OUT_DIR
from experiments.run_phase5 import DEGRADATIONS, LEVELS, N_STEPS, SEVERITIES, condition_config
from experiments.view_tum import DEPTH_CMAP, INK, INK_2, SERIES_1, SERIES_2, _style
from models.residuals import blur_metric
from planner.baselines import fixed_orbit, random_trajectory
from realdata.replay import RgbdCamera, prepare_tum
from realdata.tum_rgbd import TumSequence
from simulator.degradations import Degrader
from simulator.scene import Scene
from simulator.sensors import Pose, RangeCamera, RgbCamera


def rotation_angle_deg(Ra, Rb):
    c = (np.trace(Ra.T @ Rb) - 1) / 2
    return float(np.degrees(np.arccos(np.clip(c, -1, 1))))


def apply(frames, degradation, level, seed=0):
    """Run the Degrader over the frames. Returns (switch-on step, list of delivered Frames or None)."""
    on = len(frames) // 2
    d = Degrader(condition_config(degradation, level, on), seed=seed)
    return on, [d.process(s, Pose(*f.T_world_cam[:3, 3]), f.ranges, f.rgb) for s, f in enumerate(frames)]


def measure(frames, degradation, level, poses=None):
    """Measured effect of one condition on post-switch-on frames (dict of numbers)."""
    on, out = apply(frames, degradation, level)
    post = range(on, len(frames))
    got = [(s, out[s]) for s in post if out[s] is not None]
    k = SEVERITIES[degradation][LEVELS.index(level)].get("time_offset_steps", 0) if degradation != "Clean" else 0
    m = {"dropped": 1 - len(got) / len(post)}
    m["missing"] = float(np.mean([np.isnan(o.ranges).mean() for _, o in got]))
    m["blur_metric"] = float(np.nanmean([blur_metric(o.rgb) for _, o in got]))
    m["brightness"] = float(np.mean([o.rgb.mean() for _, o in got]))
    m["clipped_white"] = float(np.mean([(o.rgb >= 0.999).all(axis=2).mean() for _, o in got]))
    src = [frames[s - k] for s, _ in got]  # the frame whose data was delivered
    diffs = np.concatenate([(o.ranges - f.ranges).ravel() for (_, o), f in zip(got, src)])
    m["range_change"] = float(np.nanmedian(diffs))
    # Sanity: with a time offset the data delivered at step s is exactly frame s-k's data.
    if degradation == "Time offset":
        assert all(np.array_equal(o.ranges, f.ranges, equal_nan=True) and np.array_equal(o.rgb, f.rgb)
                   for (_, o), f in zip(got, src))
    err = [np.linalg.norm(o.reported_pose.position - frames[s].T_world_cam[:3, 3]) for s, o in got]
    m["pose_err_end"] = float(err[-1]) if err else np.nan
    m["pose_err_mean"] = float(np.mean(err)) if err else np.nan
    T = [f.T_world_cam for f in frames]
    m["offset_shift_cm"] = float(np.mean([100 * np.linalg.norm(T[s][:3, 3] - T[s - k][:3, 3]) for s in post])) if k else 0.0
    m["offset_rot_deg"] = float(np.mean([rotation_angle_deg(T[s][:3, :3], T[s - k][:3, :3]) for s in post])) if k else 0.0
    return m


def sim_reference():
    """The same physical quantities in the simulator, for the paper's held-out flights."""
    scene, cam = Scene(), RangeCamera()
    flights = [fixed_orbit(scene, n_steps=N_STEPS, laps=2)] + [random_trajectory(scene, n_steps=N_STEPS, seed=s)
                                                                for s in (101, 102, 103)]
    ranges = np.concatenate([cam.capture(scene, p).ravel() for poses in flights for p in poses[::4]])
    step_move = np.mean([np.linalg.norm(b.position - a.position) for poses in flights
                         for a, b in zip(poses[:-1], poses[1:])])
    step_turn = np.mean([abs((b.yaw - a.yaw + np.pi) % (2 * np.pi) - np.pi) for poses in flights
                         for a, b in zip(poses[:-1], poses[1:])])
    return {"median_range": float(np.median(ranges[np.isfinite(ranges)])), "steps_after_on": N_STEPS // 2,
            "step_move": float(step_move), "step_turn_deg": float(np.degrees(step_turn)),
            "scene_extent": 20.0}


def scale_table(sequences, sim):
    print("\nWhat the SAME severity means physically (moderate in brackets [mild / moderate / severe]):")
    rows = [("simulator (paper)", sim)]
    for name, frames in sequences.items():
        r = np.concatenate([f.ranges.ravel() for f in frames])
        p = np.array([f.T_world_cam[:3, 3] for f in frames])
        R = [f.T_world_cam[:3, :3] for f in frames]
        rows.append((name, {"median_range": float(np.nanmedian(r)), "steps_after_on": len(frames) - len(frames) // 2,
                            "step_move": float(np.mean(np.linalg.norm(np.diff(p, axis=0), axis=1))),
                            "step_turn_deg": float(np.mean([rotation_angle_deg(a, b) for a, b in zip(R[:-1], R[1:])])),
                            "scene_extent": float(np.nanpercentile(r, 95))}))
    bias = [s["range_bias"] for s in SEVERITIES["Range bias"]]
    drift = [s["pose_drift_std"] for s in SEVERITIES["Pose drift"]]
    offs = [s["time_offset_steps"] for s in SEVERITIES["Time offset"]]
    print(f"  {'':<28}{'median range':>13}{'move/step':>11}{'turn/step':>10}{'steps on':>9}  "
          f"{'range bias / median range':>27}  {'expected drift at end':>23}  {'time-offset shift':>22}")
    for name, s in rows:
        b = " / ".join(f"{100 * v / s['median_range']:.0f}%" for v in bias)
        # 3-D random walk: expected norm after n steps of per-axis std sigma is about sigma * sqrt(3 n)
        dr = " / ".join(f"{v * np.sqrt(3 * s['steps_after_on']):.2f}" for v in drift)
        sh = " / ".join(f"{100 * v * s['step_move']:.0f}" for v in offs)
        print(f"  {name:<28}{s['median_range']:11.2f} m{100 * s['step_move']:8.1f} cm{s['step_turn_deg']:8.1f} deg"
              f"{s['steps_after_on']:9d}  {b:>27}  {dr + ' m':>23}  {sh + ' cm':>22}")


def plot(frames, name, path, range_vmax=3.0, shift_max=45):
    on = len(frames) // 2
    ex = min(on + 20, len(frames) - 1)
    cols = ["Clean"] + list(LEVELS)
    fig, axes = plt.subplots(len(DEGRADATIONS), 4, figsize=(13, 2.6 * len(DEGRADATIONS)))
    for row, deg in enumerate(DEGRADATIONS):
        for col, level in enumerate(cols):
            ax = axes[row, col]
            on, out = apply(frames, "Clean" if level == "Clean" else deg, level)
            setting = "" if level == "Clean" else ", ".join(f"{k.replace('_', ' ')} {v}" for k, v in
                                                           SEVERITIES[deg][LEVELS.index(level)].items())
            title = f"{level}" + (f": {setting}" if setting else "")
            if deg in ("Blur", "Low light", "Overexposure"):
                o = out[ex]
                ax.imshow(np.clip(o.rgb, 0, 1), interpolation="nearest")
                title += f"\nblur metric {blur_metric(o.rgb):.2f}, mean {o.rgb.mean():.2f}"
                ax.set_xticks([]); ax.set_yticks([])
            elif deg in ("Range bias", "Sparse returns"):
                o = out[ex]
                ax.imshow(o.ranges, cmap=DEPTH_CMAP, vmin=0.5, vmax=range_vmax, interpolation="nearest")
                title += (f"\nmedian {np.nanmedian(o.ranges):.2f} m" if deg == "Range bias"
                          else f"\nmissing {np.isnan(o.ranges).mean():.0%} (clean {np.isnan(frames[ex].ranges).mean():.0%})")
                ax.set_xticks([]); ax.set_yticks([])
            elif deg == "Dropped frames":
                lost = np.array([o is None for o in out[on:]], float)
                ax.bar(np.arange(on, len(frames)), lost, width=1.0, color=SERIES_2)
                ax.set_ylim(0, 1.2); ax.set_yticks([])
                ax.set_xlabel("step", fontsize=7, color=INK_2)
                title += f"\n{lost.mean():.0%} of post-onset frames lost"
                _style(ax)
            elif deg == "Pose drift":
                true = np.array([f.T_world_cam[:3, 3] for f in frames])
                rep = np.array([o.reported_pose.position if o is not None else true[s] for s, o in enumerate(out)])
                ax.plot(rep[:, 0], rep[:, 1], color=SERIES_2, linewidth=1.2, label="reported")
                ax.plot(true[:, 0], true[:, 1], color=SERIES_1, linewidth=1.2, label="true", zorder=3)
                ax.set_aspect("equal", adjustable="datalim")
                title += f"\nerror at end {np.linalg.norm(rep[-1] - true[-1]):.2f} m"
                if col == 0:
                    ax.legend(fontsize=7, frameon=False)
                ax.tick_params(labelsize=6)
                _style(ax)
            else:  # time offset: misregistration between delivered data and its pose label
                k = 0 if level == "Clean" else SEVERITIES[deg][LEVELS.index(level)]["time_offset_steps"]
                T = [f.T_world_cam for f in frames]
                steps = np.arange(on, len(frames))
                shift = [100 * np.linalg.norm(T[s][:3, 3] - T[s - k][:3, 3]) for s in steps]
                ax.plot(steps, shift, color=SERIES_2, linewidth=1.2)
                ax.set_ylim(0, shift_max)
                ax.set_xlabel("step", fontsize=7, color=INK_2)
                if col == 0:
                    ax.set_ylabel("misregistration (cm)", fontsize=7, color=INK_2)
                title += f"\nmean shift {np.mean(shift):.1f} cm"
                ax.tick_params(labelsize=6)
                _style(ax)
            ax.set_title(title, fontsize=7.5, color=INK)
        axes[row, 0].annotate(deg, (-0.32, 0.5), xycoords="axes fraction", rotation=90, va="center",
                              fontsize=10, color=INK)
    fig.suptitle(f"{name}: the paper's degradations at its three severities, applied to real frames "
                 f"(example step {ex}; on from step {on})", fontsize=11, color=INK)
    fig.tight_layout(rect=(0.03, 0, 1, 0.98))
    fig.savefig(path, dpi=110)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("sequences", nargs="+")
    parser.add_argument("--stride", type=int, default=5)
    args = parser.parse_args()

    sequences = {}
    for p in args.sequences:
        seq = TumSequence(p)
        cache = Path(p).parent / "cache" / f"{Path(p).name}_32x24_s{args.stride}.npz"
        sequences[seq.root.name.replace("rgbd_dataset_", "")] = prepare_tum(seq, RgbdCamera(seq.K), args.stride, cache)
        print(f"{seq.summary()}\n  -> stride {args.stride}: {len(sequences[seq.root.name.replace('rgbd_dataset_', '')])} replay steps")

    scale_table(sequences, sim_reference())

    rows = []
    for name, frames in sequences.items():
        for deg, level in [("Clean", "-")] + [(d, lv) for d in DEGRADATIONS for lv in LEVELS]:
            rows.append({"sequence": name, "degradation": deg, "level": level, **measure(frames, deg, level)})
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUT_DIR / "real_degradations.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    first = next(iter(sequences))
    print(f"\nMeasured effect on {first}, post-onset frames (the quantity each degradation should change):")
    show = {"Clean": "missing", "Blur": "blur_metric", "Low light": "brightness", "Overexposure": "clipped_white",
            "Range bias": "range_change", "Sparse returns": "missing", "Dropped frames": "dropped",
            "Pose drift": "pose_err_end", "Time offset": "offset_shift_cm"}
    clean = next(r for r in rows if r["sequence"] == first and r["degradation"] == "Clean")
    for deg in DEGRADATIONS:
        key = show[deg]
        vals = [next(r for r in rows if r["sequence"] == first and r["degradation"] == deg and r["level"] == lv)[key]
                for lv in LEVELS]
        print(f"  {deg:<15} {key:<16} clean {clean[key]:7.3f} | " + " | ".join(f"{lv} {v:7.3f}" for lv, v in zip(LEVELS, vals)))
    plot(sequences[first], first, OUT_DIR / "real_degradations.png")
    print(f"\nSaved {OUT_DIR / 'real_degradations.png'} and {OUT_DIR / 'real_degradations.csv'}")


if __name__ == "__main__":
    main()
