"""
run_euroc_replay.py - replay a real EuRoC MAV flight through the unchanged pipeline (the TUM Task 5 check).

Run from the repo root:
    python -m experiments.run_euroc_replay                     # test flight V1_02_medium, calibration V1_01_easy
    python -m experiments.run_euroc_replay --test V2_02_medium --calib V2_01_easy

Open loop only: the recorded flight path is replayed; nothing here involves the planner.

What it does
  1. Converts both flights to pipeline frames (32 x 24 range from stereo depth, 96 x 72 grayscale-as-RGB),
     every STRIDE-th frame (5 Hz), cached as .npz under data/euroc/cache/.
  2. Builds the REFERENCE MAP of the test flight from ALL its clean frames (20 Hz, ground-truth pose,
     equal weight), and the LASER-SCAN TRUTH: scanned surface voxels inside the space that clean
     replay observed (realdata.euroc.scan_truth).
  3. Scores the reference map itself against the scan: the best this stereo mapper can do here.
  4. Replays the 5 Hz test flight CLEAN (equal weight) and with the paper's MODERATE range bias
     (0.75 m) switched on halfway, with equal weight and with adaptive trust. Calibration comes from
     the clean replay of the OTHER flight (--calib), so this is already a held-out check.
  Scores every run by reference-map IoU and by laser-scan IoU.

Saves experiments/outputs/real_euroc_replay_check.png.
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import binary_dilation

from experiments.run_phase1 import OUT_DIR
from experiments.view_tum import DEPTH_CMAP, INK, INK_2, SERIES_1, SERIES_2, _style
from models.calibration import Calibration
from models.color_map import block_average
from models.expected_observation import predict_ranges
from models.fusion import AdaptiveTrust, EqualWeight
from models.metrics import map_metrics
from models.occupancy_grid import OccupancyGrid
from realdata.euroc import EurocSequence, load_room_cloud, scan_truth
from realdata.replay import RgbdCamera, grid_for_frames, prepare_tum, run_replay
from simulator.degradations import DegradationConfig

DATA = Path(__file__).resolve().parents[3] / "data" / "euroc"
STRIDE, VOXEL, MAX_RANGE, WARMUP = 4, 0.10, 6.0, 10
LARGE_RESIDUAL = 2 * VOXEL
FEATURES = ["comparable_fraction", "median_abs_residual", "mean_signed_residual", "large_residual_fraction",
            "missing_fraction", "color_residual", "blur_metric"]


def frames_for(name, stride):
    seq = EurocSequence(DATA / name)
    camera = RgbdCamera(seq.K, image_size=seq.stereo.size)
    cache = DATA / "cache" / f"{name}_32x24_s{stride}.npz"
    return seq, camera, prepare_tum(seq, camera, stride, cache)


def tolerant(grid, truth, tol=1):
    """Precision / recall when a voxel within `tol` voxels of the other set counts as a match."""
    believed = grid.probability() > 0.5
    near_truth = binary_dilation(truth, iterations=tol)
    near_map = binary_dilation(believed, iterations=tol)
    return (float((believed & near_truth).sum() / max(believed.sum(), 1)),
            float((truth & near_map).sum() / max(truth.sum(), 1)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--test", default="V1_02_medium")
    parser.add_argument("--calib", default="V1_01_easy")
    parser.add_argument("--example", type=float, default=0.6, help="where in the flight the row-1 frame is (0-1)")
    args = parser.parse_args()

    seq, camera, frames = frames_for(args.test, STRIDE)
    _, _, full = frames_for(args.test, 1)
    _, calib_camera, calib_frames = frames_for(args.calib, STRIDE)
    print(seq.summary())
    print(f"{len(frames)} replay steps at {20 / STRIDE:.0f} Hz; reference map from {len(full)} frames")

    template = grid_for_frames(full, camera, VOXEL, MAX_RANGE)
    new_grid = lambda: OccupancyGrid(template.shape, VOXEL, origin=template.origin)
    kw = dict(camera=camera, max_range=MAX_RANGE, large_residual=LARGE_RESIDUAL)

    reference = run_replay(full, new_grid(), camera, MAX_RANGE, predict=False)
    ref_truth = reference.grid.probability() > 0.5
    cloud = load_room_cloud(DATA / args.test)
    truth = scan_truth(cloud, new_grid(), reference.grid.observed)
    m = map_metrics(reference.grid, truth)
    p1, r1 = tolerant(reference.grid, truth)
    print(f"Grid {template.shape} at {VOXEL} m. Laser-scan truth: {truth.sum()} surface voxels inside the observed space")
    print(f"Reference map (all clean frames) vs laser scan: IoU {m['occupied_iou']:.3f}, precision {m['precision']:.3f}, "
          f"recall {m['recall']:.3f}; within one voxel: precision {p1:.3f}, recall {r1:.3f}")

    n, on = len(frames), len(frames) // 2
    bias = DegradationConfig(range_bias=0.75, start_step=on)
    calib_kw = dict(camera=calib_camera, max_range=MAX_RANGE, large_residual=LARGE_RESIDUAL)
    calib_template = grid_for_frames(calib_frames, calib_camera, VOXEL, MAX_RANGE)
    calib_run = run_replay(calib_frames, calib_template, policy=EqualWeight(), **calib_kw)
    calibration = Calibration.fit(calib_run.features[WARMUP:])

    runs = {"clean, equal weight": run_replay(frames, new_grid(), policy=EqualWeight(), **kw),
            "clean, adaptive": run_replay(frames, new_grid(), policy=AdaptiveTrust(calibration), **kw),
            "range bias, equal weight": run_replay(frames, new_grid(), policy=EqualWeight(), degradation=bias, **kw),
            "range bias, adaptive": run_replay(frames, new_grid(), policy=AdaptiveTrust(calibration),
                                               degradation=bias, **kw)}

    print(f"\nResidual features (median over steps {WARMUP}-{on - 1} | {on}-{n - 1}); calibration from {args.calib}:")
    print(f"  {'feature':<24} {'clean, 1st half':>16} {'clean, 2nd half':>16} {'bias, 2nd half':>16} {'calib centre':>13}")
    for name in FEATURES:
        c = np.array([f[name] for f in runs["clean, equal weight"].features], float)
        b = np.array([f[name] for f in runs["range bias, equal weight"].features], float)
        print(f"  {name:<24} {np.nanmedian(c[WARMUP:on]):16.3f} {np.nanmedian(c[on:]):16.3f} "
              f"{np.nanmedian(b[on:]):16.3f} {calibration.centre[name]:13.3f}")

    print("\nMap quality after the last step:")
    print(f"  {'run':<26} {'ref-map IoU':>12} {'scan IoU':>9} {'scan prec.':>11} {'scan recall':>12} {'phantom':>8}")
    for label, r in runs.items():
        mr, ms = map_metrics(r.grid, ref_truth), map_metrics(r.grid, truth)
        print(f"  {label:<26} {mr['occupied_iou']:12.3f} {ms['occupied_iou']:9.3f} {ms['precision']:11.3f} "
              f"{ms['recall']:12.3f} {ms['false_occupied']:8d}")

    for label in ("clean, adaptive", "range bias, adaptive"):
        w = runs[label].weights
        tr, tg = np.array([x["trust_range"] for x in w]), np.array([x["trust_rgb"] for x in w])
        flagged = np.mean((tr[WARMUP:on] < 0.5) | (tg[WARMUP:on] < 0.5))
        line = (f"  {label}: range trust median {np.median(tr[WARMUP:on]):.2f} before / {np.median(tr[on:]):.2f} "
                f"after step {on}; brightness trust {np.median(tg[WARMUP:on]):.2f} / {np.median(tg[on:]):.2f}; "
                f"pre-switch frames flagged {flagged:.0%}")
        if "bias" in label:
            line += f"; first range trust < 0.5 at +{int(np.argmax(tr[on:] < 0.5))} steps"
        print(line)

    # ---- figure ----
    fig = plt.figure(figsize=(15, 12))
    g = fig.add_gridspec(3, 4, height_ratios=[0.75, 0.9, 1.5], hspace=0.38, wspace=0.25)
    k = int(args.example * n)
    early = run_replay(frames[:k], new_grid(), **kw)
    f = frames[k]
    predicted, _ = predict_ranges(early.grid, f.T_world_cam[:3, 3], camera.ray_directions(f.T_world_cam), MAX_RANGE)
    predicted = predicted.reshape(f.ranges.shape)
    vmin, vmax = 0.5, 5.0
    for col, (img, title, cmap) in enumerate([
            (block_average(f.rgb, 3), "image (block-averaged to 32 x 24)", None),
            (f.ranges, "measured range from stereo (m)", DEPTH_CMAP),
            (predicted, f"predicted from map of steps 0-{k - 1}", DEPTH_CMAP)]):
        ax = fig.add_subplot(g[0, col])
        ax.imshow(img, cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest")
        ax.set_title(title, fontsize=9, color=INK)
        ax.set_xticks([])
        ax.set_yticks([])
    ax = fig.add_subplot(g[0, 3])
    resid = f.ranges - predicted
    cmap_div = plt.get_cmap("RdBu_r").copy()
    cmap_div.set_bad("#d9d8d4")
    rim = ax.imshow(resid, cmap=cmap_div, vmin=-0.5, vmax=0.5, interpolation="nearest")
    ok = np.isfinite(resid)
    ax.set_title(f"residual: median |r| {100 * np.median(np.abs(resid[ok])):.0f} cm, {ok.mean():.0%} comparable",
                 fontsize=9, color=INK)
    ax.set_xticks([])
    ax.set_yticks([])
    cb = fig.colorbar(rim, ax=ax, fraction=0.035, pad=0.02)
    cb.set_label("measured - predicted (m); grey = not comparable", fontsize=7, color=INK_2)
    cb.ax.tick_params(labelsize=7)

    t = np.arange(n) * STRIDE / 20.0
    for col, (name, label) in enumerate([("median_abs_residual", "median |residual| (m)"),
                                         ("mean_signed_residual", "mean signed residual (m)"),
                                         ("comparable_fraction", "comparable fraction"),
                                         ("color_residual", "brightness residual (0-1)")]):
        ax = fig.add_subplot(g[1, col])
        for key, color, lab in (("clean, equal weight", SERIES_1, "clean"),
                                ("range bias, equal weight", SERIES_2, "range bias 0.75 m")):
            ax.plot(t, [x[name] for x in runs[key].features], color=color, linewidth=1.2, label=lab)
        ax.axvline(on * STRIDE / 20.0, color=INK_2, linewidth=0.8, linestyle="--")
        ax.set_title(label, fontsize=9, color=INK)
        ax.set_xlabel("time in flight (s)", fontsize=8, color=INK_2)
        _style(ax)
        if col == 0:
            ax.legend(fontsize=8, frameon=False, loc="upper left")

    # Row 3: horizontal slice 0.5-2.0 m above the floor (walls and furniture; floor and ceiling would fill
    # every column of a top-down projection). A cell counts if any voxel in the slice is occupied.
    path = np.array(runs["clean, equal weight"].true_path)
    extent = [template.origin[0], template.origin[0] + template.shape[0] * VOXEL,
              template.origin[1], template.origin[1] + template.shape[1] * VOXEL]
    z = template.origin[2] + (np.arange(template.shape[2]) + 0.5) * VOXEL
    band = (z > 0.5) & (z < 2.0)
    for col, key in enumerate(("clean, equal weight", "range bias, equal weight")):
        believed = (runs[key].grid.probability() > 0.5)[:, :, band].any(axis=2)
        scan = truth[:, :, band].any(axis=2)
        img = np.ones(believed.shape + (3,))
        img[scan & ~believed] = (0.72, 0.72, 0.70)           # scanned, not in the map (missed)
        img[believed & ~scan] = (0.92, 0.41, 0.20)           # in the map, not scanned (phantom)
        img[believed & scan] = (0.16, 0.47, 0.84)            # both
        ax = fig.add_subplot(g[2, 2 * col:2 * col + 2])
        ax.imshow(img.transpose(1, 0, 2), origin="lower", extent=extent, interpolation="nearest")
        ax.plot(path[:, 0], path[:, 1], color=INK, linewidth=0.8)
        ms = map_metrics(runs[key].grid, truth)
        ax.set_title(f"{key}: laser-scan IoU {ms['occupied_iou']:.3f}", fontsize=10, color=INK)
        ax.set_xlabel("x (m)", fontsize=8, color=INK_2)
        ax.set_ylabel("y (m)", fontsize=8, color=INK_2)
        ax.tick_params(labelsize=7, colors=INK_2)
    fig.text(0.5, 0.015, "Row 3: slice 0.5-2.0 m above the floor. Blue = map and laser scan agree; orange = map only "
             "(phantom); grey = scan only (missed); black line = flight path.", ha="center", fontsize=9, color=INK_2)
    fig.suptitle(f"EuRoC {args.test} (hexacopter) replayed through the unchanged pipeline (open loop, ground-truth "
                 f"pose, {20 / STRIDE:.0f} Hz, {VOXEL * 100:.0f} cm voxels)", fontsize=12, color=INK)
    out = OUT_DIR / "real_euroc_replay_check.png"
    fig.savefig(out, dpi=120, bbox_inches="tight")
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
