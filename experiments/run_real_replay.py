"""
run_real_replay.py - Task 5 check: replay a real TUM RGB-D sequence through the unchanged pipeline.

Run from the repo root:
    python -m experiments.run_real_replay <path to extracted TUM sequence>

Open loop only: the recorded camera path is replayed; nothing here involves the planner.

What it does
  1. Converts the sequence to pipeline frames (32 x 24 range, 96 x 72 RGB; cached as .npz next to
     the dataset) and sizes a 5 cm voxel grid to the scene.
  2. Replays it CLEAN with equal-weight fusion and ground-truth pose: the residual features show
     how well the map predicts real frames.
  3. Replays it with the paper's MODERATE range bias (0.75 m) switched on halfway, equal weight:
     the features should jump at the switch-on.
  4. Smoke test of the whole trust chain: calibration fitted on clean frames of THIS sequence (so
     not a valid evaluation, only a plumbing check), then Adaptive trust on the range-bias replay.

Saves experiments/outputs/real_replay_check.png:
  row 1  one clean frame: RGB, measured range, range predicted from the map, residual
  row 2  residual features over time, clean vs. range bias
  row 3  the clean map: believed-occupied voxels in their stored colour (two views)
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from experiments.run_phase1 import OUT_DIR
from experiments.view_tum import DEPTH_CMAP, INK, INK_2, SERIES_1, SERIES_2, _style
from models.calibration import Calibration
from models.color_map import block_average
from models.expected_observation import predict_ranges
from models.fusion import AdaptiveTrust, EqualWeight
from realdata.replay import RgbdCamera, grid_for_frames, prepare_tum, run_replay
from realdata.tum_rgbd import TumSequence
from simulator.degradations import DegradationConfig

VOXEL, MAX_RANGE, WARMUP = 0.05, 4.0, 30


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("sequence")
    parser.add_argument("--example", type=int, default=400, help="frame shown in row 1")
    args = parser.parse_args()

    seq = TumSequence(args.sequence)
    camera = RgbdCamera(seq.K)
    cache = Path(args.sequence).parent / "cache" / f"{Path(args.sequence).name}_32x24.npz"
    frames = prepare_tum(seq, camera, cache=cache)
    n, switch_on = len(frames), len(frames) // 2
    make_grid = lambda: grid_for_frames(frames, camera, VOXEL, MAX_RANGE)
    kw = dict(camera=camera, max_range=MAX_RANGE, large_residual=2 * VOXEL)
    print(f"{seq.summary()}\nGrid {make_grid().shape} at {VOXEL} m, max range {MAX_RANGE} m, {n} frames")

    clean = run_replay(frames, make_grid(), policy=EqualWeight(), **kw)
    bias = run_replay(frames, make_grid(), policy=EqualWeight(),
                      degradation=DegradationConfig(range_bias=0.75, start_step=switch_on), **kw)

    names = ["comparable_fraction", "median_abs_residual", "mean_signed_residual", "large_residual_fraction",
             "missing_fraction", "color_residual", "blur_metric"]
    print(f"\nResidual features (median over frames {WARMUP}-{switch_on - 1} | {switch_on}-{n - 1}):")
    print(f"  {'feature':<24} {'clean, 1st half':>16} {'clean, 2nd half':>16} {'bias, 2nd half':>16}")
    for name in names:
        c = np.array([f[name] for f in clean.features], float)
        b = np.array([f[name] for f in bias.features], float)
        print(f"  {name:<24} {np.nanmedian(c[WARMUP:switch_on]):16.3f} {np.nanmedian(c[switch_on:]):16.3f} "
              f"{np.nanmedian(b[switch_on:]):16.3f}")

    # 4. Smoke test of the trust chain (in-sample calibration: NOT an evaluation).
    calib = Calibration.fit(clean.features[WARMUP:switch_on])
    adaptive = run_replay(frames, make_grid(), policy=AdaptiveTrust(calib),
                          degradation=DegradationConfig(range_bias=0.75, start_step=switch_on), **kw)
    tr = np.array([w["trust_range"] for w in adaptive.weights])
    tc = np.array([w["trust_rgb"] for w in adaptive.weights])
    print(f"\nSmoke test (calibrated on this sequence's clean first half; plumbing check only):")
    print(f"  range trust: before switch-on median {np.median(tr[WARMUP:switch_on]):.2f}, "
          f"after {np.median(tr[switch_on:]):.2f}; first frame < 0.5 after switch-on: "
          f"+{int(np.argmax(tr[switch_on:] < 0.5))} frames")
    print(f"  RGB trust (unaffected by range bias): before {np.median(tc[WARMUP:switch_on]):.2f}, "
          f"after {np.median(tc[switch_on:]):.2f}")

    # ---- figure ----
    fig = plt.figure(figsize=(14, 12))
    g = fig.add_gridspec(3, 4, height_ratios=[1, 0.9, 1.3], hspace=0.38, wspace=0.25)

    # Row 1: predicted vs measured for one frame, using the clean map built from all EARLIER frames.
    k = args.example
    early = run_replay(frames[:k], make_grid(), **kw)
    f = frames[k]
    dirs = camera.ray_directions(f.T_world_cam)
    predicted, _ = predict_ranges(early.grid, f.T_world_cam[:3, 3], dirs, MAX_RANGE)
    predicted = predicted.reshape(f.ranges.shape)
    vmin, vmax = 0.5, 2.5
    panels = [(block_average(f.rgb, 3), "RGB (block-averaged to 32 x 24)", None),
              (f.ranges, "measured range (m)", DEPTH_CMAP), (predicted, f"predicted from map of frames 0-{k - 1}", DEPTH_CMAP)]
    for col, (img, title, cmap) in enumerate(panels):
        ax = fig.add_subplot(g[0, col])
        im = ax.imshow(img, cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest")
        ax.set_title(title, fontsize=9, color=INK)
        ax.set_xticks([])
        ax.set_yticks([])
    ax = fig.add_subplot(g[0, 3])
    resid = f.ranges - predicted
    lim = 0.2
    cmap_div = plt.get_cmap("RdBu_r").copy()
    cmap_div.set_bad("#d9d8d4")
    rim = ax.imshow(resid, cmap=cmap_div, vmin=-lim, vmax=lim, interpolation="nearest")
    ok = np.isfinite(resid)
    ax.set_title(f"residual, median |r| {100 * np.median(np.abs(resid[ok])):.1f} cm ({ok.mean():.0%} comparable)",
                 fontsize=9, color=INK)
    ax.set_xticks([])
    ax.set_yticks([])
    cb = fig.colorbar(rim, ax=ax, fraction=0.035, pad=0.02)
    cb.set_label("measured - predicted (m); grey = not comparable", fontsize=7, color=INK_2)
    cb.ax.tick_params(labelsize=7)

    # Row 2: features over time.
    steps = np.arange(n)
    for col, (name, label) in enumerate([("median_abs_residual", "median |residual| (m)"),
                                         ("mean_signed_residual", "mean signed residual (m)"),
                                         ("comparable_fraction", "comparable fraction"),
                                         ("color_residual", "colour residual (0-1)")]):
        ax = fig.add_subplot(g[1, col])
        for res, color, lab in ((clean, SERIES_1, "clean"), (bias, SERIES_2, "range bias 0.75 m")):
            ax.plot(steps, [ft[name] for ft in res.features], color=color, linewidth=1.2, label=lab)
        ax.axvline(switch_on, color=INK_2, linewidth=0.8, linestyle="--")
        ax.set_title(label, fontsize=9, color=INK)
        ax.set_xlabel("frame", fontsize=8, color=INK_2)
        _style(ax)
        if col == 0:
            ax.legend(fontsize=8, frameon=False, loc="upper left")
            ax.annotate("bias on", (switch_on, ax.get_ylim()[1]), xytext=(4, -12), textcoords="offset points",
                        fontsize=7, color=INK_2)

    # Row 3: the clean map, each believed-occupied voxel drawn in its stored colour.
    occ = np.argwhere(clean.grid.log_odds > 0)
    counts = clean.colors.count[tuple(occ.T)]
    cols = np.where(counts[:, None] > 0, clean.colors.color_sum[tuple(occ.T)] / np.maximum(counts, 1e-9)[:, None], 0.6)
    centres = clean.grid.origin + (occ + 0.5) * VOXEL
    path = np.array(clean.true_path)
    for col, (elev, azim, title) in enumerate([(35, -150, "clean map, oblique view"), (88, -90, "clean map, top-down")]):
        ax = fig.add_subplot(g[2, 2 * col:2 * col + 2], projection="3d")
        ax.scatter(*centres.T, c=np.clip(cols, 0, 1), s=3, marker="s", depthshade=False, linewidths=0)
        ax.plot(*path.T, color=SERIES_1, linewidth=1.2)
        ax.view_init(elev=elev, azim=azim)
        span = np.ptp(centres, axis=0).max() / 2
        for setter, c in zip((ax.set_xlim, ax.set_ylim, ax.set_zlim), centres.mean(axis=0)):
            setter(c - span, c + span)
        ax.set_title(f"{title}: {len(occ)} occupied voxels (5 cm); blue line = camera path", fontsize=9, color=INK)
        ax.tick_params(labelsize=7, colors=INK_2)
        if elev > 80:
            ax.set_zticks([])  # z points at the viewer in the top-down view; its labels only overlap
        ax.set_xlabel("x (m)", fontsize=8, color=INK_2)
        ax.set_ylabel("y (m)", fontsize=8, color=INK_2)

    fig.suptitle(f"{seq.root.name} replayed through the unchanged pipeline (open loop, ground-truth pose)",
                 fontsize=12, color=INK)
    out = OUT_DIR / "real_replay_check.png"
    fig.savefig(out, dpi=120, bbox_inches="tight")
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
