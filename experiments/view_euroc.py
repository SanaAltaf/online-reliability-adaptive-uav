"""
view_euroc.py - look at an EuRoC MAV sequence to check that it loaded correctly.

Run from the repo root:
    python -m experiments.view_euroc <path to extracted sequence, e.g. data/euroc/V1_01_easy>
    python -m experiments.view_euroc <path> --n 4 --stride 400

Saves to experiments/outputs/:
  real_euroc_frames.png  For a few frames: the rectified left image (grayscale); the stereo depth
                         (light = near, dark = far, orange = no stereo match); and the LASER SCAN
                         projected into the image with the ground-truth pose, coloured by its depth.
                         If calibration, pose and scan agree, the scan's colours line up with the
                         objects in the photo and with the stereo depth above it.
  real_euroc_path.png    The ground-truth flight path inside the laser-scanned room (top-down and side
                         views) and x / y / z against time. Dots mark the frames in the first figure.
"""

import argparse

import matplotlib.pyplot as plt
import numpy as np

from experiments.run_phase1 import OUT_DIR
from experiments.view_tum import DEPTH_CMAP, INK, INK_2, SERIES_1, _style
from realdata.euroc import EurocSequence, load_room_cloud

SCAN_CMAP = DEPTH_CMAP.copy()
SCAN_CMAP.set_bad("#d9d8d4")  # grey: no scan point projects here (not the same as a missing stereo match)


def project_scan(cloud, T_world_cam, K, shape):
    """Depth image (NaN = no scan point) of the scan seen from the camera: nearest point per pixel."""
    R, t = T_world_cam[:3, :3], T_world_cam[:3, 3]
    pc = (cloud - t) @ R  # world -> camera
    pc = pc[(pc[:, 2] > 0.2) & (pc[:, 2] < 12)]
    u = np.round(K[0, 0] * pc[:, 0] / pc[:, 2] + K[0, 2]).astype(int)
    v = np.round(K[1, 1] * pc[:, 1] / pc[:, 2] + K[1, 2]).astype(int)
    out = np.full(shape, np.inf)
    for du in (-1, 0, 1):          # each point covers 3 x 3 pixels, so the sparse scan forms surfaces and
        for dv in (-1, 0, 1):      # far points do not show through the gaps between near ones
            uu, vv = u + du, v + dv
            ok = (uu >= 0) & (uu < shape[1]) & (vv >= 0) & (vv < shape[0])
            np.minimum.at(out, (vv[ok], uu[ok]), pc[ok, 2])  # z-buffer: keep the nearest point
    out[np.isinf(out)] = np.nan
    return out


def plot_frames(seq, cloud, indices, path):
    fig, axes = plt.subplots(3, len(indices), figsize=(3.6 * len(indices), 7.4), squeeze=False)
    vmin, vmax = 0.5, 6.0
    t0 = seq.timestamps[0]
    for col, i in enumerate(indices):
        f = seq[i]
        scan = project_scan(cloud, f.T_world_cam, f.K, f.depth.shape)
        both = np.isfinite(scan) & np.isfinite(f.depth)
        diff = np.abs(f.depth[both] - scan[both])
        axes[0, col].imshow(f.rgb)
        axes[0, col].set_title(f"frame {i}  (t = {f.timestamp - t0:.1f} s)", fontsize=9, color=INK)
        axes[1, col].imshow(f.depth, cmap=DEPTH_CMAP, vmin=vmin, vmax=vmax, interpolation="nearest")
        axes[1, col].set_title(f"stereo depth: {np.isfinite(f.depth).mean():.0%} valid, median "
                               f"{np.nanmedian(f.depth):.2f} m", fontsize=9, color=INK)
        axes[2, col].imshow(f.rgb, alpha=0.35)
        im = axes[2, col].imshow(scan, cmap=SCAN_CMAP, vmin=vmin, vmax=vmax, interpolation="nearest")
        axes[2, col].set_title(f"|stereo - scan|: median {100 * np.median(diff):.0f} cm", fontsize=9, color=INK)
        for ax in axes[:, col]:
            ax.set_xticks([])
            ax.set_yticks([])
    for row, label in enumerate(("Left image (rectified)", "Stereo depth", "Laser scan via GT pose")):
        axes[row, 0].set_ylabel(label, fontsize=10, color=INK)
    cbar = fig.colorbar(im, ax=axes[1:, :].ravel().tolist(), fraction=0.025, pad=0.01)
    cbar.set_label("depth (m); orange = no stereo match; grey = no scan point", fontsize=8, color=INK_2)
    cbar.ax.tick_params(labelsize=8, colors=INK_2)
    fig.suptitle(f"EuRoC {seq.root.name} (AscTec Firefly hexacopter): frames as loaded and alignment with the "
                 "room's laser scan", fontsize=11, color=INK)
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def plot_path(seq, cloud, marked, path):
    poses = seq.poses
    pos, t = poses[:, :3, 3], seq.timestamps - seq.timestamps[0]
    lo, hi = np.percentile(cloud, [0.5, 99.5], axis=0)
    room = cloud[np.all((cloud >= lo) & (cloud <= hi), axis=1)][::40]
    fig = plt.figure(figsize=(14, 6.5))
    g = fig.add_gridspec(3, 3, width_ratios=[1.2, 1.0, 1.2], hspace=0.45, wspace=0.3)
    for col, (a, b, name) in enumerate([(0, 1, "Top-down (x-y)"), (0, 2, "Side (x-z)")]):
        ax = fig.add_subplot(g[:, col])
        ax.scatter(room[:, a], room[:, b], s=0.2, color="#b9b8b4", linewidths=0, rasterized=True)
        ax.plot(pos[:, a], pos[:, b], color=SERIES_1, linewidth=1.2)
        ax.scatter(pos[marked, a], pos[marked, b], s=36, color=SERIES_1, edgecolor="white", linewidth=1.5, zorder=3)
        ax.annotate("start", pos[0, [a, b]], xytext=(6, -10), textcoords="offset points", fontsize=8, color=INK)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel(f"{'xyz'[a]} (m)", fontsize=8, color=INK_2)
        ax.set_ylabel(f"{'xyz'[b]} (m)", fontsize=8, color=INK_2)
        ax.set_title(f"{name}: flight path (blue) in the laser scan (grey)", fontsize=9, color=INK)
        _style(ax)
        ax.grid(False)
    for row in range(3):
        ax = fig.add_subplot(g[row, 2])
        ax.plot(t, pos[:, row], color=SERIES_1, linewidth=1.3)
        ax.scatter(t[marked], pos[marked, row], s=30, color=SERIES_1, edgecolor="white", linewidth=1.5, zorder=3)
        ax.set_ylabel(f"{'xyz'[row]} (m)", fontsize=8, color=INK_2)
        _style(ax)
        if row == 0:
            ax.set_title("Position against time", fontsize=9, color=INK)
        if row == 2:
            ax.set_xlabel("time since first frame (s)", fontsize=8, color=INK_2)
    length = np.linalg.norm(np.diff(pos, axis=0), axis=1).sum()
    speed = np.linalg.norm(np.diff(pos, axis=0), axis=1) / np.diff(t)
    fig.suptitle(f"EuRoC {seq.root.name}: ground-truth flight ({len(pos)} frames, {t[-1]:.0f} s, {length:.0f} m, "
                 f"median speed {np.median(speed):.2f} m/s, max {np.percentile(speed, 99):.2f} m/s)",
                 fontsize=11, color=INK)
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("sequence")
    parser.add_argument("--n", type=int, default=4)
    parser.add_argument("--stride", type=int, default=None, help="frames between shown frames (default: spread out)")
    args = parser.parse_args()
    seq = EurocSequence(args.sequence)
    print(seq.summary())
    cloud = load_room_cloud(args.sequence)
    if args.stride:
        indices = list(range(0, args.n * args.stride, args.stride))
    else:
        indices = list(np.linspace(0, len(seq) - 1, args.n + 2).astype(int)[1:-1])
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    plot_frames(seq, cloud, indices, OUT_DIR / "real_euroc_frames.png")
    plot_path(seq, cloud, indices, OUT_DIR / "real_euroc_path.png")
    print(f"Saved {OUT_DIR / 'real_euroc_frames.png'} and {OUT_DIR / 'real_euroc_path.png'}")


if __name__ == "__main__":
    main()
