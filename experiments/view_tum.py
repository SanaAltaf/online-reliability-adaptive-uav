"""
view_tum.py - look at a TUM RGB-D sequence to check that it loaded correctly.

Run from the repo root:
    python -m experiments.view_tum <path to extracted sequence>
    python -m experiments.view_tum <path> --stride 1 --n 4      # four consecutive frames
    python -m experiments.view_tum <path> --show                # also open the figures in windows

Saves to experiments/outputs/:
  real_tum_frames.png  For a few frames: the RGB image; the depth image (light = near, dark = far,
                       orange = no depth reading); and the RGB image with the depth image's edges
                       drawn on top in magenta. If RGB and depth are registered, the edges sit on object
                       outlines in the photo.
  real_tum_path.png    The ground-truth camera path: 3-D view with viewing directions, top-down
                       view, and x / y / z against time. Dots mark the frames shown in the first figure.

What "looks right" for freiburg1_xyz: a desk with a keyboard, monitor and papers; depth of about
0.7-3 m; a path that moves back and forth along each axis inside a box well under 1 m across,
with the camera always pointing toward the desk.
"""

import argparse

import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import binary_dilation
from matplotlib.colors import LinearSegmentedColormap

from experiments.run_phase1 import OUT_DIR
from realdata.tum_rgbd import TumSequence

# Reference palette (dataviz skill): sequential blue ramp for magnitude, slot-2 orange for "missing".
BLUE_RAMP = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
SERIES_1, SERIES_2 = "#2a78d6", "#eb6834"
INK, INK_2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
DEPTH_CMAP = LinearSegmentedColormap.from_list("depth_blue", BLUE_RAMP)
DEPTH_CMAP.set_bad(SERIES_2)


def _style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK_2)
    ax.tick_params(colors=INK_2, labelsize=8)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def depth_edges(depth, jump=0.10):
    """Pixels where depth jumps by more than `jump` metres to a neighbour (object outlines)."""
    d = np.nan_to_num(depth, nan=0.0)
    e = np.zeros(depth.shape, bool)
    e[:, 1:] |= np.abs(np.diff(d, axis=1)) > jump
    e[1:, :] |= np.abs(np.diff(d, axis=0)) > jump
    return e & np.isfinite(depth)


def plot_frames(seq, indices, path):
    frames = [seq[i] for i in indices]
    t0 = seq.timestamps[0]
    fig, axes = plt.subplots(3, len(frames), figsize=(3.4 * len(frames), 8.0), squeeze=False)
    vmin, vmax = 0.5, 3.5
    for col, f in enumerate(frames):
        valid = np.isfinite(f.depth)
        axes[0, col].imshow(f.rgb)
        axes[0, col].set_title(f"frame {f.index}  (t = {f.timestamp - t0:.2f} s)", fontsize=9, color=INK)
        im = axes[1, col].imshow(f.depth, cmap=DEPTH_CMAP, vmin=vmin, vmax=vmax, interpolation="nearest")
        axes[1, col].set_title(f"depth: median {np.nanmedian(f.depth):.2f} m, {valid.mean():.0%} valid",
                               fontsize=9, color=INK)
        overlay = f.rgb.copy()
        edges = binary_dilation(depth_edges(f.depth))  # 3 px wide so the outline is visible at print size
        overlay[edges] = (255, 0, 255)                  # magenta: contrasts with both white desk and black monitor
        axes[2, col].imshow(overlay)
        axes[2, col].set_title(f"depth edges on RGB (RGB-depth gap {1000 * abs(f.timestamp - f.depth_timestamp):.0f} ms)",
                               fontsize=8, color=INK)
        for ax in axes[:, col]:
            ax.set_xticks([])
            ax.set_yticks([])
    for row, label in enumerate(("RGB", "Depth", "Registration")):
        axes[row, 0].set_ylabel(label, fontsize=10, color=INK)
    cbar = fig.colorbar(im, ax=axes[1, :].tolist(), fraction=0.025, pad=0.01)
    cbar.set_label("depth (m); orange = no reading", fontsize=8, color=INK_2)
    cbar.ax.tick_params(labelsize=8, colors=INK_2)
    fig.suptitle(f"{seq.root.name}: first frames as loaded (RGB, depth in metres, alignment check)",
                 fontsize=11, color=INK)
    fig.savefig(path, dpi=130, bbox_inches="tight")
    return fig


def plot_path(seq, marked, path):
    poses = seq.poses
    pos, t = poses[:, :3, 3], seq.timestamps - seq.timestamps[0]
    view = poses[:, :3, 2]  # camera z axis (optical axis) in world coordinates
    fig = plt.figure(figsize=(13, 7.5))
    grid = fig.add_gridspec(3, 3, width_ratios=[1.35, 1.0, 1.25], hspace=0.45, wspace=0.35)

    ax3d = fig.add_subplot(grid[:, 0], projection="3d")
    ax3d.plot(*pos.T, color=SERIES_1, linewidth=1.5)
    step = max(len(pos) // 25, 1)
    ax3d.quiver(*pos[::step].T, *(0.12 * view[::step]).T, color=INK_2, linewidth=0.7, arrow_length_ratio=0.25)
    ax3d.scatter(*pos[marked].T, s=36, color=SERIES_1, edgecolor="white", linewidth=1.5, depthshade=False)
    ax3d.text(*pos[0], "  start", fontsize=8, color=INK)
    ax3d.text(*pos[-1], "  end", fontsize=8, color=INK)
    ax3d.set_xlabel("x (m)", fontsize=8)
    ax3d.set_ylabel("y (m)", fontsize=8)
    ax3d.set_zlabel("z (m)", fontsize=8)
    ax3d.tick_params(labelsize=7, colors=INK_2)
    span = np.ptp(pos, axis=0).max() / 2 + 0.1  # equal scale on all axes, so shapes are not distorted
    for setter, c in zip((ax3d.set_xlim, ax3d.set_ylim, ax3d.set_zlim), pos.mean(axis=0)):
        setter(c - span, c + span)
    ax3d.set_title("3-D path (grey arrows = viewing direction)", fontsize=9, color=INK)

    ax_top = fig.add_subplot(grid[:, 1])
    ax_top.plot(pos[:, 0], pos[:, 1], color=SERIES_1, linewidth=1.5)
    ax_top.scatter(*pos[marked, :2].T, s=36, color=SERIES_1, edgecolor="white", linewidth=1.5, zorder=3)
    ax_top.annotate("start", pos[0, :2], xytext=(6, -10), textcoords="offset points", fontsize=8, color=INK)
    ax_top.set_aspect("equal", adjustable="datalim")
    ax_top.set_xlabel("x (m)", fontsize=8, color=INK_2)
    ax_top.set_ylabel("y (m)", fontsize=8, color=INK_2)
    ax_top.set_title("Top-down view (x-y)", fontsize=9, color=INK)
    _style(ax_top)

    for row, (axis, name) in enumerate(zip(range(3), "xyz")):
        ax = fig.add_subplot(grid[row, 2])
        ax.plot(t, pos[:, axis], color=SERIES_1, linewidth=1.5)
        ax.scatter(t[marked], pos[marked, axis], s=30, color=SERIES_1, edgecolor="white", linewidth=1.5, zorder=3)
        ax.set_ylabel(f"{name} (m)", fontsize=8, color=INK_2)
        _style(ax)
        if row == 0:
            ax.set_title("Position against time", fontsize=9, color=INK)
        if row == 2:
            ax.set_xlabel("time since first frame (s)", fontsize=8, color=INK_2)

    length = np.linalg.norm(np.diff(pos, axis=0), axis=1).sum()
    fig.suptitle(f"{seq.root.name}: ground-truth camera path ({len(pos)} frames, {t[-1]:.1f} s, "
                 f"{length:.2f} m travelled); dots = frames in real_tum_frames.png", fontsize=11, color=INK)
    fig.savefig(path, dpi=130, bbox_inches="tight")
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("sequence", help="path to the extracted TUM sequence folder")
    parser.add_argument("--n", type=int, default=4, help="number of frames to show (default 4)")
    parser.add_argument("--stride", type=int, default=10, help="frames between shown frames (default 10)")
    parser.add_argument("--show", action="store_true", help="also open the figures in windows")
    args = parser.parse_args()

    seq = TumSequence(args.sequence)
    print(seq.summary())
    indices = list(range(0, args.n * args.stride, args.stride))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    plot_frames(seq, indices, OUT_DIR / "real_tum_frames.png")
    plot_path(seq, indices, OUT_DIR / "real_tum_path.png")
    print(f"Saved {OUT_DIR / 'real_tum_frames.png'} and {OUT_DIR / 'real_tum_path.png'}")
    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
