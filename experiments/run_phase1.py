"""
run_phase1.py - the Phase 1 demonstration: watch the map fill in, then watch a degradation spoil it.

Run from the repo root:
    python -m experiments.run_phase1                       # default: pose drift
    python -m experiments.run_phase1 --degradation range_bias

It prints a results table and saves five figures to experiments/outputs/:
  fig1_map_filling_in.png   top-down slice of the map after 6, 12, 24, 48 steps,
                            clean sensors (top row) vs. a degradation switched on
                            at step 12 (bottom row)
  fig2_metrics_over_time.png coverage, occupied IoU and phantom voxels for every
                            degradation (fixed-orbit flight)
  fig3_final_maps_3d.png    3D view of the final map, clean vs. degraded
  fig4_baselines.png        fixed orbit vs. random flight: paths and map quality
  fig5_sensor_views.png     what the cameras see, clean vs. blurred / sparse

Everything is seeded, so running it twice gives identical numbers.
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw straight to image files; no window needed
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Patch, Rectangle

from experiments.mission import run_mission
from planner.baselines import fixed_orbit, random_trajectory
from simulator.degradations import Degrader, DegradationConfig
from simulator.scene import Scene
from simulator.sensors import Pose, RangeCamera, RgbCamera

OUT_DIR = Path(__file__).parent / "outputs"
SNAPSHOT_STEPS = (6, 12, 24, 48)
SWITCH_ON_STEP = 12   # in Figure 1 the degradation starts here
SLICE_HEIGHT = 2.25   # metres; height of the horizontal map slice shown in Figure 1

# Each degradation at one fixed, moderate severity (all start at step 0 unless stated).
DEGRADATIONS = {
    "range_bias":  ("Range bias +0.75 m",     DegradationConfig(range_bias=0.75)),
    "sparse":      ("Sparse returns (50%)",   DegradationConfig(sparse_fraction=0.5)),
    "dropped":     ("Dropped frames (40%)",   DegradationConfig(drop_prob=0.4)),
    "pose_drift":  ("Pose drift (0.08 m/step)", DegradationConfig(pose_drift_std=0.08)),
    "time_offset": ("Time offset (3 steps)",  DegradationConfig(time_offset_steps=3)),
}

# ---- colours: a colour-blind-checked categorical palette, in fixed order ------------------
SURFACE, INK, INK_2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]
NOMINAL_COLOR = INK  # the clean run is drawn in near-black so every degraded run is compared to it
# Map probability: blue = free (0), gray = unknown (0.5), red = occupied (1).
PROB_CMAP = LinearSegmentedColormap.from_list("free_unknown_occupied", ["#1c5cab", "#f0efec", "#e34948"])
RANGE_CMAP = LinearSegmentedColormap.from_list("range", ["#0d366b", "#3987e5", "#cde2fb"])  # near = dark

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "text.color": INK, "axes.labelcolor": INK_2, "xtick.color": INK_2, "ytick.color": INK_2,
    "axes.edgecolor": GRID, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 2,
    "font.size": 10, "axes.titlesize": 11, "legend.frameon": False,
})


def draw_footprints(ax, scene, height=None):
    """Outline each object's footprint; if `height` is given, only objects that reach that height."""
    for box in scene.boxes:
        if box.name == "ground" or (height is not None and box.max_corner[2] <= height):
            continue
        (x0, y0, _), (x1, y1, _) = box.min_corner, box.max_corner
        ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec=INK, lw=1.2))


def show_slice(ax, scene, log_odds, path=None):
    k = int(SLICE_HEIGHT / scene.voxel_size)
    prob = 1 / (1 + np.exp(-log_odds[:, :, k]))
    ax.imshow(prob.T, origin="lower", extent=(0, scene.size[0], 0, scene.size[1]),
              cmap=PROB_CMAP, vmin=0, vmax=1, interpolation="nearest")
    draw_footprints(ax, scene, SLICE_HEIGHT)
    if path is not None and len(path):
        path = np.asarray(path)
        ax.plot(path[:, 0], path[:, 1], ".", ms=3, color=INK_2)
    ax.set_xticks([]), ax.set_yticks([]), ax.grid(False)
    ax.set_aspect("equal")


# ---- Figure 1 ---------------------------------------------------------------------------
def figure_map_filling_in(scene, poses, key):
    label, config = DEGRADATIONS[key]
    switched = DegradationConfig(**{**config.__dict__, "start_step": SWITCH_ON_STEP})
    runs = [("Clean sensors", run_mission(scene, poses, snapshot_steps=SNAPSHOT_STEPS)),
            (f"{label},\nswitched on at step {SWITCH_ON_STEP}",
             run_mission(scene, poses, switched, snapshot_steps=SNAPSHOT_STEPS))]

    fig, axes = plt.subplots(2, len(SNAPSHOT_STEPS), figsize=(13, 6.8), layout="constrained")
    for row, (name, result) in enumerate(runs):
        for col, step in enumerate(SNAPSHOT_STEPS):
            ax = axes[row, col]
            show_slice(ax, scene, result.snapshots[step], [p.position for p in poses[:step]])
            m = result.metrics[step - 1]
            ax.set_title(f"after {step} steps   IoU {m['occupied_iou']:.2f}, phantom {m['false_occupied']}",
                         fontsize=9, color=INK_2)
        axes[row, 0].set_ylabel(name, fontsize=11, color=INK)
    bar = fig.colorbar(plt.cm.ScalarMappable(cmap=PROB_CMAP), ax=axes, shrink=0.7, ticks=[0, 0.5, 1])
    bar.ax.set_yticklabels(["0  free", "0.5  unknown", "1  occupied"])
    bar.set_label("map's probability of occupied")
    fig.suptitle(f"The map filling in: top-down slice at {SLICE_HEIGHT} m height "
                 "(black outlines = true objects, dots = drone path)", fontsize=12)
    fig.savefig(OUT_DIR / "fig1_map_filling_in.png", dpi=150)
    plt.close(fig)
    return runs[1][1]


# ---- Figure 2 ---------------------------------------------------------------------------
def figure_metrics_over_time(results):
    panels = [("coverage", "Coverage (fraction of voxels observed)"),
              ("occupied_iou", "Occupied IoU (1 = perfect)"),
              ("false_occupied", "Phantom voxels (believed occupied, really empty)")]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.4), layout="constrained")
    for ax, (key, title) in zip(axes, panels):
        for i, (name, result) in enumerate(results.items()):
            color = NOMINAL_COLOR if i == 0 else SERIES[i - 1]
            values = [m[key] for m in result.metrics]
            ax.plot(np.arange(1, len(values) + 1), values, color=color, label=name,
                    lw=2.6 if i == 0 else 2, zorder=3 if i == 0 else 2)
        ax.set_title(title, loc="left")
        ax.set_xlabel("time step")
    axes[2].set_yscale("symlog", linthresh=10)  # phantom counts span 0 to ~1500
    axes[0].legend(loc="lower right", fontsize=9)
    fig.suptitle("Map quality during a fixed-orbit flight, clean vs. each degradation (on from step 0)",
                 fontsize=12)
    fig.savefig(OUT_DIR / "fig2_metrics_over_time.png", dpi=150)
    plt.close(fig)


# ---- Figure 3 ---------------------------------------------------------------------------
def figure_final_maps_3d(scene, clean, degraded, degraded_label):
    truth = scene.ground_truth_occupancy()
    fig = plt.figure(figsize=(12, 5.5), layout="constrained")
    for i, (name, result) in enumerate([("Clean sensors", clean), (degraded_label, degraded)]):
        ax = fig.add_subplot(1, 2, i + 1, projection="3d")
        believed = result.grid.probability() > 0.5
        correct = believed & truth
        correct[:, :, 0] = False                 # hide the correctly mapped ground so objects are visible
        phantom = believed & ~truth
        colors = np.empty(truth.shape, dtype=object)
        colors[correct], colors[phantom] = SERIES[0], SERIES[1]
        ax.voxels(correct | phantom, facecolors=colors, edgecolor=SURFACE, linewidth=0.2)
        ax.set_title(f"{name}\n{correct.sum()} correct voxels, {phantom.sum()} phantom voxels", fontsize=10)
        ax.set_box_aspect(scene.grid_shape)
        ax.view_init(elev=28, azim=-60)
        ax.set_xticks([]), ax.set_yticks([]), ax.set_zticks([])
    fig.legend(handles=[Patch(color=SERIES[0], label="believed occupied, truly occupied"),
                        Patch(color=SERIES[1], label="believed occupied, really empty (phantom)")],
               loc="lower center", ncol=2)
    fig.suptitle("Final 3D map after 48 steps (correctly mapped ground layer hidden)", fontsize=12)
    fig.savefig(OUT_DIR / "fig3_final_maps_3d.png", dpi=150)
    plt.close(fig)


# ---- Figure 4 ---------------------------------------------------------------------------
def figure_baselines(scene, trajectories, results):
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.4), layout="constrained")
    ax = axes[0]
    draw_footprints(ax, scene)
    for i, (name, poses) in enumerate(trajectories.items()):
        xy = np.array([p.position[:2] for p in poses])
        ax.plot(xy[:, 0], xy[:, 1], "-o", ms=3, color=SERIES[i], label=name)
    ax.set_xlim(0, scene.size[0]), ax.set_ylim(0, scene.size[1]), ax.set_aspect("equal")
    ax.set_title("Flight paths, top-down (black = objects)", loc="left")
    ax.legend(loc="upper right", fontsize=9)
    for ax, key, title in [(axes[1], "coverage", "Coverage"), (axes[2], "occupied_iou", "Occupied IoU")]:
        for i, (name, result) in enumerate(results.items()):
            values = [m[key] for m in result.metrics]
            ax.plot(np.arange(1, len(values) + 1), values, color=SERIES[i], label=name)
        ax.set_title(title, loc="left"), ax.set_xlabel("time step")
        ax.legend(loc="lower right", fontsize=9)
    fig.suptitle("The two baselines with clean sensors", fontsize=12)
    fig.savefig(OUT_DIR / "fig4_baselines.png", dpi=150)
    plt.close(fig)


# ---- Figure 5 ---------------------------------------------------------------------------
def figure_sensor_views(scene):
    pose = Pose(2.0, 10.0, 3.0, yaw=0.0)
    rgb_cam, range_cam = RgbCamera(), RangeCamera()
    rgb, ranges = rgb_cam.capture(scene, pose), range_cam.capture(scene, pose)
    blurred = Degrader(DegradationConfig(blur_sigma=2.0)).process(0, pose, ranges, rgb).rgb
    sparse = Degrader(DegradationConfig(sparse_fraction=0.5)).process(0, pose, ranges, rgb).ranges

    fig, axes = plt.subplots(1, 4, figsize=(15, 3.4), layout="constrained")
    for ax, img, title in [(axes[0], rgb, "RGB camera, clean"), (axes[1], blurred, "RGB camera, blurred (σ = 2 px)")]:
        ax.imshow(np.clip(img, 0, 1)), ax.set_title(title)
    cmap = RANGE_CMAP.copy()
    cmap.set_bad("#d6d5d0")  # gray = no return or missing
    for ax, img, title in [(axes[2], ranges, "Range camera, clean"), (axes[3], sparse, "Range camera, 50% sparse")]:
        im = ax.imshow(np.where(np.isfinite(img), img, np.nan), cmap=cmap, vmin=0, vmax=15,
                       interpolation="nearest")
        ax.set_title(title)
    fig.colorbar(im, ax=axes[2:], shrink=0.85, label="distance (m); gray = nothing returned")
    for ax in axes:
        ax.set_xticks([]), ax.set_yticks([]), ax.grid(False)
    fig.suptitle("What the drone sees from (2, 10, 3) m, facing the building", fontsize=12)
    fig.savefig(OUT_DIR / "fig5_sensor_views.png", dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--degradation", choices=DEGRADATIONS, default="pose_drift",
                        help="which degradation to show in Figures 1 and 3")
    args = parser.parse_args()
    OUT_DIR.mkdir(exist_ok=True)

    scene = Scene()
    orbit = fixed_orbit(scene)

    print("Running fixed-orbit flights (one per degradation)...")
    results = {"Clean sensors": run_mission(scene, orbit)}
    for label, config in DEGRADATIONS.values():
        results[label] = run_mission(scene, orbit, config)

    print(f"\n{'Condition':<26}{'frames':>7}{'coverage':>10}{'occ. IoU':>10}{'phantom':>9}{'accuracy':>10}")
    for name, r in results.items():
        m = r.metrics[-1]
        print(f"{name:<26}{r.frames_used:>7}{m['coverage']:>10.3f}{m['occupied_iou']:>10.3f}"
              f"{m['false_occupied']:>9}{m['accuracy']:>10.3f}")

    print("\nRunning the two baselines with clean sensors...")
    trajectories = {"Fixed orbit": orbit, "Random walk": random_trajectory(scene, n_steps=len(orbit))}
    baseline_results = {name: run_mission(scene, poses) for name, poses in trajectories.items()}
    for name, r in baseline_results.items():
        m = r.metrics[-1]
        print(f"  {name:<12} coverage {m['coverage']:.3f}  occupied IoU {m['occupied_iou']:.3f}")

    print("\nDrawing figures...")
    degraded = figure_map_filling_in(scene, orbit, args.degradation)
    figure_metrics_over_time(results)
    figure_final_maps_3d(scene, results["Clean sensors"], degraded,
                         f"{DEGRADATIONS[args.degradation][0]} (on at step {SWITCH_ON_STEP})")
    figure_baselines(scene, trajectories, baseline_results)
    figure_sensor_views(scene)
    for f in sorted(OUT_DIR.glob("*.png")):
        print(f"  saved {f.relative_to(Path.cwd()) if f.is_relative_to(Path.cwd()) else f}")


if __name__ == "__main__":
    main()
