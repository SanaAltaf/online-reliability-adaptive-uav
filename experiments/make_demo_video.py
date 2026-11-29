"""
make_demo_video.py - ~2-minute demo video: live occupancy map + trust reacting to a fault, equal vs adaptive.

Real EuRoC data (V1_02_medium, open-loop replay with ground-truth pose; the same pipeline, settings and frozen
calibration as the paper's EuRoC evaluation - read from experiments/outputs/euroc_eval.pkl).
    Part 1  range bias (moderate) switched on at 40 % of the flight: where adaptive trust wins.
    Part 2  sparse returns (moderate): where it fails ("unusual is not wrong").
Each part shows: the camera image, the top-down map built with EQUAL weighting and with ADAPTIVE TRUST
(dark = surface that matches the laser scan within 10 cm, red = phantom: occupied but > 10 cm from any scanned
surface), the range-sensor trust and fusion weight, and phantom voxels over time.

    python -u -m experiments.make_demo_video            # writes results/demo_video_v2/demo.mp4 (~10 min)
"""

import pickle
from pathlib import Path

import cv2
import imageio_ffmpeg
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import binary_dilation

from experiments.run_euroc_eval import CLEAN, DATA, LARGE_RESIDUAL, MAX_RANGE, VOXEL, config_for, load
from experiments.run_phase5 import make_policy
from models.occupancy_grid import OccupancyGrid
from realdata.replay import ReplayMapper

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "demo_video_v2"
FLIGHT = "V1_02_medium"
FPS = 12
W, H = 1920, 1080
DPI = 120
EQ, AD = "#5f6b7a", "#1f77b4"
RED = "#d62728"


def simulate(fault, method, setup, on_frac=0.4):
    d = load(FLIGHT)
    n = len(d["frames"])
    on = int(on_frac * n)
    cond = ("paper", fault, "moderate")
    config = config_for(cond, on)
    grid = OccupancyGrid(d["shape"], VOXEL, origin=d["origin"], occupied_threshold=setup.get("tau", 0.0))
    mapper = ReplayMapper(grid, d["camera"], MAX_RANGE, config, seed=2, policy=make_policy(method, config, setup),
                          large_residual=LARGE_RESIDUAL)
    scan = d["scan"]
    near_scan = binary_dilation(scan, iterations=1)
    zs = np.nonzero(scan.any(axis=(0, 1)))[0]
    lo, hi = int(zs.min() + 0.15 * (zs.max() - zs.min())), int(zs.min() + 0.85 * (zs.max() - zs.min()))
    scan_top = scan[:, :, lo:hi].any(axis=2)  # wall-height slab: floor / ceiling left out of the picture
    tops, phantoms, trust, weight, pos = [], [], [], [], []
    for k, frame in enumerate(d["frames"]):
        mapper.step(k, frame)
        occ = grid.log_odds > grid.occupied_threshold if hasattr(grid, "occupied_threshold") else grid.believed_occupied()
        bad = occ & ~near_scan
        good = occ & near_scan
        g, b = good[:, :, lo:hi].sum(axis=2), bad[:, :, lo:hi].sum(axis=2)
        top = np.zeros(scan_top.shape, np.uint8)
        top[(g > 0) & (g >= b)] = 1
        top[(b > 0) & (b > g)] = 2
        tops.append(top)
        phantoms.append(int(bad.sum()))
        w = mapper.result.weights[-1] if mapper.result.weights else {"trust_range": np.nan, "w_range": 1.0}
        trust.append(w["trust_range"])
        weight.append(w["w_range"])
        pos.append((frame.T_world_cam[:3, 3] - d["origin"]) / VOXEL)
    return {"tops": tops, "phantom": np.array(phantoms), "trust": np.array(trust), "weight": np.array(weight),
            "pos": np.array(pos), "on": on, "n": n, "scan_top": scan_top}


def camera_images():
    d = load(FLIGHT)
    files = sorted((DATA / FLIGHT / "mav0" / "cam0" / "data").glob("*.png"))
    stamps = np.array([int(f.stem) for f in files])
    out = []
    for fr in d["frames"]:
        t = fr.timestamp
        if np.isfinite(t):
            t_ns = int(round(t * 1e9)) if t < 1e12 else int(t)
            img = cv2.imread(str(files[int(np.argmin(np.abs(stamps - t_ns)))]), cv2.IMREAD_GRAYSCALE)
        else:
            img = (fr.rgb.mean(axis=2) * 255).astype(np.uint8)
        out.append(img)
    return out


def render_map(ax, top, scan_top, path, title, color):
    rgb = np.ones(top.shape + (3,))
    rgb[scan_top] = (0.90, 0.90, 0.90)        # laser-scanned surfaces (faint)
    rgb[top == 1] = (0.15, 0.17, 0.20)        # mapped, matches the scan
    rgb[top == 2] = (0.84, 0.15, 0.16)        # phantom
    ax.imshow(np.transpose(rgb, (1, 0, 2)), origin="lower", interpolation="nearest")
    if len(path) > 1:
        ax.plot(path[:, 0], path[:, 1], color=color, lw=1.2, alpha=0.8)
    ax.plot(path[-1, 0], path[-1, 1], "o", color=color, ms=7, mec="white", mew=1.5)
    ax.set_title(title, fontsize=15, color=color, fontweight="bold", loc="left")
    ax.set_xticks([]), ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color("0.8")


def text_card(writer, lines, seconds, big=None):
    fig = plt.figure(figsize=(W / DPI, H / DPI), dpi=DPI)
    fig.patch.set_facecolor("white")
    y = 0.62 if big else 0.75
    if big:
        fig.text(0.5, 0.78, big, ha="center", va="center", fontsize=34, fontweight="bold", color="0.1")
    for i, line in enumerate(lines):
        fig.text(0.5, y - i * 0.075, line, ha="center", va="center", fontsize=21, color="0.25")
    frame = fig_to_array(fig)
    plt.close(fig)
    for _ in range(int(seconds * FPS)):
        writer.send(frame)


def fig_to_array(fig):
    fig.canvas.draw()
    return np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()


def render_part(writer, title, subtitle, eq, ad, cams, verdict):
    n, on = eq["n"], eq["on"]
    t = np.arange(n) / 5.0  # 5 Hz replay
    for k in range(n):
        fig = plt.figure(figsize=(W / DPI, H / DPI), dpi=DPI)
        gs = fig.add_gridspec(2, 3, height_ratios=[1.55, 1], left=0.04, right=0.98, top=0.84, bottom=0.11,
                              hspace=0.28, wspace=0.08)
        fig.text(0.04, 0.955, title, fontsize=21, fontweight="bold", color="0.1")
        fault_on = k >= on
        status = "FAULT ACTIVE" if fault_on else "sensors clean"
        fig.text(0.98, 0.955, f"t = {t[k]:5.1f} s   {status}", fontsize=18, ha="right",
                 color=RED if fault_on else "0.35", fontweight="bold")
        fig.text(0.04, 0.915, subtitle, fontsize=14, color="0.35")
        ax = fig.add_subplot(gs[0, 0])
        ax.imshow(cams[k], cmap="gray", vmin=0, vmax=255)
        ax.set_title("Camera (EuRoC V1_02, real drone flight)", fontsize=15, loc="left", color="0.2")
        ax.set_xticks([]), ax.set_yticks([])
        render_map(fig.add_subplot(gs[0, 1]), eq["tops"][k], eq["scan_top"], eq["pos"][:k + 1],
                   f"Equal weighting\nphantom voxels {eq['phantom'][k]:,}", EQ)
        render_map(fig.add_subplot(gs[0, 2]), ad["tops"][k], ad["scan_top"], ad["pos"][:k + 1],
                   f"Adaptive trust\nphantom voxels {ad['phantom'][k]:,}", AD)
        a1 = fig.add_subplot(gs[1, 0:2])
        a1.axvspan(t[on], t[-1], color=RED, alpha=0.07, lw=0)
        a1.axvline(t[on], color=RED, lw=1.5, ls="--")
        a1.text(t[on], 1.07, " fault starts", color=RED, fontsize=12, va="bottom")
        a1.plot(t[:k + 1], ad["trust"][:k + 1], color=AD, lw=2.5, label="adaptive: range-sensor trust (= fusion weight)")
        a1.plot(t[:k + 1], np.ones(k + 1), color=EQ, lw=2, label="equal: weight always 1")
        a1.set(xlim=(0, t[-1]), ylim=(-0.05, 1.15), xlabel="time (s)", ylabel="trust / weight")
        a1.legend(loc="center right", fontsize=11, frameon=True, framealpha=0.9)
        a1.text(0.3, 0.45, "warm-up:\nmap still empty", fontsize=10, color="0.4")
        a1.grid(alpha=0.25)
        a2 = fig.add_subplot(gs[1, 2])
        a2.axvline(t[on], color=RED, lw=1.5, ls="--")
        a2.plot(t[:k + 1], eq["phantom"][:k + 1], color=EQ, lw=2.5, label="equal")
        a2.plot(t[:k + 1], ad["phantom"][:k + 1], color=AD, lw=2.5, label="adaptive")
        a2.set(xlim=(0, t[-1]), ylim=(0, max(eq["phantom"].max(), ad["phantom"].max()) * 1.1 + 1),
               xlabel="time (s)", title="phantom voxels (> 10 cm from laser scan)")
        a2.legend(loc="upper left", fontsize=11, frameon=False)
        a2.grid(alpha=0.25)
        fig.text(0.5, 0.015, "Top-down map, wall height:  dark = surface within 10 cm of the laser scan   red = phantom obstacle   "
                 "light gray = laser-scanned room   line = drone path", ha="center", fontsize=12, color="0.35")
        frame = fig_to_array(fig)
        plt.close(fig)
        writer.send(frame)
        if k == n - 1:
            for _ in range(FPS * 2):
                writer.send(frame)
    text_card(writer, verdict, 6)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    setup = pickle.loads((ROOT / "experiments" / "outputs" / "euroc_eval.pkl").read_bytes())["setup"]
    setup = {k: setup[k] for k in ("calibration", "thresholds", "static_weight", "tau", "w_min")}
    cache = OUT / "sim_cache.pkl"
    if cache.exists():
        sims = pickle.loads(cache.read_bytes())
    else:
        sims = {}
        for fault in ("Range bias", "Sparse returns"):
            for method in ("Equal weight", "Adaptive trust"):
                print(f"replaying {fault} / {method}", flush=True)
                sims[(fault, method)] = simulate(fault, method, setup)
        cache.write_bytes(pickle.dumps(sims))
    cams = camera_images()
    writer = imageio_ffmpeg.write_frames(str(OUT / "demo.mp4"), (W, H), fps=FPS, quality=8, macro_block_size=8)
    writer.send(None)
    text_card(writer, ["A drone's depth sensor can fail silently: a range bias, a timing offset, a pose drift.",
                       "Equal fusion keeps writing the bad data into the map -> phantom obstacles.",
                       "Our method keeps a per-sensor TRUST value, updated every frame from how well",
                       "the measurement agrees with what the current map predicts, and fuses with that weight."],
              9, big="Reliability-adaptive occupancy mapping")
    eq, ad = sims[("Range bias", "Equal weight")], sims[("Range bias", "Adaptive trust")]
    render_part(writer, "1. Range bias: every depth reading is too long",
                "Same real flight, same fault, replayed twice. Left: equal weighting. Right: adaptive trust.",
                eq, ad, cams,
                [f"Range bias: phantom voxels at the end  equal {eq['phantom'][-1]:,}  vs  adaptive {ad['phantom'][-1]:,}.",
                 "Trust drops within a few frames of the fault, so the biased depth barely enters the map.",
                 "Across 4 held-out EuRoC flights: laser-scan IoU 0.024 (equal) -> 0.159 (adaptive)."])
    eq, ad = sims[("Sparse returns", "Equal weight")], sims[("Sparse returns", "Adaptive trust")]
    render_part(writer, "2. Where it fails: sparse returns",
                "The remaining depth is still CORRECT, but it looks unusual, so trust drops and good data is thrown away.",
                eq, ad, cams,
                ["Unusual is not wrong: a sparse but accurate sensor loses trust and the map fills in more slowly.",
                 "Honest limitation, reported in the paper; fix planned: judge trust only from the points that return."])
    text_card(writer, ["Real EuRoC data, open-loop replay with ground-truth pose; settings tuned on separate flights.",
                       "Code and one-command reproduction: see the repository README."], 5,
              big="Adaptive trust: fewer phantom obstacles, same sensors")
    writer.close()
    print(f"wrote {OUT / 'demo.mp4'}", flush=True)


if __name__ == "__main__":
    main()
