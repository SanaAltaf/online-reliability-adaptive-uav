"""
run_euroc_degradations.py - the paper's 8 degradations x 3 severities on REAL EuRoC MAV flights
(the TUM Task 6 check, repeated for the hexacopter data).

Run from the repo root:
    python -m experiments.run_euroc_degradations

Same code path as experiments/run_real_degradations.py (unchanged Degrader, the paper's SEVERITIES
imported from run_phase5, switch-on halfway): it measures what each condition does to real frames,
and what each severity MEANS PHYSICALLY here compared with the simulator and with TUM.

Saves:
  experiments/outputs/real_euroc_degradations.png   one example per degradation and severity (V1_02)
  experiments/outputs/real_euroc_degradations.csv   the measured effect of every condition, per flight
"""

import csv

import numpy as np

from experiments.run_euroc_replay import STRIDE, frames_for
from experiments.run_phase1 import OUT_DIR
from experiments.run_phase5 import DEGRADATIONS, LEVELS
from experiments.run_real_degradations import measure, plot, scale_table, sim_reference

FLIGHTS = ("V1_01_easy", "V2_01_easy", "V1_02_medium", "V1_03_difficult", "V2_02_medium", "V2_03_difficult")


def main():
    sequences = {}
    for name in FLIGHTS:
        seq, _, frames = frames_for(name, STRIDE)
        sequences[name] = frames
        print(f"{seq.summary()}\n  -> every {STRIDE}th frame: {len(frames)} replay steps")
    scale_table(sequences, sim_reference())

    rows = []
    for name, frames in sequences.items():
        for deg, level in [("Clean", "-")] + [(d, lv) for d in DEGRADATIONS for lv in LEVELS]:
            rows.append({"sequence": name, "degradation": deg, "level": level, **measure(frames, deg, level)})
    with open(OUT_DIR / "real_euroc_degradations.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    show = {"Blur": "blur_metric", "Low light": "brightness", "Overexposure": "clipped_white",
            "Range bias": "range_change", "Sparse returns": "missing", "Dropped frames": "dropped",
            "Pose drift": "pose_err_end", "Time offset": "offset_shift_cm"}
    print("\nMeasured effect, post-onset frames, mean over the 6 flights [min - max]:")
    for deg in DEGRADATIONS:
        key = show[deg]
        cells = []
        for lv in ("-",) + LEVELS:
            d = "Clean" if lv == "-" else deg
            v = np.array([r[key] for r in rows if r["degradation"] == d and r["level"] == lv])
            cells.append(f"{'clean' if lv == '-' else lv} {v.mean():7.3f} [{v.min():.3f}-{v.max():.3f}]")
        print(f"  {deg:<15} {key:<16} " + " | ".join(cells))
    plot(sequences["V1_02_medium"], "EuRoC V1_02_medium", OUT_DIR / "real_euroc_degradations.png",
         range_vmax=6.0, shift_max=200)
    print(f"\nSaved {OUT_DIR / 'real_euroc_degradations.png'} and {OUT_DIR / 'real_euroc_degradations.csv'}")


if __name__ == "__main__":
    main()
