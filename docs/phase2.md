# Phase 2: Predicted vs. Measured Observations

Phase 1 built a map from sensor data. Phase 2 adds one question, asked at every
step **before** the new frame is used:

> "According to my map, what should my sensors see from here, and how different is what they actually report?"

```
map + believed pose ──► predicted range image ─┐
                    └─► predicted RGB image ───┼──► residuals ──► 8 numbers per frame ("features")
new frame ─────────────► measured images ──────┘
```

Phase 2 only **measures** disagreement. It does not change how the map is updated,
and it does not try to decide *why* a frame disagrees. A residual can come from a
sensor problem, a pose error, or simply an imperfect map. Using the features
(for example, to give each sensor a trust score) is the next phase.

## New terms

| Term | Meaning |
|---|---|
| Expected observation | What a sensor *should* measure from a pose, according to the map |
| Residual | measured − predicted |
| Feature | One number summarising a whole frame's residuals |
| RGB-D | Colour + depth camera, with colour and depth aligned pixel by pixel |
| AUROC | Area Under the Receiver Operating Characteristic curve: how well one number separates two groups (0.5 = chance, 1.0 = perfect) |

## Files

| File | What it does, in plain English |
|---|---|
| `models/expected_observation.py` | Walks each ray through the **map** (not the true scene). The first voxel believed occupied gives the predicted distance (where the ray enters that voxel). Unknown space gives "no prediction" and all-free space gives "no return". The sensor's own voxel is skipped, since the drone is in it. |
| `models/color_map.py` | Stores a running-average colour per voxel. The 96×72 RGB image is averaged in 3×3 blocks so each colour lines up with one of the 32×24 range pixels (like an RGB-D camera). It predicts an RGB image by looking up the colour of each predicted voxel. |
| `models/residuals.py` | Turns the predicted and measured images into 8 features: comparable share, median \|residual\|, mean signed residual, share of residuals > 1 m, missing share, colour residual, RGB sharpness, frame missing. |
| `experiments/mission.py` | Now (optionally) predicts and records the features each step, **before** the frame updates the map. Phase 1 behaviour is unchanged (same numbers). |
| `experiments/run_phase2.py` | Runs two laps (96 steps) for clean sensors and for each degradation switched on at step 48. Prints a separability table and saves Figures 6–8. |
| `tests/test_expected_observation.py`, `tests/test_residuals.py` | 13 new tests (37 in total). |

`models/occupancy_grid.py` gained two small, backward-compatible additions: the ray walker can
report *where* it enters each voxel, and `integrate_scan` returns which voxel each ray hit
(the colour map uses it).

## How to run

```bash
python -m pytest -v                                       # 37 tests
python -m experiments.run_phase2                          # ~30 seconds; Figures 6-8 in experiments/outputs/
python -m experiments.run_phase2 --degradation time_offset   # different example in Figure 6
```

## Results (seed 0, two-lap fixed orbit, degradation on at step 48)

Separability = max(AUROC, 1 − AUROC), comparing steps 49–96 of the clean run with the same
steps (same viewpoints) of each degraded run.

| Degradation | Comparable | Median \|r\| | Mean signed r | Large \|r\| | Missing | Colour | Sharpness | Frame missing |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Blur (σ = 2 px) | 0.50 | 0.50 | 0.50 | 0.50 | 0.50 | 0.65 | **1.00** | 0.50 |
| Range bias +0.75 m | 0.86 | **0.99** | **1.00** | **1.00** | 0.50 | 0.94 | 0.50 | 0.50 |
| Sparse returns (50%) | **1.00** | 0.50 | 0.50 | 0.51 | **1.00** | 0.76 | 0.50 | 0.50 |
| Dropped frames (40%) | 0.51 | 0.50 | 0.52 | 0.51 | 0.50 | 0.74 | 0.53 | 0.69 |
| Pose drift (0.08 m/step) | 0.73 | 0.59 | 0.70 | **0.86** | 0.50 | 0.62 | 0.50 | 0.50 |
| Time offset (3 steps) | 0.62 | 0.60 | 0.58 | 0.73 | 0.50 | **0.95** | 0.50 | 0.50 |

### What the results show

- **Even clean frames disagree a little.** The median \|residual\| is about 0.33 m on a clean
  frame, because the map predicts the *front face* of a 0.5 m voxel while the real surface is
  somewhere inside it. Every "degraded" number must be compared with this clean level, not with zero.
- **Simple degradations have clear signatures.** Blur shows only in sharpness, sparse returns
  only in the missing / comparable shares, and range bias in the range residuals.
- **Dropped frames are obvious per frame** (the frame is simply not there), but the AUROC is only
  0.69. That's because 60% of frames still arrive and look clean.
- **Pose drift and time offset have no single signature.** They spread across several features
  (large residuals, colour residual). Phase 2 reports this and makes no attempt to tell them apart.
- **The map absorbs bad data.** In Figure 7 the range-bias residual starts at about +1.2 m and then
  falls to about +0.7 m. The biased frames are still being added to the map, so the map moves its
  walls to match them and its predictions "catch up" with the wrong data. Comparing a frame *before*
  using it (as done here) matters, but if every frame is still used at full weight, the evidence fades.
- **Separability is not the same as size.** The colour residual separates dropped/sparse runs from the
  clean run (0.74–0.76) even though the change is tiny (about 0.03 → 0.027). It is an indirect effect
  through a slightly different map. AUROC only says "consistently different", not "very different".
- **There's a warm-up period.** For the first ~13 steps there are few comparable pixels, because the
  space in front of each new pose has not been mapped yet. The first lap is therefore kept clean, and
  comparisons only use lap 2.

### Figures (in `experiments/outputs/`)

6. `fig6_prediction_example.png`: measured, predicted and residual range and RGB images for one frame,
   clean vs. range bias. You can see the bias "erasing" the ground from the map's predictions.
7. `fig7_residual_features.png`: all 8 features over time, clean vs. each degradation.
8. `fig8_separability.png`: the table above as a heat map.

## Known simplifications

- One seed, one severity per degradation, and 48 compared frames per run, so the AUROC values are
  rough. More seeds and severities belong to the later evaluation.
- The colour map keeps a simple running average forever (it never forgets old colours).
- The camera images have no noise, so the clean residuals are lower than a real sensor's would be.
