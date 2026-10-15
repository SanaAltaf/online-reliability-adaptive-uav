# Phase 3: Sensor Trust and Adaptive Fusion

Phase 2 measured how much each frame disagrees with the map. Phase 3 **uses** that
disagreement. Each sensor (range camera, RGB camera) gets a **trust score** that
changes over time, and every map update is scaled by a weight derived from trust.
Low trust means the frame changes the map only a little.

```
features (Phase 2) ──► calibration: "how unusual?" ──► trust filter ──► weight ──► scaled map update
                       (learned on clean flights)      (per sensor)     0.1..1
```

## New terms

| Term | Meaning |
|---|---|
| Calibration | Learning, from clean flights, what normal feature values look like |
| z-score | (value − typical value) / typical spread: "how many spreads from normal" |
| Anomaly score | One number per sensor: root-mean-square of its features' z-scores (about 1 = normal) |
| HMM | Hidden Markov Model: here, a two-state (healthy/degraded) model updated with Bayes' rule |
| Trust | The filter's probability that the sensor is healthy right now |
| Oracle | A method that is *told* the truth; it is not usable in practice and only sets a reference point |
| Held-out | Test flights never used for training or tuning |

## Files

| File | What it does, in plain English |
|---|---|
| `models/calibration.py` | Learns the typical value (median) and robust spread of each feature from clean flights. It turns any frame into one anomaly score per sensor. |
| `models/trust.py` | The two-state trust filter. Trust drifts slowly between frames, then Bayes' rule updates it with the anomaly score. One strange frame cannot drop trust to zero (the evidence per frame is capped). The weight is 0.1 + 0.9 × trust, so a distrusted sensor still counts a little and can recover. |
| `models/fusion.py` | Five fusion methods: **equal weight**, **threshold rejection** (drop the frame if its score is above the clean 99th percentile), **static weight** (one fixed weight tuned offline), **adaptive trust** (this phase), and the **oracle**. |
| `models/residuals.py` | Gains a **blur metric** (Crété-Roffet et al., 2007): blur the image ourselves and measure how much detail that removes. It is used instead of Phase 2's sharpness; see "What went wrong first" below. |
| `models/occupancy_grid.py`, `models/color_map.py` | Map updates accept a `weight` (0.5 = exactly half the change). |
| `experiments/mission.py` | Accepts a fusion `policy` and applies its weights each step. |
| `experiments/run_phase3.py` | Training, then 175 test runs in parallel (about 4 minutes on 8 cores). Prints the tables and saves Figures 9–10. |
| `tests/test_trust.py` (+ additions to `tests/test_residuals.py`) | 17 new tests (54 in total). |

## How the evaluation stays honest

- **Training** (calibration and the rejection threshold) uses clean random walks with seeds 1–4.
  The static weight is tuned on seeds 1–2.
- **Testing** uses 5 *different* flights: the two-lap orbit and random walks with seeds 101–104.
  None of them were seen during training.
- Each test flight is run clean and with each of 6 degradations switched on at step 48, for all
  5 methods (175 runs).

## Results (mean of 5 held-out flights)

**Final occupied IoU** (higher is better):

| Condition | Equal | Threshold | Static (0.25) | **Adaptive** | Oracle |
|---|---:|---:|---:|---:|---:|
| Clean | 0.591 | 0.590 | 0.589 | 0.588 | 0.591 |
| Blur | 0.591 | 0.590 | 0.589 | 0.588 | 0.591 |
| Range bias | 0.404 | 0.532 | 0.488 | **0.616** | 0.621 |
| Sparse returns | 0.576 | 0.532 | 0.575 | 0.565 | 0.564 |
| Dropped frames | 0.585 | 0.585 | 0.584 | 0.583 | 0.585 |
| Pose drift | 0.465 | 0.515 | 0.538 | **0.554** | 0.558 |
| Time offset | 0.397 | 0.499 | 0.426 | **0.500** | 0.532 |

**Phantom voxels** (lower is better): pose drift 660 → 130 with adaptive trust (oracle 48);
range bias 23 → 6; time offset 51 → 27.

**Detection** (flagged = trust < 0.5, or frame rejected):

| | Threshold rejection | Adaptive trust |
|---|---:|---:|
| False alarms on clean flights | 0.5% of frames | 5.5% of frames |
| Blur caught | 76.7% (delay 0) | 96.7% (delay 0) |
| Range bias caught | 93.8% (delay 0) | 97.9% (delay 1) |
| Sparse returns caught | 100% (delay 0) | 98.3% (delay 1) |
| Pose drift caught | 28.3% (delay 19) | 65.4% (delay 5) |
| Time offset caught | 50.0% (delay 0) | 85.0% (delay 0) |

### What the results show

- **Adaptive trust protects the map when sensors give wrong data.** For range bias it nearly
  matches the oracle (0.616 vs. 0.621) and is far better than trusting everything (0.404).
- **It costs almost nothing when everything is fine:** 0.588 vs. 0.591 on clean flights.
- **"Unusual" is not the same as "wrong".** With sparse returns, the readings that *do* arrive
  are correct, but the frame looks unusual (half the pixels missing), so trust drops and the map
  fills in more slowly. Both adaptive trust and the oracle score slightly *below* equal weight
  here, and threshold rejection, which throws whole frames away, is worse still.
- **Pose drift and time offset are only partly handled.** Range trust drops at first, then
  *recovers* while the problem continues (Figure 10). Even at the minimum weight, the map slowly
  re-learns the wrong geometry until the residuals look normal again. The RGB trust barely
  reacts. Measuring disagreement alone cannot tell these cases apart from a faulty sensor.
- **A fixed low weight is a strong simple baseline.** The tuned static weight (0.25) beats equal
  weight under pose drift. Any adaptive method must beat it, not just beat equal weight.
- **Trade-off:** adaptive trust catches more degradations, sooner, but raises more false alarms
  (5.5% vs. 0.5%) than threshold rejection.

### What went wrong first (and how it was fixed)

The first version used Phase 2's *sharpness* for the RGB camera and caught only 4% of blurred
frames. Sharpness varies a lot between clean views. Comparing it on a log scale caught blur, but
raised false alarms, because a sharp camera looking at plain ground *also* has almost no
sharpness. The blur metric is a ratio, so it does not depend on scene detail. It reports
"no evidence" for featureless views, and blur is now caught 97% of the time.

### Figures (in `experiments/outputs/`)

9. `fig9_map_quality_by_method.png`: final IoU and phantom voxels for every method and condition
   (dot = mean, line = range over the 5 test flights).
10. `fig10_trust_over_time.png`: range and RGB trust during the orbit for each degradation.

## Known simplifications

- 5 test flights, one severity per degradation, one scene. Differences of about 0.01 IoU are
  within the flight-to-flight spread (see the lines in Figure 9).
- The trust filter's settings (state-change probabilities, widths, cap of 10) were chosen by
  hand, not tuned.
- The oracle simply gives the affected sensors the minimum weight. It is a reference point, not
  the best possible method (it is slightly worse than equal weight for sparse returns).

## References (public)

- F. Crété-Roffet, T. Dolmiere, P. Ladret and M. Nicolas, "The blur effect: perception and estimation
  with a new no-reference perceptual blur metric," *SPIE Electronic Imaging*, 2007.
- L. R. Rabiner, "A tutorial on hidden Markov models and selected applications in speech recognition,"
  *Proceedings of the IEEE*, 1989.
- P. J. Rousseeuw and C. Croux, "Alternatives to the median absolute deviation," *Journal of the
  American Statistical Association*, 1993 (robust spread).
