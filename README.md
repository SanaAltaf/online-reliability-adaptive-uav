# Online Reliability-Adaptive UAV Perception and Mapping

**Final report:** [`paper/main.pdf`](paper/main.pdf) &nbsp;|&nbsp; **Slides:** [`Sana_Altaf_Final_Presentation.pptx`](Sana_Altaf_Final_Presentation.pptx)

## Team Members

- Sana Altaf - project developer and repository maintainer

## Selected Track

**System Track - Autonomous UAV Perception and Planning**

## Abstract

Small UAVs build occupancy maps from depth and colour cameras whose data can silently degrade (depth offsets, missing returns, dropped frames, pose drift, timing errors, blur). Standard mapping trusts every frame, so one faulty sensor fills the map with phantom obstacles. This project builds a reliability-adaptive mapping and planning pipeline: the map predicts each sensor's next observation, robust residual features feed a per-sensor two-state Bayesian trust filter, and trust scales each frame's contribution to a log-odds occupancy grid. Low-weight fusion alone is not enough (many low-weight hits from a distrusted sensor still create surfaces), so a minimum-evidence cut-off and a map-overlap check, tuned only on calibration data, are added. On real EuRoC MAV flights (4 held-out flights, 34 fault conditions, laser-scan ground truth) the method has the highest IoU of all non-oracle methods under range bias, pose drift and time offset; in closed-loop simulation with an energy-aware next-best-view planner it beats equal weighting and threshold rejection under range bias. It is worse than threshold rejection on handheld TUM RGB-D data, wrongly penalises sparse returns, and explores less under low trust. Full results and limitations are in the paper.

## Reproducing the Paper (one command)

Paper: [`paper/main.pdf`](paper/main.pdf) (8 pages). Demo clip: `results/demo_video_v2/demo.mp4` (1:40).

```bash
python -m pip install -r requirements.txt   # exact versions used (Python 3.13)
python reproduce.py                          # ~1 min:  rebuilds every table and figure from the saved runs
                                             # and checks each report is identical to the paper's
python reproduce.py --quick                  # ~4 min:  re-runs 3 EuRoC replays + 1 closed-loop flight
                                             # FROM RAW DATA and checks they match the saved results
```

Each check writes `results/reproduce_check/<time>/summary.txt`; earlier reports are copied there first, so
nothing is overwritten without a copy.

**Saved runs.** The cached runs (`experiments/outputs/*.pkl`, `results/**/runs/*.pkl`, about 210 MB unpacked) are not
kept in git. Download `saved_runs_v2.zip` (15 MB) from the GitHub release and unzip it in this folder.

**Raw data** (only for `--quick` and full re-runs). Put the datasets two folders above this repository:

```
../../data/euroc/V1_01_easy, V1_02_medium, V1_03_difficult, V2_01_easy, V2_02_medium, V2_03_difficult
    (EuRoC MAV "Vicon room" ASL folders: https://projects.asl.ethz.ch/datasets/euroc-mav/)
../../data/tum/rgbd_dataset_freiburg1_{desk,desk2,xyz,room}
    (TUM RGB-D: https://cvg.cit.tum.de/data/datasets/rgbd-dataset)
```

**Full re-run from raw data** (4-core laptop; each run is saved to its own file, so an interrupted run resumes):

| Result in the paper | Command | Time |
|---|---|---|
| EuRoC (Tables II, III, V; Figs. 3-4) | `python -m experiments.run_euroc_eval --workers 4` | ~15 h |
| TUM (Sec. V-C) | `python -m experiments.run_real_eval --workers 4` | ~3.5 h |
| Simulation, planners, closed-loop ablation (Table VI, Fig. 5) | `python -m experiments.run_phase4`, `python -m experiments.run_phase5` | ~2.5 h |
| Closed loop with all baselines (Table VII) | `python -m experiments.run_closed_baselines_v2 --workers 4` | ~1 h |
| Hybrid gate tuning | `python -m experiments.run_hybrid_v2 --workers 4` | ~40 min |
| Main comparisons, detection, F-score, separation (Table IV) | `python -m experiments.analysis_v2_stats` (and `_detection`, `_mapping`, `_separation`) | minutes |
| Runtime per frame | `python -m experiments.timing_v2` | ~5 min |
| Demo video | `python -m experiments.make_demo_video` | ~20 min |

**Fair tuning.** Every setting was chosen on calibration data only (EuRoC V1_01/V2_01, TUM desk/desk2,
closed-loop tuning starts) and frozen in [`configs/frozen_v2.yaml`](configs/frozen_v2.yaml) and a git commit
before any held-out run. The nine main comparisons were fixed in advance in
[`results/analysis_v2/main_comparisons.yaml`](results/analysis_v2/main_comparisons.yaml).

## Project Deliverables

- [Literature and State-of-the-Art Survey](literature_survey.md)
- [AI Novelty and Feasibility Audit](novelty_feasibility_audit.md)
- Private Canvas proposal containing the full technical plan

## Available Devices (planned at proposal stage; not used for the final results, see the paper's Future Work)

| Device or resource | Planned role | Maintainer/status |
|---|---|---|
| NVIDIA Jetson Nano | Edge timing and selected online modules | Sana Altaf |
| Development computer | Simulation, logging, and offline analysis | Sana Altaf |
| Small research UAV | Initial indoor implementation | SJSU Aerospace; exact model and maintainer pending confirmation |
| Larger sensor-equipped UAV | Possible outdoor extension | SJSU Aerospace; exact platform, sensors, access, and maintainer pending confirmation |

## Phase 1: Toy Simulator

A pure-Python simulator (numpy, scipy, matplotlib, scikit-learn; no ROS 2, PX4 or Gazebo yet) in which a drone builds a 3D log-odds voxel occupancy map from simulated range data. It includes switchable sensor degradations and two baseline flight paths (fixed orbit and random walk).

```bash
python -m pip install -r requirements.txt
python -m pytest -v                    # tests for ray-casting and the occupancy update
python -m experiments.run_phase1       # prints results and saves figures to experiments/outputs/
```

| Folder | Contents |
|---|---|
| `simulator/` | The 3D scene, ray-cast range and RGB (colour) cameras, and sensor degradations |
| `models/` | The log-odds occupancy grid and map-quality metrics |
| `planner/` | Baseline trajectories, energy model, map-based safety, information gain, next-best-view and frontier planners |
| `experiments/` | The mission loop and the Phase 1 demonstration script |
| `tests/` | pytest tests |
| `docs/` | [Phase 1 explanation, glossary and results](docs/phase1.md) |

![Map filling in, clean vs. pose drift](experiments/outputs/fig1_map_filling_in.png)

## Phase 2: Predicted vs. Measured Observations

Before each new frame is used, the drone ray-casts its own map (occupancy plus a per-voxel colour map) to predict the range and RGB images it should see. It then summarises the disagreement in 8 features per frame. This phase measures disagreement only; it does not yet change the map update. See [docs/phase2.md](docs/phase2.md).

```bash
python -m experiments.run_phase2       # prints a separability table and saves Figures 6-8
```

![Predicted vs. measured, clean vs. range bias](experiments/outputs/fig6_prediction_example.png)

## Phase 3: Sensor Trust and Adaptive Fusion

Each sensor gets a trust score from a two-state Bayesian filter, driven by how unusual its residual features are compared with clean calibration flights. Map updates are scaled by trust. Adaptive trust is compared with equal-weight fusion, threshold rejection, a static weight and an oracle on held-out flights. See [docs/phase3.md](docs/phase3.md).

```bash
python -m experiments.run_phase3       # ~4 minutes on 8 cores; prints tables, saves Figures 9-10
```

![Map quality by fusion method](experiments/outputs/fig9_map_quality_by_method.png)

## Phase 4: Next-Best-View Planning with an Energy Budget

The drone now chooses each next position and heading while flying, using only its own map. It
scores safe candidate views by expected information gain and the battery energy of the move
(momentum-theory hover power), plans two moves ahead, and stops when a 20 kJ budget is used.
It is compared with orbit, random and frontier planners, clean and under each degradation. See
[docs/phase4.md](docs/phase4.md).

```bash
python -m experiments.run_phase4       # ~20 minutes on 8 cores; prints tables, saves Figures 11-13
```

![Map quality against energy by planner](experiments/outputs/fig12_map_quality_vs_energy.png)

## Phase 5: Severity Sweep, Ablations and Statistics

Completes the evaluation protocol of the proposal. Every degradation runs at three severities,
including two new ones (low light and overexposure). Results come from 20 held-out flights with
paired, Holm-corrected Wilcoxon tests. Detection is scored with precision, recall, F1 and AUROC,
and the map with precision, recall and a colour-map error. Ablations remove temporal smoothing
(open loop and closed loop) and add a smoothness term to the planner. See
[docs/phase5.md](docs/phase5.md).

```bash
python -m experiments.run_phase5       # ~2 hours on 8 cores; prints tables, saves Figures 14-17
python -m experiments.run_phase5 --from-cache   # re-print tables and figures from saved results
```

![Map quality against severity](experiments/outputs/fig14_severity_sweep.png)

## Public-Disclosure Scope

This public repository contains the material required for the course proposal. Detailed unpublished algorithmic design, experimental hypotheses, implementation code, and journal-specific research claims are intentionally reserved for the private Canvas proposal and faculty review.

## Current Status

Proposal and system-design phase. Hardware specifications will be updated after confirmation from SJSU Aerospace.

