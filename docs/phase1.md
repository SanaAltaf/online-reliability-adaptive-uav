# Phase 1: Toy Simulator (pure Python)

Phase 1 is a small, self-contained simulator that runs on any computer with
Python. It uses only numpy, scipy, matplotlib and scikit-learn, with pytest for
tests. It does **not** use ROS 2 (Robot Operating System 2), PX4 (an open-source
flight-control software stack) or Gazebo (a robot simulator). Those come later.

The goal is to have a working version of the basic loop that we fully understand:

```
true drone pose ──► simulated sensors ──► degradations ──► occupancy map ──► score vs. ground truth
                        (ray-casting)      (switchable)     (log-odds,
                                                             Bayesian update)
```

Phase 1 has **no** sensor-trust estimation and no smart planner yet. Every frame
that arrives updates the map at full strength, and the drone follows one of two
simple baseline paths. This gives a reference point for later phases.

## Acronyms and terms

| Term | Meaning |
|---|---|
| UAV | Uncrewed Aerial Vehicle (a drone) |
| RGB | Red-Green-Blue, i.e. an ordinary colour camera image |
| LiDAR | Light Detection And Ranging: a sensor that measures distance with laser pulses |
| Voxel | "Volume pixel": one small cube of the 3D grid (0.5 m here) |
| Pose | Position (x, y, z) plus heading (yaw) of the drone |
| Ray-casting | Shooting straight lines from the sensor and finding what they hit first |
| Log-odds | ln(p / (1 − p)); turns Bayesian updates into simple addition |
| IoU | Intersection over Union: overlap between the believed and true occupied voxels |
| NaN | "Not a Number": how a missing reading is stored |

## Files

| File | What it does, in plain English |
|---|---|
| `simulator/scene.py` | Defines the 20 × 20 × 10 m world: a ground slab, one 4 × 4 × 6.1 m "building" and three small box obstacles. Also builds the **ground-truth** voxel grid: a voxel is "truly occupied" if any part of it overlaps an object. |
| `simulator/sensors.py` | The **range camera** (32 × 24 rays, 90° field of view, 15 m max range, tilted 20° down) and the **RGB camera** (96 × 72, simple sunlight shading). Both work by ray-casting against the boxes with the "slab method". |
| `simulator/degradations.py` | Switchable corruptions applied between the sensors and the map: blur, dropped frames, sparse returns, range bias, pose drift and time offset. All are off by default and seeded so runs repeat exactly. |
| `models/occupancy_grid.py` | The map. Each voxel stores log-odds. A ray subtracts 0.4 from every voxel it passes through (more likely free) and adds 0.85 to the voxel where it stops (more likely occupied). Values are clamped to [−2, 3.5]. It walks rays voxel by voxel with the Amanatides & Woo algorithm. |
| `models/metrics.py` | Scores the map against ground truth: coverage, occupied IoU, phantom voxels, accuracy. |
| `planner/baselines.py` | Two baseline flight paths. The **fixed orbit** is one circle around the building, always facing it. The **random walk** is a seeded random path that keeps 0.75 m from every object. |
| `experiments/mission.py` | Runs one flight: capture → degrade → update map → score, at every step. |
| `experiments/run_phase1.py` | Runs all conditions, prints a results table and saves the figures. |
| `tests/` | 24 pytest tests for ray-casting, the occupancy update and the ground-truth grid. |

Each Python file also has a plain-English explanation at the top, and most can be run on their own
(for example `python -m simulator.sensors`) to print a quick self-check.

## How to run

From the repository root:

```bash
python -m pip install -r requirements.txt
python -m pytest -v                                   # 24 tests, < 1 second
python -m experiments.run_phase1                      # ~15 seconds; figures go to experiments/outputs/
python -m experiments.run_phase1 --degradation time_offset   # show a different degradation in Figs 1 and 3
```

## Phase 1 results (seed 0, fixed orbit, 48 steps)

| Condition | Frames used | Coverage | Occupied IoU | Phantom voxels | Accuracy |
|---|---:|---:|---:|---:|---:|
| Clean sensors | 48 | 0.748 | 0.522 | 0 | 0.981 |
| Range bias +0.75 m | 48 | 0.761 | 0.244 | 22 | 0.932 |
| Sparse returns (50%) | 48 | 0.722 | 0.483 | 0 | 0.980 |
| Dropped frames (40%) | 30 | 0.732 | 0.510 | 0 | 0.982 |
| Pose drift (0.08 m/step) | 48 | 0.810 | 0.331 | 1027 | 0.941 |
| Time offset (3 steps) | 48 | 0.751 | 0.442 | 166 | 0.964 |

Baselines with clean sensors: fixed orbit IoU 0.522, random walk IoU 0.442, with
about the same coverage (0.748 vs. 0.752) and path length (43 m vs. 45 m).

### What the numbers show

- **Missing data is mild; wrong data is harmful.** Sparse returns and dropped frames
  only slow the map down. They never create phantom obstacles. Range bias, pose drift
  and time offset feed in *wrong* information, and the map confidently stores it.
- **Pose drift does the most damage.** The sensor data is perfect, but it is placed in the
  wrong spot, so walls get "smeared" and doubled (Figures 1 and 3). Its coverage goes *up*,
  because the drifted map paints voxels the drone never really saw. **Higher coverage does not
  mean a better map.**
- **Range bias erases the ground.** Readings that are 0.75 m too long land below the thin
  ground slab, so the map marks the ground as free. That is why its IoU falls so much while
  its phantom count stays small.
- **Blur does not affect the map yet,** because Phase 1 builds the map from range data only
  (see Figure 5 for what blur does to the image).
- **Clean IoU is about 0.52, not 1.0.** Some truly occupied voxels can never be seen (the
  inside of the building), and voxels that only partly touch an object can be "seen through".
  This is a known limit of voxel maps.

### Figures (in `experiments/outputs/`)

1. `fig1_map_filling_in.png`: a top-down slice of the map after 6, 12, 24 and 48 steps, clean vs. pose drift switched on at step 12.
2. `fig2_metrics_over_time.png`: coverage, IoU and phantom voxels over time for every degradation.
3. `fig3_final_maps_3d.png`: the final 3D maps, with correct voxels in blue and phantom voxels in orange.
4. `fig4_baselines.png`: fixed orbit vs. random walk.
5. `fig5_sensor_views.png`: the camera images, clean vs. blurred and sparse.

## Known simplifications

- Objects are boxes; the camera has no lens distortion or noise unless a degradation adds it.
- The baselines use the true scene to stay safe (a real planner must rely on its own map).
- Each degradation is tested at one moderate severity and one seed. More severities and
  seeds belong in the later evaluation.

## References (public)

- A. Hornung et al., "OctoMap: An efficient probabilistic 3D mapping framework based on octrees," *Autonomous Robots*, 2013. The source of the log-odds parameter values used here.
- J. Amanatides and A. Woo, "A fast voxel traversal algorithm for ray tracing," *Eurographics*, 1987.
- S. Thrun, W. Burgard and D. Fox, *Probabilistic Robotics*, MIT Press, 2005, ch. 9 (occupancy grid mapping).
