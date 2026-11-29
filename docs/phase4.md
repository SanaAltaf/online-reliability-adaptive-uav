# Phase 4: Next-Best-View Planning with an Energy Budget

Until now every flight path was fixed before take-off. In Phase 4 the drone **decides each move
while flying**, using only its own map: where to go next *and* which way to look, while keeping
track of how much battery energy each move costs. Flights end when a 20 kJ budget is used up.

```
map (Phases 1-3) ──► safe candidate views ──► score: information gain × energy discount ──► fly first move ──► new frame ──► map ...
                     (position + heading)     (look 2 moves ahead)
```

## New terms

| Term | Meaning |
|---|---|
| NBV | Next-best-view: choosing the next sensor pose that is expected to teach the map the most |
| Closed loop | The planner's next decision depends on what the drone has just observed |
| Receding horizon | Plan a few moves ahead, fly only the first one, then plan again |
| Entropy | Uncertainty of a voxel, in bits: 1 bit = unknown (p = 0.5), near 0 = sure |
| Information gain | How much a view is expected to reduce the map's total entropy |
| Frontier | A known-free voxel next to unknown space: the edge of what has been explored |
| Momentum theory | Basic rotor physics that gives the power needed to hover |
| Figure of merit (FoM) | Rotor efficiency: ideal hover power ÷ real hover power (about 0.6) |
| λ (lambda) | Energy weight: how strongly the planner prefers cheap moves (per joule) |
| Dijkstra | A classic shortest-path algorithm; here, the shortest *safe* route through the map |

## Files

| File | What it does, in plain English |
|---|---|
| `planner/energy.py` | Battery cost of a move. Hover power from momentum theory (141 W for a 1.5 kg quadrotor with 24 cm propellers); a move costs hover power × time (flying, climbing and turning happen together, plus 1 s to capture a frame) plus the extra work of climbing. |
| `planner/candidates.py` | The 49 nearby positions × 8 headings the planner can choose from, and the **map-based safety check**: a move is allowed only if every point on it stays at least 0.75 m (plus one voxel diagonal, to be safe) from anything the map thinks is occupied *or has never seen*. A small bubble around take-off is assumed free. If new map information leaves the drone already "too close", it may still move as long as it never gets closer (escape rule). Also finds shortest safe routes (Dijkstra). |
| `planner/information_gain.py` | Expected entropy reduction of a view, computed for hundreds of views at once with numpy. The sensor's own voxel is skipped and each voxel counts once per view. The fusion weight enters the formula, so a distrusted sensor is expected to teach the map less. |
| `planner/nbv.py` | The NBV planner. Scores views by gain × exp(−λ × energy), looks 2 moves ahead, flies the first. When nothing nearby is worth looking at, it picks the best reachable viewpoint on a 2 m lattice (by gain and the energy to get there) and follows the shortest safe route to it. The **trust-aware** version uses the range camera's current fusion weight in the gain, and widens the safety margin by up to 0.5 m as range trust falls. |
| `planner/frontier.py` | Baseline: fly toward the nearest frontier and look at it (Yamauchi, 1997). |
| `planner/baselines.py` | Gains `FollowPath` (flies a pre-planned path such as the orbit in the closed loop) and `RandomSafeMoves` (random moves among the map-safe candidates; a fair random baseline). |
| `experiments/mission.py` | The per-frame work moved into a `Mapper` class (results unchanged). New `run_closed_loop`: asks the planner for each move, charges its energy, moves the TRUE drone by the planned change in position (so pose-estimate errors shift the real path, as on a real drone), and records the true distance to the nearest object. |
| `simulator/scene.py` | Gains `clearance()`: true distance to the nearest object, used only to *measure* safety. |
| `experiments/run_phase4.py` | Tuning, then 210 test flights in parallel. Prints the tables and saves Figures 11–13. |
| `tests/test_planner.py` | 20 new tests (74 in total). |

## How the evaluation stays honest

- **Tuning** uses 4 tuning start positions only: the energy weight λ (rule fixed in advance:
  best mean IoU at 10 and 20 kJ; near-ties within 0.01 go to the larger λ) and the adaptive-trust
  calibration (clean flights of the random, frontier and NBV planners).
- **Testing** uses 5 *different* start positions. Every system flies clean and with each of the
  6 degradations switched on at step 20.
- The orbit is a pre-planned path checked against the true scene (privileged knowledge), and it is
  the same path from every start. All other planners rely on the drone's own map only.

## Results

### Choosing the energy weight λ (tuning starts, clean)

| λ (per joule) | IoU at 10 kJ | IoU at 20 kJ |
|---:|---:|---:|
| 0 | 0.581 | 0.697 |
| 0.0005 | 0.578 | 0.694 |
| **0.001 (chosen)** | 0.571 | 0.690 |
| 0.002 | 0.473 | 0.621 |

Up to 0.001 the energy term costs almost nothing, and above that it hurts. The reason is the
physics: a multirotor burns hover power the whole time, so every move costs at least 141 J and
candidate moves differ by only about 4×. Once there is a hard battery budget, preferring cheap
moves adds little. An "information per joule" objective (gain ÷ energy) was also tried during
development and was clearly worse (IoU 0.64 vs. 0.70): it prefers cheap hover-and-turn views
over moves that reveal more.

### Clean sensors (5 held-out test starts, 20 kJ each)

| System | IoU 10 kJ | IoU 20 kJ | Coverage 20 kJ | kJ to 60% coverage | Closest approach |
|---|---:|---:|---:|---:|---:|
| Orbit (pre-planned, privileged) | 0.519 | 0.519 | 0.748 | 3.9 (5/5 starts) | 0.90 m |
| Random (map-safe) | 0.441 | 0.557 | 0.733 | 7.9 (4/5) | 1.57 m |
| Frontier | 0.346 | 0.392 | 0.629 | 4.3 (2/5) | 1.64 m |
| **NBV** (geometry, adaptive fusion) | **0.565** | **0.689** | **0.904** | 5.2 (5/5) | 1.49 m |

- **NBV maps the most with the same energy:** final IoU 0.69 vs. 0.56 (random) and 0.52 (orbit),
  and it observes 90% of the world.
- **The orbit is fastest at first** (60% coverage in 3.9 kJ) but stops improving after one lap,
  because it keeps seeing the same things (Figure 12).
- **Frontier exploration is weak in 3D here:** many frontier voxels sit where this camera can never
  see them (straight up near the ceiling, low behind obstacles), and it wastes steps on them.
- No collisions and no close approaches with clean sensors. Planning takes a median of 0.7 s per
  step on this PC (95th percentile 2.1 s). This matters for the Jetson Nano later.

### Under degradation (switched on at step 20)

**Final occupied IoU** (higher is better; orbit, random and frontier all use adaptive fusion):

| Condition | Orbit | Random | Frontier | NBV + equal | **NBV + adaptive** | NBV trust-aware + adaptive |
|---|---:|---:|---:|---:|---:|---:|
| Clean | 0.519 | 0.557 | 0.392 | 0.673 | **0.689** | 0.684 |
| Blur | 0.519 | 0.557 | 0.392 | 0.673 | **0.689** | 0.684 |
| Range bias | **0.532** | 0.455 | 0.348 | 0.386 | 0.480 | 0.443 |
| Sparse returns | 0.495 | 0.475 | 0.365 | **0.660** | 0.562 | 0.503 |
| Dropped frames | 0.513 | 0.564 | 0.397 | 0.640 | **0.656** | 0.639 |
| Pose drift | 0.521 | 0.460 | 0.393 | 0.537 | **0.608** | 0.583 |
| Time offset | 0.455 | 0.319 | 0.251 | 0.398 | **0.536** | 0.513 |

**Phantom voxels:** pose drift 404 (NBV + equal) → 87 (NBV + adaptive); time offset 83 → 7.

**Safety:** closest TRUE approach to any object over 5 starts (required margin 0.75 m), and collisions:

| Condition | Orbit | Random | Frontier | NBV + equal | NBV + adaptive | NBV trust-aware |
|---|---:|---:|---:|---:|---:|---:|
| Clean | 0.90 | 1.57 | 1.64 | 1.33 | 1.49 | 1.41 |
| Pose drift | **0.23** | 1.48 | 0.74 | 1.16 | 1.45 | 1.47 |
| Time offset | 0.90 | 0.56 (1 hit) | 1.67 | 0.32 (**3 hits**) | 0.77 (1 hit) | 0.38 (1 hit) |

### What the results show

- **Closed-loop planning makes sensor faults more dangerous.** A planner that trusts its map flies
  wherever the map says is free. Under **time offset** the drone moves 1–2 m and turns up to 45°
  per step. Data that are 3 steps old are then placed at the wrong position and heading, so the
  map most likely shows free space where an object really is. 6 of the 210 flights hit something,
  all under time offset. The pre-planned orbit never collides there, but under pose drift it
  passes 0.23 m from an object, because it follows its *believed* path.
- **Adaptive fusion (Phase 3) helps the closed loop** under range bias (+0.09 IoU), pose drift
  (+0.07) and time offset (+0.14). It also cuts phantom voxels by about 80–90% and collisions from
  3 to 1. As in Phase 3, it **hurts under sparse returns** (0.66 → 0.56): unusual frames are not
  wrong frames.
- **The pre-planned orbit is the most robust to range bias** (0.53), because its path doesn't
  depend on the corrupted map. Every map-based planner is misled by a biased map.
- **The simple trust-aware planner did *not* help.** Using the trust-based weight in the gain and
  widening the margin as trust falls was slightly worse than plain NBV with adaptive fusion in
  every condition, and did not prevent the time-offset collision. Two reasons:
  - scaling every view's gain by the same weight barely changes which view is best;
  - a wider margin cannot help when the map itself puts the obstacle in the wrong place,
    especially when trust has already recovered (Phase 3, Figure 10).

  Simply discounting an unreliable sensor is not enough to keep a closed-loop planner safe.

### Figures (in `experiments/outputs/`)

11. `fig11_planner_paths.png`: top view of where each planner flew from the same start (clean).
12. `fig12_map_quality_vs_energy.png`: IoU and coverage against energy used, clean sensors.
13. `fig13_degraded_systems.png`: final IoU and closest true approach for every system and condition.

## Bugs found while building (and fixed)

| Symptom | Cause | Fix |
|---|---|---|
| NBV hovered and spun on the spot for 90 steps | The gain counted the viewpoint's *own* voxel, and voxels next to it, once per ray (48×). The drone never lands exactly there, so that gain never arrived. | Skip the sensor's own voxel; count each voxel once per view |
| Expected gains below zero | The simple sensor model plus the log-odds limits | Floor each voxel's gain at 0 |
| Drone stuck forever after some map updates | Its own position had become "too close" to something, so every move failed the check at its start | Escape rule: moving is allowed if it never gets closer |
| Local NBV trapped in an explored corner | It can only see 2 m ahead | Global step: best reachable viewpoint via the shortest safe route |
| Frontier planner bounced between two targets | It re-chose the nearest target every step | Commit to a target; give up after 3 steps without progress |
| Adaptive trust raised false alarms on clean NBV flights | Calibrated on random walks, which look different | Calibrate on clean flights of the Phase 4 planners (tuning starts only) |

## Known simplifications

- One scene, 5 test starts, one severity per degradation, one 20 kJ budget.
- The energy model ignores wind, acceleration and battery voltage sag, and charges forward flight
  at hover power.
- Planning time is measured in Python on a desktop CPU; the Jetson Nano will be slower.
- A collision is detected from the true path, but the drone has no collision-avoidance reflex
  beyond its map. A real system would add a reactive safety layer (e.g. the flight controller's
  obstacle stop).

## References (public)

- A. Bircher, M. Kamel, K. Alexis, H. Oleynikova and R. Siegwart, "Receding horizon 'next-best-view'
  planner for 3D exploration," *ICRA*, 2016.
- J. Delmerico, S. Isler, R. Sabzevari and D. Scaramuzza, "A comparison of volumetric information gain
  metrics for active 3D object reconstruction," *Autonomous Robots*, 2018.
- S. Isler, R. Sabzevari, J. Delmerico and D. Scaramuzza, "An information gain formulation for active
  volumetric 3D reconstruction," *ICRA*, 2016.
- J. G. Leishman, *Principles of Helicopter Aerodynamics*, 2nd ed., Cambridge University Press, 2006.
- M. Selin, M. Tiger, D. Duberg, F. Heintz and P. Jensfelt, "Efficient autonomous exploration planning
  of large-scale 3-D environments," *IEEE Robotics and Automation Letters*, 2019.
- B. Yamauchi, "A frontier-based approach for autonomous exploration," *IEEE CIRA*, 1997.
