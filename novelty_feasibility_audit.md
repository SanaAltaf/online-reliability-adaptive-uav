# AI Novelty and Feasibility Audit

## AI Critique Summary

An AI-assisted literature audit found that the broad proposal - multimodal UAV mapping with online sensor-reliability weighting and informative trajectory planning - is technically meaningful but is not automatically novel. Active mapping, uncertainty-based next-best-view selection, camera-LiDAR fusion, sensor-failure handling, prediction-residual monitoring, and continuous trajectory optimization all have substantial prior work. A publication claim based only on assembling these components would face a significant incremental-contribution objection.

The recommended response is to treat the semester deliverable as a rigorous system implementation and evaluation, not to overstate novelty. The implementation must show that reliability adaptation changes a consequential outcome such as occupancy accuracy, navigation safety, coverage, or mission efficiency. Any later journal paper will require a narrower methodological claim, careful controls for alternative causes of sensor disagreement, and substantially broader validation than the initial course demonstration.

## Red-Ocean Risks

| Area | Crowding risk | Project response |
|---|---:|---|
| Generic UAV object detection or mapping | Very high | Not used as the main contribution |
| UAV 3D reconstruction or Gaussian splatting | High | Treated as background or optional representation |
| Next-best-view planning alone | High | Used as a baseline capability, not a novelty claim |
| RGB-LiDAR or RGB-thermal fusion alone | High | Sensors are implementation resources, not the claimed invention |
| Residual-based failure detection alone | High | Compared with simple threshold and static-reliability baselines |
| Jetson deployment alone | Moderate | Reported as system evidence rather than algorithmic novelty |
| Reliability-aware closed-loop UAV behavior | Moderate | Retained as the broader research area for controlled evaluation |

## Feasibility Assessment

The initial system is feasible if implementation is staged:

1. Begin in simulation with RGB and depth or LiDAR-like sensing.
2. Implement a structured occupancy map and expected-observation calculation.
3. Add lightweight online reliability estimation without retraining a neural network during flight.
4. Compare equal-weight fusion, threshold rejection, static reliability, and adaptive reliability.
5. Connect the selected planner to PX4 software-in-the-loop.
6. Measure selected modules on the Jetson Nano.
7. Attempt a small-drone demonstration only after simulation is stable and the flight interface is confirmed.

Using all three physical modalities and a larger outdoor UAV is not required for the initial course milestone. Those activities belong to the extended journal-validation phase.

## Minimum Success Criteria

- The complete perception-to-planning loop runs repeatedly without manual intervention in simulation.
- Controlled degradation is detected with measurable accuracy and bounded response delay.
- Adaptive fusion improves at least one task-level outcome over equal-weight and threshold baselines.
- The planner respects obstacle and motion constraints in the tested environment.
- Timing, memory usage, and failure cases are reported honestly.
- Results are reproducible through documented configurations and fixed experimental seeds.

## Publication Assessment

The semester implementation can establish a strong technical foundation and potentially support a workshop or preliminary paper. A defensible journal submission will additionally require a precise methodological contribution, held-out degradation tests, confounder analysis, repeated experiments across multiple environments, ablations, and real-UAV validation. The public repository intentionally omits the unpublished journal mechanism while the work is under development.

