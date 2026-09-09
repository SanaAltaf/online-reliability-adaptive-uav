# Literature and State-of-the-Art Survey

## Scope

This survey reviews recent work from 2023-2026 related to UAV reconstruction, active perception, uncertainty-aware view planning, multimodal fusion, and robotic fault diagnosis. The public summary establishes the surrounding state of the art without disclosing unpublished implementation details.

## Recent Work

| Year | Work | Main contribution | Relevance to this project |
|---:|---|---|---|
| 2025 | [DroneSplat: 3D Gaussian Splatting for Robust 3D Reconstruction from In-the-Wild Drone Imagery](https://openaccess.thecvf.com/content/CVPR2025/html/Tang_DroneSplat_3D_Gaussian_Splatting_for_Robust_3D_Reconstruction_from_In-the-Wild_CVPR_2025_paper.html) | Improves aerial 3D Gaussian reconstruction under dynamic distractors and limited viewpoints. | Establishes a recent aerial reconstruction reference and motivates robustness under difficult UAV observations. |
| 2024 | [GS-Planner: A Gaussian-Splatting-Based Planning Framework for Active High-Fidelity Reconstruction](https://arxiv.org/abs/2405.10142) | Combines online reconstruction assessment, informative view selection, and dynamically feasible planning. | Demonstrates that active reconstruction and trajectory planning are established research areas. |
| 2024 | [ActiveSplat: High-Fidelity Scene Reconstruction through Active Gaussian Splatting](https://arxiv.org/abs/2410.21955) | Integrates active exploration with Gaussian scene reconstruction. | Provides an important active-mapping baseline and shows that reconstruction alone is not sufficient novelty. |
| 2025 | [POp-GS: Next Best View in 3D Gaussian Splatting with P-Optimality](https://openaccess.thecvf.com/content/CVPR2025/html/Wilson_POp-GS_Next_Best_View_in_3D-Gaussian_Splatting_with_P-Optimality_CVPR_2025_paper.html) | Quantifies uncertainty and expected information gain for view selection in 3D Gaussian Splatting. | Supplies a principled uncertainty-based view-selection reference. |
| 2024 | [FisherRF: Active View Selection and Mapping with Radiance Fields Using Fisher Information](https://www.ecva.net/papers/eccv_2024/papers_ECCV/html/2130_ECCV_2024_paper.php) | Uses Fisher information to estimate view utility for active neural-field mapping. | Provides a modern information-gain baseline for active perception. |
| 2023 | [MetaBEV: Solving Sensor Failures for BEV Detection and Map Segmentation](https://openaccess.thecvf.com/content/ICCV2023/html/Ge_MetaBEV_Solving_Sensor_Failures_for_3D_Detection_and_Map_Segmentation_ICCV_2023_paper.html) | Improves camera-LiDAR BEV perception when one or more sensors are unavailable or degraded. | Shows that failure-tolerant multimodal fusion is already a significant research area. |
| 2025 | [ReliFusion: Reliability-Driven LiDAR-Camera Fusion for Robust 3D Object Detection](https://arxiv.org/abs/2502.01856) | Estimates modality confidence and adapts camera-LiDAR fusion under malfunction and degradation. | Motivates online reliability estimation while serving as a close adaptive-fusion comparison. |
| 2025 | [Fault Detection and Diagnosis Methodologies for Unmanned Aerial Vehicles: State of the Art](https://link.springer.com/article/10.1007/s10846-025-02267-8) | Reviews model-based, signal-based, knowledge-based, and data-driven UAV fault-diagnosis methods. | Establishes that prediction-residual fault detection is mature and cannot alone support a novelty claim. |
| 2026 | [Safe, Real-Time Active Model Discrimination and Fault Diagnosis for Nonlinear Systems via Differentiable Reachability](https://arxiv.org/abs/2606.19590) | Designs safe control actions that distinguish among competing nominal and faulty system models. | Demonstrates the importance of comparing against active, rather than only passive, fault-diagnosis strategies. |
| 2026 | [3D and 4D World Modeling: A Survey](https://arxiv.org/abs/2509.07996) | Surveys representations and predictive models for embodied 3D and 4D reasoning. | Clarifies the distinction between an occupancy map and a genuinely action-conditioned predictive world model. |

## Synthesis

The literature shows that several broad combinations are already crowded: UAV reconstruction, next-best-view selection, Gaussian-splatting-based mapping, camera-LiDAR fusion, and residual-based fault detection. Therefore, the project should not claim novelty merely from combining an occupancy map, multiple sensors, and a trajectory planner. Its semester implementation will instead emphasize a carefully evaluated reliability-adaptive system, clear comparisons with simple baselines, and evidence that adaptation improves mapping or navigation under controlled sensor degradation. The exact journal-oriented mechanism and experimental hypotheses are documented privately for faculty review.

## Review Status

Peer-reviewed conference and journal papers are prioritized above. Recent arXiv preprints are included where they represent rapidly developing 2025-2026 research directions; their publication status should be rechecked before final manuscript submission.

