# Online Reliability-Adaptive UAV Perception and Mapping

## Team Members

- Sana Altaf - project developer and repository maintainer

## Selected Track

**System Track - Autonomous UAV Perception and Planning**

## Abstract

Autonomous UAVs increasingly rely on multiple perception sources for mapping, navigation, and inspection, but real deployments can expose cameras and range sensors to blur, lighting changes, occlusion, packet loss, calibration errors, and other degradations. This project will implement an online reliability-adaptive perception and planning system that monitors agreement between expected and observed sensor measurements, maintains a structured occupancy representation, and modifies sensor fusion and motion planning when sensing quality changes. The initial implementation will use simulation and PX4 software-in-the-loop testing with RGB and depth or LiDAR-like observations, followed by Jetson Nano timing measurements and a small-drone demonstration if the available platform supports the required interfaces. The system will be evaluated against fixed-weight fusion, threshold-based sensor rejection, and geometry-only planning using mapping quality, failure response, path efficiency, safety, and computation metrics. The semester project emphasizes reproducible system integration, while its extended research direction will support a more rigorous journal study.

## Project Deliverables

- [Literature and State-of-the-Art Survey](literature_survey.md)
- [AI Novelty and Feasibility Audit](novelty_feasibility_audit.md)
- Private Canvas proposal containing the full technical plan

## Available Devices and Maintainers

| Device or resource | Planned role | Maintainer/status |
|---|---|---|
| NVIDIA Jetson Nano | Edge timing and selected online modules | Sana Altaf |
| Development computer | Simulation, logging, and offline analysis | Sana Altaf |
| Small research UAV | Initial indoor implementation | SJSU Aerospace; exact model and maintainer pending confirmation |
| Larger sensor-equipped UAV | Possible outdoor extension | SJSU Aerospace; exact platform, sensors, access, and maintainer pending confirmation |

## Public-Disclosure Scope

This public repository contains the material required for the course proposal. Detailed unpublished algorithmic design, experimental hypotheses, implementation code, and journal-specific research claims are intentionally reserved for the private Canvas proposal and faculty review.

## Current Status

Proposal and system-design phase. Hardware specifications will be updated after confirmation from SJSU Aerospace.

