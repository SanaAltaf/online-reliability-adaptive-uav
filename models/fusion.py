"""
fusion.py - five ways to decide how much each sensor's frame should change the map.

Plain-English summary
---------------------
Every step, a "fusion policy" looks at the frame's residual features (Phase 2)
and returns two weights between 0 and 1: one for the range camera (scales the
occupancy-map update) and one for the RGB camera (scales the colour-map update).

  EqualWeight         Always 1. What Phases 1 and 2 did: trust everything.
  ThresholdRejection  Weight 0 if the sensor's anomaly score is above a threshold
                      (learned from clean flights), otherwise 1. Simple and common.
  StaticWeight        A fixed weight chosen offline, never changed during flight.
  AdaptiveTrust       The Phase 3 method: a trust filter per sensor (trust.py),
                      weight = W_MIN + (1 - W_MIN) * trust.
                      AdaptiveTrust(calibration, memory=False) is the Phase 5 ablation
                      without temporal smoothing: every frame is judged on its own.
  Oracle              Cheats: it is TOLD which sensors the active degradation affects,
                      and gives them weight W_MIN. Not a real method; it shows roughly
                      how well "knowing the truth" would do.

Each policy returns a dict: w_range, w_rgb, trust_range, trust_rgb (trust is NaN
for policies that don't estimate it).
"""

import numpy as np

from models.trust import W_MIN, TrustFilter, fusion_weight

SENSORS = ("range", "rgb")

# Which sensor's data each degradation corrupts (used only by the Oracle).
AFFECTS = {
    "blur_sigma": ("rgb",),
    "sparse_fraction": ("range",),
    "range_bias": ("range",),
    "pose_drift_std": ("range", "rgb"),     # the pose is shared, so both sensors' data land in the wrong place
    "time_offset_steps": ("range", "rgb"),  # both sensors' data are paired with the wrong pose
    "drop_prob": (),                        # a dropped frame never reaches the map anyway
    "exposure_gain": ("rgb",),              # Phase 5: low light / overexposure
    "pixel_noise_std": ("rgb",),
}


def _output(w, trust=None):
    trust = trust or {s: np.nan for s in SENSORS}
    return {"w_range": w["range"], "w_rgb": w["rgb"],
            "trust_range": trust["range"], "trust_rgb": trust["rgb"]}


class EqualWeight:
    name = "Equal weight"

    def step(self, step, features):
        return _output({"range": 1.0, "rgb": 1.0})


class StaticWeight:
    name = "Static weight"

    def __init__(self, w_range=1.0, w_rgb=1.0):
        self.w = {"range": w_range, "rgb": w_rgb}

    def step(self, step, features):
        return _output(self.w)


class ThresholdRejection:
    name = "Threshold rejection"

    def __init__(self, calibration, thresholds):
        self.calibration = calibration
        self.thresholds = thresholds  # sensor -> anomaly score above which the frame is rejected

    def step(self, step, features):
        if features is None:
            return _output({"range": 1.0, "rgb": 1.0})
        scores = self.calibration.sensor_scores(features)
        w = {s: 0.0 if np.isfinite(scores[s]) and scores[s] > self.thresholds[s] else 1.0 for s in SENSORS}
        return _output(w)


class AdaptiveTrust:
    name = "Adaptive trust"

    def __init__(self, calibration, w_min=W_MIN, **filter_options):
        if filter_options.get("memory") is False:
            self.name = "Adaptive, no smoothing"
        self.calibration = calibration
        self.w_min = w_min  # weight floor (sensitivity check: run_euroc_wmin)
        self.filters = {s: TrustFilter(**filter_options) for s in SENSORS}

    def step(self, step, features):
        scores = self.calibration.sensor_scores(features) if features is not None else {}
        trust = {s: self.filters[s].update(scores.get(s, np.nan)) for s in SENSORS}
        return _output({s: fusion_weight(trust[s], self.w_min) for s in SENSORS}, trust)


class Oracle:
    name = "Oracle"

    def __init__(self, degradation_config, w_min=W_MIN):
        self.w_min = w_min
        affected = set()
        for field, sensors in AFFECTS.items():
            value = getattr(degradation_config, field)
            if (value != 1.0) if field == "exposure_gain" else value:  # exposure is off at 1, the rest at 0
                affected.update(sensors)
        self.affected = affected
        self.start = degradation_config.start_step

    def step(self, step, features):
        active = step >= self.start
        trust = {s: 0.0 if (active and s in self.affected) else 1.0 for s in SENSORS}
        return _output({s: self.w_min if trust[s] == 0.0 else 1.0 for s in SENSORS}, trust)


def score_thresholds(calibration, clean_features, percentile=99.0):
    """Per-sensor anomaly-score threshold: the given percentile of scores on clean training frames."""
    scores = [calibration.sensor_scores(f) for f in clean_features]
    return {s: float(np.nanpercentile([sc[s] for sc in scores], percentile)) for s in SENSORS}


class HybridGate(AdaptiveTrust):
    """v2: adaptive trust, but the weight is 0 whenever trust is below `gate` (soft weighting + a hard cut).

    gate = 0 behaves exactly like AdaptiveTrust. Tuned on calibration data only (experiments/run_hybrid_v2.py)."""
    name = "Hybrid gate"

    def __init__(self, calibration, w_min=W_MIN, gate=0.3, **filter_options):
        super().__init__(calibration, w_min=w_min, **filter_options)
        self.name = "Hybrid gate"
        self.gate = gate

    def step(self, step, features):
        out = super().step(step, features)
        for s in SENSORS:
            if np.isfinite(out[f"trust_{s}"]) and out[f"trust_{s}"] < self.gate:
                out[f"w_{s}"] = 0.0
        return out
