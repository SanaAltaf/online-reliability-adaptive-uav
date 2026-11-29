"""
calibration.py - learn what "normal" residual features look like, then score how unusual a frame is.

Plain-English summary
---------------------
Phase 2 showed that even clean frames disagree with the map a little (about
0.3 m), and every feature has its own normal level and spread. So "is this
frame unusual?" can only be answered relative to normal behaviour.

Calibration ("training") step: fly some CLEAN missions, collect the Phase 2
features, and for each feature store
  centre = the median value              (the typical value)
  spread = 1.4826 x the median absolute deviation from the median
           (a robust standard deviation; the 1.4826 makes it match the usual
           standard deviation for bell-shaped data, while a few odd frames
           can't inflate it)

Scoring step: for a new frame, each feature becomes a z-score
      z = (value - centre) / spread          ("how many spreads from normal")
and each SENSOR gets one anomaly score: the root-mean-square of its features'
z-scores. About 1 means "looks normal"; large values mean "looks unusual".

Which features belong to which sensor:
  range camera: median |residual|, mean signed residual, large-residual share,
                missing share, comparable share
  RGB camera:   colour residual, blur metric

Why the blur metric and not Phase 2's sharpness: sharpness is also low when a
perfectly sharp camera looks at something featureless (plain ground), so it
confused "blurry" with "nothing to see" and caused false alarms. The blur metric
is a ratio that doesn't depend on how much detail the scene has (see residuals.py).
"""

from dataclasses import dataclass

import numpy as np

SENSOR_FEATURES = {
    "range": ["median_abs_residual", "mean_signed_residual", "large_residual_fraction",
              "missing_fraction", "comparable_fraction"],
    "rgb": ["color_residual", "blur_metric"],
}
MIN_SPREAD = {  # floors, so a feature that never varies in training can't produce infinite z-scores
    "median_abs_residual": 0.02, "mean_signed_residual": 0.02, "large_residual_fraction": 0.01,
    "missing_fraction": 0.01, "comparable_fraction": 0.01, "color_residual": 0.002, "blur_metric": 0.01,
}


@dataclass
class Calibration:
    centre: dict   # feature name -> typical value
    spread: dict   # feature name -> robust standard deviation
    # Overlap check (real-data replay). If set and a frame's "map_coverage" (share of rays the current map
    # can predict) is below it, the range residuals have too little map to be judged: the range score is
    # NaN ("no evidence") instead of "anomalous". None = off (the simulator experiments).
    min_coverage: float = None

    @classmethod
    def fit(cls, feature_dicts):
        """Learn centre and spread of every feature from a list of clean frames' feature dicts."""
        centre, spread = {}, {}
        for names in SENSOR_FEATURES.values():
            for name in names:
                values = np.array([f.get(name, np.nan) for f in feature_dicts], dtype=float)
                values = values[np.isfinite(values)]
                centre[name] = float(np.median(values))
                mad = np.median(np.abs(values - centre[name]))
                spread[name] = max(1.4826 * float(mad), MIN_SPREAD[name])
        return cls(centre, spread)

    def z_scores(self, features):
        """z-score of every calibrated feature (NaN where the feature is missing)."""
        return {name: (features.get(name, np.nan) - self.centre[name]) / self.spread[name]
                for name in self.centre}

    def sensor_scores(self, features):
        """Anomaly score per sensor: RMS of its z-scores. NaN if none of its features are available."""
        z = self.z_scores(features)
        scores = {}
        for sensor, names in SENSOR_FEATURES.items():
            values = np.array([z[n] for n in names], dtype=float)
            values = values[np.isfinite(values)]
            scores[sensor] = float(np.sqrt(np.mean(values ** 2))) if values.size else np.nan
        if self.min_coverage is not None and features.get("map_coverage", 1.0) < self.min_coverage:
            scores["range"] = np.nan
        return scores


def clean_training_features(scene, trajectories, warmup_steps=16, occupied_threshold=0.0):
    """Fly each trajectory with clean sensors and return the features of every post-warm-up frame."""
    from experiments.mission import run_mission  # imported here to avoid a circular import

    features = []
    for poses in trajectories:
        result = run_mission(scene, poses, predict=True, occupied_threshold=occupied_threshold)
        features.extend(result.features[warmup_steps:])
    return features


if __name__ == "__main__":
    # Quick self-check: run `python -m models.calibration` from the repo root.
    from planner.baselines import fixed_orbit, random_trajectory
    from simulator.scene import Scene

    scene = Scene()
    train = [random_trajectory(scene, n_steps=96, seed=s) for s in (1, 2, 3, 4)]
    calib = Calibration.fit(clean_training_features(scene, train))
    print("Learned from 4 clean random-walk flights (seeds 1-4):")
    for name in calib.centre:
        print(f"  {name:<24} centre {calib.centre[name]:8.4f}   spread {calib.spread[name]:8.4f}")

    # Held-out check: a DIFFERENT trajectory (the orbit) and a different random seed, all clean.
    for label, poses in [("orbit (held out)", fixed_orbit(scene, n_steps=96, laps=2)),
                         ("random walk seed 101 (held out)", random_trajectory(scene, n_steps=96, seed=101))]:
        feats = clean_training_features(scene, [poses])
        scores = np.array([[calib.sensor_scores(f)[s] for s in ("range", "rgb")] for f in feats])
        print(f"{label}: median score range {np.nanmedian(scores[:, 0]):.2f}, rgb {np.nanmedian(scores[:, 1]):.2f} | "
              f"95th percentile range {np.nanpercentile(scores[:, 0], 95):.2f}, rgb {np.nanpercentile(scores[:, 1], 95):.2f}")
