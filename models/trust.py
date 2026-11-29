"""
trust.py - a per-sensor trust score that changes gradually over time.

Plain-English summary
---------------------
Each sensor is assumed to be in one of two hidden states: HEALTHY or DEGRADED.
We can't see the state directly; we only see the anomaly score from
calibration.py each frame. A small two-state Bayesian filter (a two-state
Hidden Markov Model, HMM) keeps track of

      trust = probability that the sensor is healthy right now.

Each frame has two steps:
  1. Predict: sensors rarely change state, so trust drifts only slightly
     (healthy stays healthy with probability 0.97 per frame; a degraded sensor
     recovers with probability 0.05 per frame).
  2. Update (Bayes' rule): how likely is today's anomaly score if the sensor
     is healthy vs. degraded?
        healthy  -> scores near 1 are likely      (bell curve, width 1.5)
        degraded -> scores spread widely, up to large values (bell curve, width 6)
     The ratio of these two likelihoods is CAPPED at 10. So one strange frame can
     lower trust a lot, but not to zero; it takes a few consistent frames.
If a frame is missing (dropped, or no comparable pixels), only step 1 happens.

Ablation without temporal smoothing (Phase 5): with memory=False the filter forgets
the previous frame. Every frame starts again from the filter's long-run share of
healthy time (p_recover / (p_recover + 1 - p_stay_healthy) = 0.625) and only step 2
happens, with the same likelihoods and the same cap. Trust then follows each frame's
score directly: it can only fall to about 0.14 and jumps straight back after one
normal frame.

Fusion weight: the map uses  weight = W_MIN + (1 - W_MIN) * trust,  so a
distrusted sensor still contributes a little (W_MIN = 0.1) and can be
"re-trusted" once its readings look normal again.
"""

import numpy as np

W_MIN = 0.1


def _half_normal_pdf(x, width):
    return np.exp(-0.5 * (x / width) ** 2) / width


class TrustFilter:
    def __init__(self, p_stay_healthy=0.97, p_recover=0.05, healthy_width=1.5, degraded_width=6.0,
                 max_likelihood_ratio=10.0, initial_trust=0.95, memory=True):
        self.p_stay_healthy = p_stay_healthy
        self.p_recover = p_recover
        self.healthy_width = healthy_width
        self.degraded_width = degraded_width
        self.max_lr = max_likelihood_ratio
        self.trust = initial_trust
        self.memory = memory
        self.prior = p_recover / (p_recover + 1 - p_stay_healthy)  # long-run share of time healthy

    def predict(self):
        """Step 1: let the state possibly change since the last frame (memoryless: reset to the prior)."""
        if not self.memory:
            self.trust = self.prior
            return self.trust
        self.trust = self.trust * self.p_stay_healthy + (1 - self.trust) * self.p_recover
        return self.trust

    def update(self, score):
        """Steps 1 + 2 for one frame with anomaly `score` (NaN = no evidence, predict only)."""
        self.predict()
        if not np.isfinite(score):
            return self.trust
        p_healthy = _half_normal_pdf(score, self.healthy_width)
        p_degraded = _half_normal_pdf(score, self.degraded_width)
        # Likelihood ratio = how much more this score favours "degraded" than "healthy", capped both ways.
        ratio = np.clip(p_degraded / max(p_healthy, 1e-300), 1 / self.max_lr, self.max_lr)
        self.trust = self.trust / (self.trust + (1 - self.trust) * ratio)
        return self.trust


def fusion_weight(trust, w_min=W_MIN):
    """Map trust (0..1) to the weight used for map updates (w_min..1)."""
    return w_min + (1 - w_min) * trust


if __name__ == "__main__":
    # Quick self-check: run `python -m models.trust` from the repo root.
    sequences = {
        "all normal (score 1)      ": [1.0] * 10,
        "one odd frame (score 8)   ": [1.0] * 4 + [8.0] + [1.0] * 5,
        "fault from frame 5 (8)    ": [1.0] * 4 + [8.0] * 6,
        "fault, then recovery      ": [8.0] * 4 + [1.0] * 6,
        "no evidence (NaN)         ": [np.nan] * 10,
    }
    for name, scores in sequences.items():
        f = TrustFilter()
        trusts = [f.update(s) for s in scores]
        print(f"{name} trust: " + " ".join(f"{t:.2f}" for t in trusts))
