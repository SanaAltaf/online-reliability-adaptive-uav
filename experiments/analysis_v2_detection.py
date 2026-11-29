"""
analysis_v2_detection.py - Phase 2c: range-fault detection compared at EQUAL false-alarm rates.

No new runs. Uses the saved per-frame range trust (adaptive trust) and range weight (threshold rejection) of
the TEST runs in experiments/outputs/euroc_eval.pkl and real_eval.pkl.
    Positive frames: frames after the switch-on in runs with a range/pose fault (moderate severity).
    Negative frames: frames after warm-up in the clean test runs of the same method.
Adaptive trust gives a continuous score (1 - trust), so its whole detection-vs-false-alarm curve is known.
Threshold rejection saved only its accept/reject decision, so it is ONE point on that plot; its full curve
needs re-runs with scores saved (not done here). Reported:
    * rejection's operating point (false-alarm rate, detection rate);
    * adaptive's detection rate AT REJECTION'S false-alarm rate (like-for-like), and at 5 % false alarms;
    * adaptive's area under the curve.
Writes results/analysis_v2/detection_equal_fa.txt and detection_equal_fa.png.
"""

import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "analysis_v2"
FAULTS = ("Range bias", "Pose drift", "Time offset", "Sparse returns")
WARMUP = 10


def frames(runs, method, fault):
    pos, neg_t, neg_w = [], [], []
    for r in runs:
        if r["method"] != method:
            continue
        if r["degradation"] == "Clean":
            neg_t.append(r["trust_range"][WARMUP:]), neg_w.append(r["w_range"][WARMUP:])
        elif r["set"] == "paper" and r["degradation"] == fault and r["level"] == "moderate":
            pos.append((r["trust_range"][r["switch_on"]:], r["w_range"][r["switch_on"]:]))
    return pos, np.concatenate(neg_t), np.concatenate(neg_w)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    lines = ["RANGE-FAULT DETECTION AT EQUAL FALSE ALARMS (test runs; moderate severity)",
             "FA = share of clean frames flagged; DET = share of faulty frames flagged.", ""]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    for ax, (ds, pkl) in zip(axes, (("EuRoC", "euroc_eval.pkl"), ("TUM", "real_eval.pkl"))):
        runs = pickle.loads((ROOT / "experiments" / "outputs" / pkl).read_bytes())["runs"]
        lines.append(f"== {ds} ==")
        lines.append(f"{'fault':<16}{'rejection FA':>13}{'rejection DET':>15}{'adaptive DET @ same FA':>24}"
                     f"{'adaptive DET @ 5% FA':>22}{'adaptive area':>15}")
        for k, f in enumerate(FAULTS):
            pos_a, neg_a, _ = frames(runs, "Adaptive trust", f)
            pos_r, _, neg_r = frames(runs, "Threshold rejection", f)
            sa = np.concatenate([1 - neg_a, 1 - np.concatenate([p[0] for p in pos_a])])
            ya = np.concatenate([np.zeros(neg_a.size), np.ones(sum(p[0].size for p in pos_a))])
            ok = np.isfinite(sa)
            fpr, tpr, _ = roc_curve(ya[ok], sa[ok])
            auc = roc_auc_score(ya[ok], sa[ok])
            fa_r = float(np.mean(neg_r == 0.0))
            det_r = float(np.mean(np.concatenate([p[1] for p in pos_r]) == 0.0))
            at = lambda x: float(np.interp(x, fpr, tpr))
            lines.append(f"{f:<16}{fa_r:>13.1%}{det_r:>15.1%}{at(fa_r):>24.1%}{at(0.05):>22.1%}{auc:>15.3f}")
            ax.plot(fpr, tpr, lw=2, color=f"C{k}", label=f"{f} (adaptive, area {auc:.2f})")
            ax.plot([fa_r], [det_r], "o", ms=8, color=f"C{k}", mec="white", mew=2)
        ax.axvline(0.05, color="0.6", lw=1, ls="--")
        ax.set(title=f"{ds}: lines = adaptive trust, dots = threshold rejection", xlabel="false-alarm rate",
               ylabel="detection rate", xlim=(0, 1), ylim=(0, 1.02))
        ax.legend(fontsize=7, loc="lower right", frameon=False)
        ax.grid(alpha=0.25)
        lines.append("")
    lines.append("Rejection saved only its accept/reject decision, so it appears as a single point; its full curve "
                 "would need re-runs with scores saved.")
    fig.tight_layout()
    fig.savefig(OUT / "detection_equal_fa.png", dpi=160)
    text = "\n".join(lines)
    print(text)
    (OUT / "detection_equal_fa.txt").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
