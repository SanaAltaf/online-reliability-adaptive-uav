"""
analysis_v2_stats.py - Phase 2a: a small, fixed set of main comparisons with honest statistics.

No new runs: reads experiments/outputs/euroc_eval.pkl, real_eval.pkl and (if present)
results/closed_loop_baselines_v2/runs/. Writes results/analysis_v2/main_comparisons.txt.

Main comparisons (fixed in results/analysis_v2/main_comparisons.yaml BEFORE any new TUM sequence is run):
    adaptive trust minus threshold rejection (the strongest existing baseline), primary map metric,
    for range bias, pose drift and time offset at moderate severity, on EuRoC, TUM and closed loop.
    = 9 tests; Holm correction over these 9 only. Every other test in the older reports is exploratory.

Why the unit is the flight / sequence: repeats of one flight share a recording, so they are not
independent. Three views of each comparison:
    * mixed-effects model: difference = mean + flight effect + noise (random intercept per flight);
      its p-value is the one Holm-corrected (stated in advance).
    * two-level bootstrap 95% interval: resample flights, then repeats within each chosen flight.
    * sign agreement: how many flights / sequences have a positive mean difference.
Closed loop: each test start is its own independent flight, so it is a plain paired test (Wilcoxon) and
a one-level bootstrap.
"""

import pickle
import warnings
from pathlib import Path

import numpy as np
import statsmodels.formula.api as smf
import pandas as pd
import yaml

from experiments.stats import holm, wilcoxon_p

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "analysis_v2"
FAULTS = ("Range bias", "Pose drift", "Time offset")
A, B = "Adaptive trust", "Threshold rejection"


def replay_pairs(pkl, unit, metric):
    runs = pickle.loads((ROOT / "experiments" / "outputs" / pkl).read_bytes())["runs"]
    out = {}
    for f in FAULTS:
        idx = {}
        for r in runs:
            if r["set"] == "paper" and r["degradation"] == f and r["level"] == "moderate" and r["method"] in (A, B):
                idx.setdefault((r[unit], r["rep"]), {})[r["method"]] = r[metric]
        out[f] = pd.DataFrame([{"unit": u, "rep": rep, "diff": v[A] - v[B]} for (u, rep), v in idx.items()
                               if A in v and B in v])
    return out


def closed_pairs():
    runs_dir = ROOT / "results" / "closed_loop_baselines_v2" / "runs"
    if not runs_dir.exists():
        return None
    runs = [pickle.loads(p.read_bytes()) for p in runs_dir.glob("test__*.pkl")]
    if not runs:
        return None
    out = {}
    for f in FAULTS:
        idx = {}
        for p, r in zip(runs_dir.glob("test__*.pkl"), runs):
            system = "adaptive" if "adaptive" in p.name else "rejection" if "rejection" in p.name else None
            if system and r["degradation"] == f:
                idx.setdefault(r["start"], {})[system] = r["iou"]
        df = pd.DataFrame([{"unit": s, "rep": 0, "diff": v["adaptive"] - v["rejection"]} for s, v in idx.items()
                           if len(v) == 2])
        if len(df) < 16:
            return None  # not finished yet
        out[f] = df
    return out


def two_level_bootstrap(df, n_boot=10_000, seed=0):
    rng = np.random.default_rng(seed)
    groups = [g["diff"].to_numpy() for _, g in df.groupby("unit")]
    means = np.empty(n_boot)
    for b in range(n_boot):
        chosen = rng.integers(len(groups), size=len(groups))
        means[b] = np.mean([rng.choice(groups[c], size=len(groups[c])).mean() for c in chosen])
    return np.percentile(means, [2.5, 97.5])


def mixed_model(df):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = smf.mixedlm("diff ~ 1", df, groups=df["unit"]).fit(reml=True)
    return float(fit.params["Intercept"]), float(fit.bse["Intercept"]), float(fit.pvalues["Intercept"])


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    datasets = {"EuRoC (laser-scan IoU)": replay_pairs("euroc_eval.pkl", "flight", "scan_iou"),
                "TUM (reference-map IoU)": replay_pairs("real_eval.pkl", "sequence", "iou")}
    cl = closed_pairs()
    rows = []
    for name, per_fault in datasets.items():
        for f, df in per_fault.items():
            m, se, p = mixed_model(df)
            lo, hi = two_level_bootstrap(df)
            unit_means = df.groupby("unit")["diff"].mean()
            rows.append({"dataset": name, "fault": f, "n_units": df["unit"].nunique(), "n_pairs": len(df),
                         "mean": m, "lo": lo, "hi": hi, "p": p, "test": "mixed model",
                         "agree": f"{int((unit_means > 0).sum())}/{len(unit_means)} positive",
                         "units": ", ".join(f"{'_'.join(u.split('_')[:2])} {v:+.3f}" for u, v in unit_means.items())})
    if cl is not None:
        for f, df in cl.items():
            d = df["diff"].to_numpy()
            rng = np.random.default_rng(0)
            boots = [rng.choice(d, size=d.size).mean() for _ in range(10_000)]
            rows.append({"dataset": "Closed loop (final IoU)", "fault": f, "n_units": len(d), "n_pairs": len(d),
                         "mean": float(d.mean()), "lo": np.percentile(boots, 2.5), "hi": np.percentile(boots, 97.5),
                         "p": wilcoxon_p(d, np.zeros_like(d)), "test": "Wilcoxon",
                         "agree": f"{int((d > 0).sum())}/{len(d)} positive", "units": ""})
    padj = holm([r["p"] for r in rows])
    lines = ["MAIN COMPARISONS (fixed in advance): adaptive trust minus threshold rejection, moderate severity.",
             "Positive = adaptive better. Holm correction over these comparisons only; all other tests are exploratory.",
             "Unit of analysis = flight / sequence (replay) or test start (closed loop).", ""]
    if cl is None:
        lines.append("Closed loop: not available yet (Phase 1 still running); Holm is over the replay rows only.\n")
    lines.append(f"{'dataset':<26}{'fault':<13}{'units':>6}{'pairs':>6}{'mean':>9}  {'95% interval':<20}"
                 f"{'test':<12}{'p':>8}{'Holm p':>8}  sign agreement")
    for r, pa in zip(rows, padj):
        lines.append(f"{r['dataset']:<26}{r['fault']:<13}{r['n_units']:>6}{r['n_pairs']:>6}{r['mean']:>+9.3f}  "
                     f"[{r['lo']:+.3f}, {r['hi']:+.3f}]    {r['test']:<12}{r['p']:>9.3g}{pa:>9.3g}  {r['agree']}")
    lines.append("\nPer-flight / per-sequence mean differences:")
    for r in rows:
        if r["units"]:
            lines.append(f"  {r['dataset']:<26}{r['fault']:<13}{r['units']}")
    lines.append("\nCaveats: with 2 TUM sequences (4 EuRoC flights) the flight-to-flight variance is estimated from very "
                 "few groups, so the mixed-model p-value is optimistic there; the two-level bootstrap interval with "
                 "2 groups can only take a few distinct values. Treat TUM as indicative until more sequences are run.")
    text = "\n".join(lines)
    print(text)
    (OUT / "main_comparisons.txt").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
