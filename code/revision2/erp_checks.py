"""Picture-locked ERP statistics of the second revision (Results; Supplement S5).

Recomputes from participant-level tables:
    pre-onset amplitude (-200 to 0 ms, uncorrected), Self-paced versus Automatic,
        at the posterior-occipital cluster and over central sites
    half-peak latency of the P2-like positivity
and prints the stored group-level results:
    window means with and without baseline correction
    paired cluster-based permutation test (posterior cluster, 0-1000 ms)

Inputs
    data/revision/an6_preonset_subject_level.csv
    data/revision/erp_windows_baseline_corrected.csv, erp_windows_uncorrected.csv
    data/revision2/erp_half_peak_latency_by_subject.csv
    data/revision2/erp_paired_cluster_clusters.csv
The window and cluster tables need the EEG epochs to recompute
(code/revision2/from_recordings/analysis_20261219_erp_paired_cluster.py).

Condition codes: active = Self-paced, passive = Automatic.

Run from the repository root:
    python code/revision2/erp_checks.py
"""

from pathlib import Path

import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
RV, R2 = ROOT / "data/revision", ROOT / "data/revision2"


def paired(wide, label, unit):
    d = wide.active - wide.passive
    t = stats.ttest_rel(wide.active, wide.passive)
    print(
        f"{label}: Self-paced {wide.active.mean():.2f}, Automatic {wide.passive.mean():.2f} {unit}; "
        f"difference {d.mean():.2f}, t({len(d) - 1}) = {t.statistic:.2f}, p = {t.pvalue:.3f}, "
        f"dz = {d.mean() / d.std():.2f}"
    )


pre = pd.read_csv(RV / "an6_preonset_subject_level.csv", dtype={"sub": str})
for cluster in ["posterior_occipital", "central_motor"]:
    wide = pre[pre.cluster == cluster].pivot(index="sub", columns="condition", values="preonset_mean_uV")
    paired(wide, f"Pre-onset amplitude, {cluster}", "µV")

lat = pd.read_csv(R2 / "erp_half_peak_latency_by_subject.csv", dtype={"sub": str})
paired(lat.pivot(index="sub", columns="condition", values="early_lpp_rise50_latency_ms"),
       "Half-peak latency", "ms")

for name in ["baseline_corrected", "uncorrected"]:
    w = pd.read_csv(RV / f"erp_windows_{name}.csv")
    print(f"\nWindow means, {name} (Self-paced minus Automatic, µV)")
    print(w[["window_label", "mean_diff_uV", "ci95_low_uV", "ci95_high_uV", "t", "df", "p"]].round(3).to_string(index=False))

c = pd.read_csv(R2 / "erp_paired_cluster_clusters.csv")
print("\nPaired cluster-based permutation test (smallest cluster p per data set)")
print(c.loc[c.groupby("data").cluster_p.idxmin(), ["data", "start_ms", "end_ms", "cluster_p", "significant", "n_permutations"]].to_string(index=False))
