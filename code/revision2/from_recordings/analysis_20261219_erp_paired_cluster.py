# Paired cluster-based permutation test of the picture-locked ERP (Supplement S5).
# Produces: data/revision2/erp_paired_cluster_clusters.csv, erp_paired_cluster_window_tests.csv
# Needs the raw recordings, EEG epochs or stimulus files, which are not in this repository.
# Kept as documentation of how the tables above were derived. It ran in the lab's project
# folder as code/analysis_20261219_erp_paired_cluster.py; its paths refer to that layout.
"""
2026-12-19 Paired cluster-based permutation test of the picture-locked ERP.

Why
---
Methods and Supplement S5 describe a cluster-based permutation t-test over the
posterior cluster from 0 to 1000 ms. The archived group code
(analysis/06_group_erp_analysis.py, run_cluster_permutation) instead passed the two
condition arrays to MNE's independent-samples F test over all EEG channels and the
full epoch, which ignores the within-participant pairing and returned no cluster
(manuscript/revision-2/statistics-audit.md, section 1).

What
----
Self-paced minus Automatic participant difference waveforms at the eight
posterior-occipital electrodes, 0-1000 ms; one-sample t statistic, two-sided,
cluster-forming threshold p < .05, 5000 sign-flip permutations, MNE spatial
adjacency, seed 2026. Run twice:

    baseline_corrected  the saved picture-onset epochs (as in Figure 3)
    uncorrected         the same retained events re-epoched from the cleaned
                        continuous recording with baseline=None (as in
                        code/analysis_20260522_wave1_erp_an6_preonset_baseline.py)

Outputs: results/erp_paired_cluster_20261219/
    clusters.csv        every cluster with its extent and cluster-level p
    window_tests.csv    paired t tests of the three window means on the same data

Run from the study root: .venv/bin/python -B code/analysis_20261219_erp_paired_cluster.py [--jobs N]
"""
import argparse
from pathlib import Path

import mne
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/erp_paired_cluster_20261219"
CHANNELS = ["PO3", "PO4", "POz", "PO7", "PO8", "O1", "Oz", "O2"]
WINDOWS = {"P1-like": (80, 130), "P2-like": (140, 300), "LPP": (300, 500)}
N_PERMUTATIONS, SEED = 5000, 2026


def difference_waves():
    subjects = sorted(pd.read_csv(
        ROOT / "results/eeg_exclusion_qc_20260605/picture_epoch_exclusion_by_subject.csv",
        dtype={"subject": str}).subject)
    assert len(subjects) == 23
    diffs = {"baseline_corrected": [], "uncorrected": []}
    for sub in subjects:
        folder = ROOT / f"derivatives/sub-{sub}"
        saved = mne.read_epochs(folder / "picture_onset-epo.fif", preload=True)
        raw = mne.io.read_raw_fif(folder / "preprocessed-raw.fif", preload=True)
        event_id = {c: saved.event_id[c] for c in ("active", "passive")}
        keep = np.isin(saved.events[:, 2], list(event_id.values()))
        unc = mne.Epochs(raw, saved.events[keep], event_id, tmin=-0.2, tmax=1.0,
                         baseline=None, reject=None, preload=True, proj=False)
        assert len(unc) == keep.sum() and np.allclose(unc.times, saved.times)
        for key, ep in (("baseline_corrected", saved), ("uncorrected", unc)):
            ep = ep.copy().pick(CHANNELS)
            wave = (ep["active"].average().data - ep["passive"].average().data) * 1e6
            diffs[key].append(wave.T)  # times x channels
        if sub == subjects[0]:
            info = saved.copy().pick(CHANNELS).info
            times = saved.times
        del raw, saved, unc
    return {k: np.asarray(v) for k, v in diffs.items()}, times, info


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    mne.set_log_level("ERROR")
    OUT.mkdir(parents=True, exist_ok=True)
    diffs, times, info = difference_waves()
    adjacency, names = mne.channels.find_ch_adjacency(info, ch_type="eeg")
    assert names == CHANNELS
    post = times >= 0
    ms = np.rint(times[post] * 1000).astype(int)
    cluster_rows, window_rows = [], []
    for key, x in diffs.items():
        x = x[:, post]
        assert x.shape == (23, 1001, 8)
        for name, (lo, hi) in WINDOWS.items():
            v = x[:, (ms >= lo) & (ms <= hi)].mean(axis=(1, 2))
            t = stats.ttest_1samp(v, 0)
            window_rows.append(dict(data=key, window=name, start_ms=lo, end_ms=hi,
                                    mean_diff_uv=v.mean(), t=t.statistic, df=len(v) - 1,
                                    p=t.pvalue))
        t_obs, clusters, ps, h0 = mne.stats.spatio_temporal_cluster_1samp_test(
            x, adjacency=adjacency, threshold=None, tail=0, n_permutations=N_PERMUTATIONS,
            seed=SEED, n_jobs=args.jobs, out_type="indices")
        assert len(h0) == N_PERMUTATIONS
        for j in np.argsort(ps):
            ti, ci = clusters[j]
            cluster_rows.append(dict(
                data=key, start_ms=ms[ti].min(), end_ms=ms[ti].max(),
                n_channels=len(set(ci)), channels=" ".join(sorted({CHANNELS[c] for c in ci})),
                cluster_mass_t=t_obs[ti, ci].sum(), cluster_p=ps[j],
                significant=bool(ps[j] < .05), n_permutations=N_PERMUTATIONS, seed=SEED))
    clusters = pd.DataFrame(cluster_rows)
    clusters.to_csv(OUT / "clusters.csv", index=False)
    pd.DataFrame(window_rows).to_csv(OUT / "window_tests.csv", index=False)
    print(pd.DataFrame(window_rows).round(4).to_string(index=False))
    print(clusters.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
