# Exploratory correlations between neural measures and behaviour.
# Produces: data/revision2/neural_behavior_correlations.csv, condition_level_correlations.csv
# Needs the raw recordings, EEG epochs or stimulus files, which are not in this repository.
# Kept as documentation of how the tables above were derived. It ran in the lab's project
# folder as manuscript/revision-2/analyses/recovery/correlations.py; its paths refer to that layout.
from pathlib import Path
import pandas as pd, numpy as np
from scipy.stats import pearsonr
from statsmodels.stats.multitest import multipletests

D = Path(__file__).parent
R = D.parents[3] / "results"
b = R / "erp_frp_behavior_correlations_20260521"


def read(f):
    return pd.read_csv(f, dtype={"sub": str})


w = read(b / "subject_metrics_20260521.csv").set_index("sub")
assert len(w) == 23
prior = read(
    R / "behavioral_20260511_exclude027/behavioral_trial_level_exclude027_20260511.csv"
)
new = read(R / "sub008_beh_recovery_20261214/sub-008_beh_recovered.csv").assign(
    sub="008"
)
for track, d in [("prior", prior), ("pooled", pd.concat([prior, new]))]:
    assert set(w.index) == set(d["sub"])
    agg = (
        d.groupby(["sub", "session_type", "n_pictures"])
        .agg(
            variability_sd_s=("estimated_duration", "std"),
            estimated_duration_s=("estimated_duration", "mean"),
            estimation_ratio=("estimation_ratio", "mean"),
            recognition_accuracy=("recognition_correct", "mean"),
            recognition_rt_s=("recognition_rt", "mean"),
        )
        .groupby(level=[0, 1])
        .mean()
    )
    for v in agg.columns:
        x = agg[v].unstack().reindex(w.index)
        for c in x.columns:
            k = v + "_" + c
            x.loc[
                w["lambda_amp_uV_" + c].isna() & w["estimated_duration_s_" + c].isna(),
                c,
            ] = np.nan
            if track == "prior":
                np.testing.assert_allclose(w[k], x[c], atol=1e-8, equal_nan=True)
            w[k] = x[c]
        for c, h in [
            ("active", "passive"),
            ("active", "constant"),
            ("passive", "constant"),
        ]:
            w[f"{v}_{c}_minus_{h}"] = x[c] - x[h]
    for fam in ["condition_level", "neural_behavior"]:
        t = read(b / (fam + "_correlations_20260521.csv"))
        z = []
        for l in t.itertuples():
            g = w[[l.x, l.y]].dropna()
            r, p = pearsonr(g[l.x], g[l.y])
            z.append([len(g), r, p])
        orig = t[["n", "r", "p", "p_fdr"]].copy()
        t[["n", "r", "p"]] = z
        t["p_fdr"] = t.groupby("family").p.transform(
            lambda q: multipletests(q, method="fdr_bh")[1]
        )
        t = t[["family", "x", "y", "n", "r", "p", "p_fdr"]]
        if track == "prior":
            np.testing.assert_allclose(t[["n", "r", "p", "p_fdr"]], orig, atol=1e-8)
        else:
            t.to_csv(D / (fam + ".csv"), index=False)
        print(
            track,
            fam,
            t[
                t.y.str.startswith(("estimation_ratio", "estimated_duration"))
            ].p_fdr.min(),
        )
