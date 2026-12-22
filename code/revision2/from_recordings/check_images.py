# Low-level image statistics by condition (Supplement S1, Table S1.1).
# Produces: data/revision2/image_statistics_by_condition.csv
# Needs the raw recordings, EEG epochs or stimulus files, which are not in this repository.
# Kept as documentation of how the tables above were derived. It ran in the lab's project
# folder as manuscript/revision-2/analyses/recovery/check_images.py; its paths refer to that layout.
from pathlib import Path
import pandas as pd, numpy as np, json, hashlib
from statsmodels.stats.anova import AnovaRM

root = Path(__file__).resolve().parents[4]
o = root / "results/sub008_behavior_20261214"
dest = Path(__file__).parent
im = root / "results/image_lowlevel_audit_20260520"
metrics = ["lum_mean", "rms_contrast", "edge_density_canny", "sf_slope"]
cache = pd.read_csv(im / "image_stats_cache_20260520.csv").set_index("image_file")[
    metrics
]
assert cache.index.is_unique
s = pd.read_csv(
    root
    / "results/behavioral_20260511_exclude027/behavioral_trial_level_exclude027_20260511.csv",
    dtype={"sub": str},
)
s["recording"] = s["sub"].replace({"008": "0085"})
e = pd.read_csv(
    root / "results/sub008_beh_recovery_20261214/sub-008_beh_recovered.csv",
    dtype={"recording": str},
)
e["sub"] = e.recording
keys = ["sub", "recording", "rep", "session_type", "n_pictures"]
d = pd.concat(
    [x[keys + ["image_files", "constant_image"]] for x in (s, e)], ignore_index=True
)
assert len(d) == 828 and not d.duplicated(keys).any()
d["names"] = d.image_files.map(
    lambda v: json.loads(v.strip(chr(34))) if isinstance(v, str) else []
)
d["images"] = np.where(d.session_type == "constant", 1, d.n_pictures)
assert (d.images == d.names.str.len()).all()
x = d.explode("names")
q = x.join(cache, on="names")
print(
    "requested, matched",
    len(q),
    q.lum_mean.count(),
    "missing stimuli",
    q[q.lum_mean.isna()].names.nunique(),
)
print("within recording repeats", x.duplicated(["recording", "names"]).sum())
print(q[q.lum_mean.isna()].names.value_counts().iloc[:8])
print("matched by condition", q.groupby("session_type").lum_mean.agg(["count", "size"]))
orig = pd.read_csv(im / "whole_image_condition_x_n_anova_20260520.csv")
results = []
for track, g in [("prior", q[q.recording != "008"]), ("pooled", q)]:
    tr = g.groupby(keys)[metrics].mean().reset_index()
    print(track, len(tr), tr.isna().sum().sum())
    tab = (
        tr.groupby(["sub", "session_type", "n_pictures"])[metrics].mean().reset_index()
    )
    assert len(tab) == 207 and not tab.isna().any().any()
    for m in metrics:
        a = (
            AnovaRM(tab, m, "sub", within=["session_type", "n_pictures"])
            .fit()
            .anova_table
        )
        if track == "prior":
            np.testing.assert_allclose(
                a["F Value"], orig.loc[orig.metric == m, "F"], atol=1e-6
            )
        results.append(
            dict(
                track=track,
                metric=m,
                **tab.groupby("session_type")[m].mean().to_dict(),
                F=a.iloc[0, 0],
                p=a.iloc[0, 3],
                interaction=a.iloc[2, 3],
            )
        )
print(pd.DataFrame(results).round(5))
pd.DataFrame(results).to_csv(dest / "image_checks.csv", index=False)
a = pd.read_csv(o / "paired.csv")
pos = a[
    (a.track == "pooled")
    & a.test.isin(["position B-A", "position 3-2", "position interaction"])
]
print(
    pos.assign(F=pos.t**2, eta=pos.t**2 / (22 + pos.t**2))[
        ["test", "dv", "F", "eta", "p", "mean", "lo", "hi"]
    ]
    .round(6)
    .to_string(index=False)
)
print(q[q.recording == "008"].lum_mean.count())
