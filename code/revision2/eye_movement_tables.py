"""Supplement S8 and S9: eye movements across repetitions, and gaze on the crosses between pictures.

S9 (Table S9.1). Gaze samples between cross onset and the next picture onset, from the
first eye-tracker recording of each participant. Intervals are matched to the behavioural
blocks by participant, recording, repetition, sequence, condition and block length; the nine
blocks recorded after one participant's restart have no interval data. Paired, two-sided
t tests on participant means, Holm-adjusted across the four measures.

S8. Fixation rate, fixation duration and saccade amplitude by repetition for the
22 participants with four uninterrupted repetitions. The slopes across repetitions quoted in
S8 are in data/revision2/eye_movement_slopes_by_repetition.csv.

Inputs (data/revision2/)
    behavior_blocks_pooled.csv, gaze_native_blocks.csv, gaze_fixation_intervals.csv.gz,
    eye_movements_by_repetition.csv
Output (output/revision2/eye_movements/)
    gaze_contrasts.csv, gaze_coverage.csv, table-S9-1.md, eye_movements_by_repetition.md

The interval and repetition tables were extracted from the raw EyeLink recordings, which are
not distributed (code/revision2/from_recordings/).

Run from the repository root:
    python code/revision2/eye_movement_tables.py
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t as t_dist

ROOT = Path(__file__).resolve().parents[2]
D = ROOT / "data/revision2"
OUT = ROOT / "output/revision2/eye_movements"
OUT.mkdir(parents=True, exist_ok=True)

labels = {"active": "Self-paced", "passive": "Automatic", "constant": "Single picture"}
keys = ["sub", "recording", "condition", "rep", "session_order", "n_pics"]
ledger = pd.read_csv(
    D / "behavior_blocks_pooled.csv", dtype={"sub": str, "recording": str}
).rename(
    columns={"session_type": "condition", "length": "n_pics", "run": "session_order"}
)
ledger = ledger.loc[~ledger["sub"].isin(["015", "016", "023", "027"])]
assert len(ledger) == 828 and not ledger.duplicated(keys).any()
blocks = pd.read_csv(D / "gaze_native_blocks.csv", dtype={"sub": str}).query("rep>0").copy()
blocks["recording"] = blocks["sub"]
full = blocks.merge(
    ledger[keys], on=keys, how="outer", validate="one_to_one", indicator=True
)
assert full["_merge"].value_counts().to_dict() == {
    "both": 819,
    "left_only": 0,
    "right_only": 9,
}
assert (
    set(full.loc[full._merge == "right_only", "recording"]) == {"0085"}
    and full.loc[full._merge == "both", "closed"].all()
)
w = pd.read_csv(D / "gaze_fixation_intervals.csv.gz", dtype={"sub": str})
w["recording"] = w["sub"]
assert w.interval_id.is_unique and w.shape[0] == 6552
w = w.merge(full[keys + ["_merge"]], on=keys, how="left", validate="many_to_one")
assert w._merge.eq("both").all()
matched = w
assert set(matched.condition) == {"active", "passive"}
outcomes = [
    "mean_distance_px",
    "central_occupancy",
    "first_cross_latency_s",
    "central_occupancy_early_late_interaction",
]


def calc(frame):
    e = frame.loc[frame.rejection_reason.eq("eligible")]
    part = e.groupby(["sub", "condition"])[outcomes[:3]].mean()
    cov = frame.groupby("condition").size().to_frame("candidates")
    cov["eligible"] = e.groupby("condition").size()
    cov["n_people"] = e.groupby("condition").sub.nunique()
    cov["observed_centre"] = e.groupby("condition").first_cross_latency_s.count()
    cov["eligible_pct"] = 100 * cov.eligible / cov.candidates
    halves = {}
    for h in ("early", "late"):
        g = e.loc[e[f"{h}_rejection_reason"].eq("eligible")].groupby(
            ["sub", "condition"]
        )[f"{h}_central_occupancy"]
        c = g.count()
        halves[h] = g.mean().where(c.ge(3)).unstack("condition").dropna()
        assert len(halves[h]) == 23 and int(c.min()) >= 3
    cells = [part[o].unstack("condition").dropna() for o in outcomes[:3]]
    cells.append(halves["late"] - halves["early"])
    rr = []
    for o, d in zip(outcomes, cells, strict=True):
        dif = d.active.subtract(d.passive)
        n = len(dif)
        assert n == 23
        avg, sd = dif.mean(), dif.std(ddof=1)
        se = sd / np.sqrt(n)
        tv = avg / se
        hw = t_dist.ppf(0.975, n - 1) * se
        rr.append(
            dict(
                outcome=o,
                n=n,
                mean_active=d.active.mean(),
                mean_passive=d.passive.mean(),
                mean_active_minus_passive=avg,
                sd_paired_difference=sd,
                ci95_low=avg - hw,
                ci95_high=avg + hw,
                t=tv,
                df=n - 1,
                p_raw=2 * t_dist.sf(abs(tv), n - 1),
                dz=avg / sd,
            )
        )
    p = pd.DataFrame(rr).set_index("outcome")
    idx = p.p_raw.sort_values().index
    p.loc[idx, "p_holm"] = np.maximum.accumulate(
        np.minimum(1, p.loc[idx, "p_raw"].to_numpy() * np.arange(4, 0, -1))
    )
    return p, cov


fixed, coverage = calc(matched)
fixed.to_csv(OUT / "gaze_contrasts.csv")
coverage.to_csv(OUT / "gaze_coverage.csv")

et = pd.read_csv(D / "eye_movements_by_repetition.csv")
metrics = [
    "fixation_rate_fix_per_s",
    "mean_fixation_duration_ms",
    "mean_saccade_amplitude_deg",
]
assert (
    len(et) == 24
    and not et[["analysis_scope", "condition_code", "repetition"]].duplicated().any()
)
assert (et.n_blocks == et.n_participants * 3).all()
for m in metrics:
    assert ((et.n_participants - et[m + "_n"]).between(0, 1)).all()
et["cond_order"] = et.condition_code.map(dict(zip(labels, range(3))))
et = et.sort_values(["repetition", "cond_order"])
part = et[et.analysis_scope.str.contains("complete")]
assert len(part) == 12 and (part.n_participants == 22).all()
lines = [
    "*Eye-movement measures across repetitions by viewing condition (source of the ranges in Supplement S8).*",
    "",
    "| Repetition | Condition | Fixations/s | Fixation duration (ms) | Saccade amplitude (°) |",
    "|:--|:--|--:|--:|--:|",
]
for row in part.sort_values(["analysis_scope", "repetition", "cond_order"]).itertuples(
    index=False
):
    n = row.n_participants
    cells = [
        f"{getattr(row, m + '_mean'):.{d}f} ({getattr(row, m + '_sd'):.{d}f})"
        + ("†" if getattr(row, m + "_n") != n else "")
        for m, d in zip(metrics, (2, 1, 2), strict=True)
    ]
    rep_label = str(row.repetition)
    lines.append(
        "| " + " | ".join([rep_label, labels[row.condition_code], *cells]) + " |"
    )
lines += [
    "",
    "*Note.* Values are participant-level *M* (*SD*). All rows refer to the 22 participants who completed four repetitions without a restart. Each condition contributed three blocks per participant. † *n* = 21 for Automatic viewing in repetition 2: one participant had no usable fixation-duration or saccade-amplitude values for this cell. The fixation rate retained the zero event count.",
    "",
]
(OUT / "eye_movements_by_repetition.md").write_text("\n".join(lines))


def fmt(v, d=2):
    return f"{v:.{d}f}".replace("-", "−")


def p(v):
    return f"{v:.3f}".removeprefix("0")


lines = [
    "**Table S9.1.** *Gaze during the cross between photographs.*",
    "",
    "| Measure | Self-paced *M* | Automatic *M* | Paired difference [95% CI] | Raw *p* | Holm *p* |",
    "|:--|--:|--:|:--|--:|--:|",
]
for o, name, scale, d in zip(
    outcomes,
    (
        "Distance (px)",
        "Central occupancy (%)",
        "Time to first central sample (ms)",
        "Late − early occupancy (pp)",
    ),
    (1, 100, 1000, 100),
    (1, 1, 0, 1),
    strict=True,
):
    r = fixed.loc[o]
    nums = [
        fmt(r[c] * scale, d)
        for c in (
            "mean_active",
            "mean_passive",
            "mean_active_minus_passive",
            "ci95_low",
            "ci95_high",
        )
    ]
    lines.append(
        "| "
        + " | ".join(
            (
                name,
                *nums[:2],
                f"{nums[2]} [{nums[3]}, {nums[4]}]",
                p(r.p_raw),
                p(r.p_holm),
            )
        )
        + " |"
    )
lines += [
    "",
    "*Note.* *N* = 23 paired participants for all contrasts (self-paced minus automatic). The late-minus-early row compares the change in occupancy from the first to the second half of an interval, in percentage points (pp). Latency is conditional on observing a central sample. The 95% confidence intervals are unadjusted; Holm adjustment covers all four tests.",
    "",
]
(OUT / "table-S9-1.md").write_text("\n".join(lines))
print(fixed.to_string(), "\n", coverage.to_string())
print("wrote", OUT)
