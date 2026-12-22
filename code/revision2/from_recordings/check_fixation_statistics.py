# Helper functions imported by analysis_20261219_frp_recovered_labels.py (epoch-to-image linking, saccade reconstruction).
# Produces: none of its own
# Needs the raw recordings, EEG epochs or stimulus files, which are not in this repository.
# Kept as documentation of how the tables above were derived. It ran in the lab's project
# folder as manuscript/revision-2/analyses/check_fixation_statistics.py; its paths refer to that layout.
"""Verify the revision-2 single-fixation models without modifying any inputs.

From the study root, use .venv/bin/python -B. Requires the saved fixation
epochs and R with lme4. Reads one participant's EEG file at a time.
"""
import json
import subprocess

import mne
import numpy as np
import pandas as pd

WINDOWS = {"lambda": (.06, .12), "N1_frp": (.12, .20),
           "P2_frp": (.20, .35), "Late_frp": (.35, .60)}
CHANNELS = ["PO3", "PO4", "POz", "PO7", "PO8", "O1", "Oz", "O2"]
OLD = "results/frp_image_random_effect_20260521/frp_single_fixation_epoch_amplitudes_20260521.csv.gz"
SUBSET = "results/frp_lambda_saccade_covariate_20260602/lambda_scrolling_watching_saccade.csv"


def image_names(behavior):
    rows = behavior.sort_values(["session_order", "block_order_in_session"])
    return rows.image_files.map(lambda s: json.loads(s.strip('"'))).explode().to_numpy()


def recover_links(epochs, previous):
    """Match the first recording to its own images using the original 80 ms guard."""
    original = pd.read_csv("results/sub008_beh_recovery_20261214/sub-008_beh_recovered.csv")
    prior = pd.read_csv(
        "results/behavioral_20260511_exclude027/behavioral_trial_level_exclude027_20260511.csv"
    )
    pairs = pd.read_csv("analysis/output/sub-008/frp_sync_pairs.csv").sort_values("et_on")
    assert len(pairs) == len(image_names(original)) == 243
    assert np.array_equal(
        pairs.session, np.repeat(original.session_order, np.where(
            original.session_type == "constant", 1, original.n_pictures
        ))
    )
    fix = pd.read_csv("analysis/output/sub-008/et_fixations.csv")
    fix = fix[fix.duration_ms.between(80, 1500)].reset_index(drop=True)
    index = np.searchsorted(pairs.et_on.to_numpy() + .080, fix.stime, side="right") - 1
    mask = (index >= 0) & (fix.stime.to_numpy() <= pairs.et_off.to_numpy()[index] - .080)
    images = index[mask]
    anchor = pairs.iloc[images].reset_index(drop=True)
    fix = fix[mask].reset_index(names="source_fixation_index")
    samples = np.rint((anchor.eeg_pic_s + (fix.stime - anchor.et_on)) * 1000).astype(int)
    linked = pd.DataFrame({
        "fix_onset_sample": samples, "subject": 8, "condition": anchor.block_type,
        "session": anchor.session, "screen_x": fix.x, "screen_y": fix.y,
        "source_fixation_index": fix.source_fixation_index,
        "image_id": image_names(original)[images], "ordinal": images,
    })
    linked = linked.sort_values("fix_onset_sample", kind="stable").drop_duplicates("fix_onset_sample")
    linked = linked.iloc[epochs.selection].reset_index(drop=True)
    check_events(epochs, linked)
    saved = previous[(previous.subject == 8) & (previous.window == "lambda")]
    at = linked.iloc[saved.kept_epoch_index]
    assert np.array_equal(saved.fix_onset_sample, at.fix_onset_sample)
    restart = image_names(prior[prior["sub"] == 8])
    print("Previously linked", len(saved), "matching restart",
          sum(saved.image_id.to_numpy() == restart[at.ordinal]),
          "matching original", sum(saved.image_id.to_numpy() == at.image_id.to_numpy()),
          "previously missing", len(linked) - len(saved), flush=True)
    return linked


def check_events(epochs, frame):
    assert np.array_equal(frame.fix_onset_sample, epochs.events[:, 0])
    assert np.array_equal(frame.condition.map(epochs.event_id), epochs.events[:, 2])


def rebuild(previous):
    """Check voltages against the archived model and the separate occipital summary."""
    summary = pd.read_csv("analysis/output/group_frp/frp_summary_all.csv")
    summary = summary[summary.cluster == "occipital"]
    rows = []
    for sub in sorted(previous.subject.unique()):
        ep = mne.read_epochs(
            f"derivatives/sub-{sub:03d}/fixation_onset-epo.fif", preload=True
        ).pick(CHANNELS)
        data = ep.get_data() * 1e6
        if sub == 8:
            links = recover_links(ep, previous)
        for win, (left, right) in WINDOWS.items():
            saved = previous[(previous.subject == sub) & (previous.window == win)]
            saved = saved.sort_values("kept_epoch_index")
            group = (links if sub == 8 else saved).copy()
            check_events(ep, group)
            arr = data[:, :, (ep.times >= left) & (ep.times <= right)]
            broad = arr.mean(axis=(1, 2))
            occ = arr[:, -3:, :].mean(axis=(1, 2))
            np.testing.assert_allclose(broad[saved.kept_epoch_index], saved.amplitude_uv, atol=1e-7)
            for cond in ("active", "passive", "constant"):
                target = summary[(summary.subject == sub) & (summary.condition == cond)
                                 & (summary.window == win)].mean_amp_uv.item()
                np.testing.assert_allclose(occ[group.condition == cond].mean(), target, atol=1e-6)
            rows.append(group.assign(window=win, broad=broad, occipital=occ))
        del ep, data, arr
    return pd.concat(rows, ignore_index=True)


def incoming(frame):
    """Apply the original saccade reconstruction and range limits."""
    keys = ["subject", "session"]
    frame = frame[frame.window == "lambda"].sort_values(keys + ["fix_onset_sample"]).copy()
    prev = frame.groupby(keys)[["screen_x", "screen_y", "source_fixation_index", "condition"]].shift()
    frame["sacc_amp_deg"] = np.hypot(
        frame.screen_x - prev.screen_x, frame.screen_y - prev.screen_y
    ) / 35.3
    return frame[
        (frame.source_fixation_index - prev.source_fixation_index == 1)
        & (frame.condition == prev.condition) & (frame.condition != "constant")
        & frame.sacc_amp_deg.between(.1, 40, inclusive="neither")
    ].assign(window="covariate")


FIT = """
suppressMessages(library(lme4))
m <- read.csv("stdin")
m$condition <- relevel(factor(m$condition), "passive")
m$subject <- factor(m$subject)
m$image_id <- factor(m$image_id)
for (win in unique(m$window)) {
    d <- subset(m, window == win)
    a <- lmer(amplitude_uv ~ condition + (1|subject) + (1|image_id), d, REML=FALSE)
    cat(win, "epochs", nobs(a), "images", length(unique(d$image_id)), "\\n")
    print(coef(summary(a)))
    if (win == "covariate") {
        d$amp <- d$sacc_amp_deg - mean(d$sacc_amp_deg)
        b <- lmer(amplitude_uv ~ condition + amp + (1|subject) + (1|image_id), d, REML=FALSE)
        reduced <- lmer(amplitude_uv ~ amp + (1|subject) + (1|image_id), d, REML=FALSE)
        print(coef(summary(b)))
        cat("Proportional attenuation", 1 - fixef(b)[2] / fixef(a)[2], "\\n")
        print(anova(reduced, b))
    }
}
"""


def main():
    mne.set_log_level("ERROR")
    old = pd.read_csv(OLD)
    check = incoming(old)
    subset = pd.read_csv(SUBSET)
    for col in ["amplitude_uv", "sacc_amp_deg"]:
        np.testing.assert_allclose(check[col], subset[col])
    print("Archived covariate sample", len(check), "including", sum(check.subject == 8),
          "from the restarted participant", flush=True)
    new = rebuild(old)
    for region in ("broad", "occipital"):
        print("Recovered linkage", region, flush=True)
        data = new.assign(amplitude_uv=new[region])
        model = pd.concat([data, incoming(data)], ignore_index=True)
        cols = ["window", "subject", "condition", "image_id", "amplitude_uv", "sacc_amp_deg"]
        subprocess.run(["Rscript", "--vanilla", "-e", FIT], check=True,
                       input=model[cols].to_csv(index=False), text=True)


if __name__ == "__main__":
    main()
