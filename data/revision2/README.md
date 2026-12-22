# Tables behind the current manuscript (second revision)

These tables hold the data and stored results that changed or were added in the second
revision. Tables that did not change since the first revision stay in `data/revision/`,
`data/group/` and the per-participant folders.

In the long-form condition codes, `active` = Self-paced, `passive` = Automatic,
`constant` = Single picture. Some tables also carry the labels of the first submission
(Scrolling, Watching, Baseline) in a `condition` or `condition_label` column. Participant
identifiers must be read as strings (`008`, not `8`).

One participant (`008`) restarted the session. The first recording holds three repetitions
(27 blocks, recording key `008`) and the restart holds one (9 blocks, recording key `0085`).
The 27 blocks were recovered from the task messages in the eye-tracker file. Pairing of
blocks, lags and sequence positions are always computed within a recording.

## Behaviour

| File | Content |
|---|---|
| `behavior_blocks_pooled.csv` | One row per block for the analysed sample (23 participants, 828 blocks) and the three participants used only in the exclusion-sensitivity checks (`015`, `016`, `027`; 108 blocks). Input of `code/revision2/behavior_pooled_analysis.py`. |
| `yoking_check_pooled.csv` | For each Self-paced block and its matched Automatic and Single picture blocks: the largest difference between the two sorted duration lists (`joint_max`, s) and the differences in total block duration (`SA`, `SB`, s). |
| `recognition_probe_audit.csv` | The nine recognition probes shown after the restart: whether the probe photograph had already been displayed in the first recording (`previously_seen`), and how many photographs of the block had been (`repeat_displays`). |

Columns of `behavior_blocks_pooled.csv`:

| Column | Meaning |
|---|---|
| `sub`, `recording` | Participant and recording key |
| `rep` | Repetition (1–4) within the recording |
| `session_type`, `cond` | Condition code, and its one-letter form (`S`, `A`, `B` for Self-paced, Automatic, Single picture) |
| `run` | Order of the condition's three-block sequence within the recording (1–12) |
| `block` | Order of the block within its sequence (1–3) |
| `pos` | Position of the sequence within the repetition (1 = first, always Self-paced; 2 or 3 for the other two) |
| `length` | Block length: 9, 12 or 18 pictures (for Single picture, the length of the matched Self-paced block) |
| `actual` | Block duration (s) |
| `seconds` | Estimated duration (s) |
| `ratio` | `seconds / actual` |
| `gap` | Fixation-interval time in the block (s): the summed intervals before each picture, or 0.85 s for Single picture |
| `credit` | `seconds + gap` |
| `removed` | `seconds / (actual - gap)` |
| `recognition_image`, `recognition_is_old`, `recognition_response`, `recognition_correct`, `acc` | Recognition probe, whether it had been shown in the block, the response, and its correctness (`acc` is 1 or 0) |

The table agrees with the trial-level files in `data/group/` and `data/behavioral_revision2/`;
the analysis script checks this on every run.

## Eye movements

| File | Content |
|---|---|
| `gaze_fixation_intervals.csv.gz` | One row per fixation interval (cross onset to the next picture onset) in the Self-paced and Automatic blocks of each participant's first recording, practice and the first cross of each block excluded. Gaze distance from the display centre (840, 525 px), share of time within 100 px of it, time to the first central sample, sample coverage, and the same measures for the early and late half of the interval. `rejection_reason` is `eligible` when coverage was at least 80% with no gap longer than 100 ms. Times are on the eye tracker's clock (s). |
| `gaze_native_blocks.csv` | The blocks found in the eye-tracker messages (`rep` 0 is practice), used to match intervals to behavioural blocks. |
| `eye_movements_by_repetition.csv` | Fixation rate, fixation duration and saccade amplitude by condition and repetition. `analysis_scope` separates all available cells from the 22 participants with four uninterrupted repetitions (reported in Supplement S8). |
| `eye_movement_slopes_by_repetition.csv` | Group summaries of participant-specific linear slopes across repetitions, tested against zero with Holm adjustment across the nine tests (Supplement S8). |
| `session_timing_summary.csv` | Duration of the formal task, from the first to the last viewing block (Methods). |

## EEG

| File | Content |
|---|---|
| `erp_paired_cluster_clusters.csv` | Clusters of the paired cluster-based permutation test on the picture-locked ERP (Self-paced minus Automatic, eight posterior-occipital electrodes, 0–1000 ms, 5000 permutations), with and without baseline correction (Supplement S5). |
| `erp_paired_cluster_window_tests.csv` | Paired tests of the three window means recomputed in the same run. |
| `erp_half_peak_latency_by_subject.csv` | Per participant and condition: peak amplitude and latency of the P2-like positivity and the latency at which the rising response reached half its peak (`early_lpp_rise50_latency_ms`). |
| `frp_single_fixation_amplitudes.csv.gz` | One row per retained fixation-locked epoch and time window: mean amplitude at the occipital cluster (O1, Oz, O2) and at the eight-electrode posterior-occipital cluster, with the photograph on screen (`image_id`). Windows: `lambda` 60–120 ms, `N1_frp` 120–200 ms, `P2_frp` 200–350 ms, `Late_frp` 350–600 ms. |
| `frp_lambda_saccade_subset.csv.gz` | The Self-paced and Automatic lambda epochs with a reconstructable incoming saccade, with its amplitude (`sacc_amp_deg`). |
| `frp_reported_window_contrasts.csv`, `frp_reported_saccade_covariate_models.csv`, `frp_reported_saccade_covariate_lrt.csv`, `frp_reported_lmer_output.txt` | The mixed-model results reported in Supplement S6 and Figure S6.2, including the three CSV tables produced by `code/revision2/frp_single_fixation_models.R` and a saved console summary. |

## Stored results that need files outside this repository

| File | Content |
|---|---|
| `image_statistics_by_condition.csv` | Mean luminance, RMS contrast, Canny edge density and spatial-frequency slope of the presented photographs by condition, with the condition effect and the Condition × Block length interaction (Table S1.1). The `pooled` rows are reported; the `prior` rows use the restart blocks only for participant `008`. The photographs are third-party material and are not distributed. |
| `neural_behavior_correlations.csv`, `condition_level_correlations.csv` | Exploratory Pearson correlations between picture- and fixation-locked measures and behaviour, with false-discovery-rate correction within each family. |