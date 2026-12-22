# The Attentional Thief: Time Between Pictures Goes Missing in Self-Paced and Automatic Viewing

Chunyu Qu, Artyom Zinchenko, Siyi Chen, and Zhuanghua Shi · [Earlier preprint](https://doi.org/10.64898/2026.07.02.734699)

## Current analysis (second revision)

Start with the [pooled analysis](code/revision2/behavior_pooled_analysis.py) and the
[data dictionary](data/revision2/README.md). The main analysis uses **828 blocks from 23 participants**
(276 matched sets of three). The [27 recovered blocks](data/behavioral_revision2/README.md) belong to
an existing participant who restarted the experiment. They are already included in the pooled table;
do not append them again. Earlier scripts use 801 blocks and are retained for comparison.

Participants estimated the duration of a block of photographs, including the fixation intervals.
Mean actual duration was 60.74 s. Estimates averaged 28.30 s for self-paced sequences, 30.68 s for
automatic sequences and 39.24 s for a single photograph. Both sequences felt shorter than one
photograph shown for the matched interval. The shortfalls (10.94 and 8.56 s) were close to the
additional fixation time in the sequences (10.37 s). Fixation time was not varied independently.
The smaller self-paced versus automatic difference (−2.38 s) depended on viewing order, so the
study cannot isolate the effect of control over pacing.

## What is included

- Trial-level behavioral data of every analysed participant, and of the three participants used
  only in the exclusion-sensitivity checks.
- Derived eye-tracking tables: fixations, saccades and pupil summaries per participant, gaze
  during the fixation intervals, and eye-movement measures by repetition.
- Derived EEG tables: picture-locked and fixation-locked amplitudes per participant, single-fixation
  amplitudes, grand averages, and the stored results of the tests that need the EEG epochs.
- The analysis and figure scripts.

Not included: the raw EEG (BrainVision) and raw eye-tracking (EyeLink EDF) recordings and the
per-participant EEG epoch files, which are large and available from the corresponding author on
request. The photographs are third-party material; neither the photographs nor an item-level
source list is included.

## Conditions

| Code in the data | Name in the manuscript | Earlier label | Description |
|---|---|---|---|
| `active` | Self-paced | Scrolling | The participant clicks to advance through the photographs |
| `passive` | Automatic | Watching | Different photographs advance on their own, with the picture and fixation durations of the participant's own Self-paced block in a different order |
| `constant` | Single picture | Baseline | One photograph stays on screen for the matched block duration |

A fixation cross of 0.7–1.0 s preceded every picture in the two sequence conditions. Each sequence block
held 9, 12 or 18 pictures. The matched Single picture block showed one photograph after an initial cross. Four repetitions of the 3 × 3 design gave 36 blocks per participant.
Within a repetition, Self-paced viewing always came first.

## Participants

Twenty-seven adults took part, and 23 were analysed. Four were excluded
during data collection: `sub-023` for technical failure (very high EEG impedance and eye-tracker
failure); `sub-015` and `sub-016` because their Self-paced − Automatic differences in raw estimates
lay more than 2 SD from the mean, one in each direction; and `sub-027`, who misunderstood the task.
The sensitivity checks add `sub-027` (N = 24) or `sub-015`, `sub-016` and `sub-027` (N = 26). The
study was not preregistered.

One participant (`sub-008`) restarted the session after three repetitions. The behavioral file
holds only the nine blocks after the restart. The 27 blocks of the first recording were recovered
from the task messages in the eye-tracker recording, and the extraction was checked against the
nine blocks that exist in both formats. The current analyses use both recordings (828 blocks in
total). Analyses requiring four uninterrupted repetitions use 22 participants.
The interval-gaze analysis uses the first recording from each of the 23 participants (819 blocks).

Participant identifiers are zero-padded strings (`001`); read them as text.

## Reproducing the results

Run from the root of a fresh clone. The Python scripts were tested with Python 3.12. Use an
isolated environment, then install the dependencies and run the main analysis:

```bash
python -m pip install -r requirements.txt
python code/revision2/behavior_pooled_analysis.py
```

In `output/revision2/behavior_pooled/`, select `track = pooled` in `summary.csv`, `descriptive.csv`
and `paired.csv`. For Table 1, use the `N23` contrasts in seconds and ratios. The other tracks for
the participant who restarted use only the first recording (`original`) or only the restart (`prior`).
The pooled input has 936 rows: 828 in the main analysis and 108 for exclusion checks only.

### Independent check of the behavioral recovery

Run these together, using an empty output directory. The first script starts from the original
group table and recovered blocks rather than the pooled table. The second checks the counts and
statistics and writes `verification.json`.

```bash
python code/revision2_behavioral_recovery.py --output output/revision2/recovery
python code/verify_revision2_behavioral_recovery.py --output output/revision2/recovery
```

### Other analyses and figures

Run the pooled analysis before drawing the behavioral figures. The R command requires `lme4`;
it is not needed to plot the stored model estimates. Outputs go to `output/`.

```bash
python code/revision2/figures_behavior.py              # Figure 2, Figures S3.1, S4.1–S4.3
python code/revision2/eye_movement_tables.py           # Supplement S8 and S9
python code/04_et_analysis.py                          # eye-movement measures by condition
python code/revision2/erp_checks.py                    # picture-locked ERP statistics
python code/03_frp_statistics.py                       # fixation-locked response, participant level
Rscript code/revision2/frp_single_fixation_models.R    # fixation-locked response, single fixations
python code/revision2/figures_supplement_eeg.py        # Figures S5.1, S6.1, S6.2
python code/revision2/figure1_design.py                # illustrative schematic, not the photographic Figure 1
```

| Part of the manuscript | Script | Main inputs |
|---|---|---|
| Table 1, judged duration, ANOVAs | `revision2/behavior_pooled_analysis.py` (`paired.csv`, `descriptive.csv`, `anova_gg.csv`) | `data/revision2/behavior_blocks_pooled.csv` |
| Time between pictures; Supplement S3 | same script (`credit`, `removed`) | same |
| Viewing order, repetition; Supplement S4, Tables S4.1–S4.2 | same script (`paired.csv`, `coefficients.csv`, `lrt.csv`, `summary.csv`) | same |
| Picture recognition; Supplement S7 | same script (`acc`) | same, and `recognition_probe_audit.csv` |
| Alternative schematic (not the manuscript artwork) | `revision2/figure1_design.py` | `data/figure_assets/fig1_illustration_original_ai.png` |
| Figure 2, Figures S3.1, S4.1, S4.2, S4.3 | `revision2/figures_behavior.py` | output of the pooled analysis |
| Eye movements by condition; Table S7.1 | `04_et_analysis.py` | `data/et_summaries/` |
| Eye movements across repetitions; Supplement S8 | `revision2/eye_movement_tables.py` | `data/revision2/eye_movements_by_repetition.csv`, `eye_movement_slopes_by_repetition.csv` |
| Gaze during fixation intervals; Supplement S9, Table S9.1 | `revision2/eye_movement_tables.py` | `data/revision2/gaze_fixation_intervals.csv.gz` |
| Picture-locked ERP; Supplement S5 | `revision2/erp_checks.py` | `data/revision/an6_preonset_subject_level.csv`, `erp_windows_*.csv`, `data/revision2/erp_*.csv` |
| Figure 3 | `revision2/figure3_picture_erp.py` | EEG epoch files (on request) |
| Lambda response, participant level (the contrasts of Figure S6.1) | `03_frp_statistics.py` | `data/group/frp_summary_all.csv` |
| Lambda response and saccade amplitude; Figure S6.2 | `revision2/frp_single_fixation_models.R` | `data/revision2/frp_single_fixation_amplitudes.csv.gz`, `frp_lambda_saccade_subset.csv.gz` |
| Figures S5.1, S6.1, S6.2 | `revision2/figures_supplement_eeg.py` | `data/revision/`, `data/revision2/frp_reported_*.csv` |
| Retained EEG epochs; Supplement S2 | none (table) | `data/revision/retained_*_epochs_by_subject.csv` |
| Image statistics; Table S1.1 | none (stored result) | `data/revision2/image_statistics_by_condition.csv` |
| Duration of the formal task (Methods) | none (stored result) | `data/revision2/session_timing_summary.csv` |
| Exploratory brain–behavior correlations | none (stored result) | `data/revision2/neural_behavior_correlations.csv` |

Notes on the scripts:

- `revision2_behavioral_recovery.py` and `verify_revision2_behavioral_recovery.py` (in `code/`)
  recompute Table 1, the duration ANOVAs and the recognition tests directly from the trial-level
  files, as an independent check of the pooled block table. They take `--output <folder>`.
- `04_et_analysis.py` and `03_frp_statistics.py` date from the first release. They print the
  earlier condition labels and uncorrected *p* values, and report saccade amplitude in pixels
  (35.3 pixels per degree).
- A few ratio-scale mixed models with random slopes have a variance component near zero. Their
  convergence flag (`ok` in `coefficients.csv`) can differ between platforms. The manuscript
  reports the models on estimates in seconds, which are stable.
- `anova.csv` comes from `pingouin`, whose Greenhouse–Geisser epsilon is approximate for the
  interaction of two three-level factors. The corrected values in the manuscript are those of
  `anova_gg.csv`.
- Figure 2 and the seven supplementary figures can be regenerated from public inputs. The design
  script renders an earlier schematic with updated condition names, not the photographic Figure 1.
  Figure 3 requires the participant EEG files in `data/derivatives/sub-*/picture_onset-epo.fif`.
  Its dashed difference trace is reconstructed by adding the mean pre-onset difference to the
  baseline-corrected trace. The window and cluster tests are supplied separately.
- To distinguish checks from recomputations, `erp_checks.py` recomputes pre-onset and half-rise tests
  and displays stored window and permutation results. The repetition slopes in S8 are stored summaries;
  the S9 gaze contrasts are recomputed from interval-level data.

[Source scripts](code/revision2/from_recordings/) document the original project layout. This folder holds the scripts that produced the stored tables from the raw
eye-tracking files, the EEG epochs and the image statistics. They cannot run from this repository
and are kept to document how those tables were derived.

## Repository layout

```
├── data/
│   ├── behavioral/            # trial-level behavioral CSV per analysed participant
│   ├── behavioral_excluded/   # the same for sub-015, 016, 027 (sensitivity checks only)
│   ├── behavioral_revision2/  # the 27 recovered blocks of sub-008
│   ├── group/                 # cleaned trial-level tables, group summaries, grand averages
│   ├── revision2/             # tables added or changed in the second revision (see its README)
│   ├── revision/              # EEG- and eye-tracking-derived tables of the first revision
│   ├── erp_summaries/         # picture-locked amplitude per participant
│   ├── frp_summaries/         # fixation-locked amplitude per participant
│   ├── et_summaries/          # fixations, saccades, pupil per participant
│   └── figure_assets/         # illustration used by the design schematic
├── code/
│   ├── revision2/             # analyses and figures of the current manuscript
│   │   └── from_recordings/   # scripts that need the raw recordings (documentation)
│   ├── revision/              # analyses of the first revision
│   ├── figures/               # figure scripts of the first revision, and shared plotting code
│   ├── config.py              # shared paths and constants
│   ├── 01_…06_*.py            # analyses of the first release
│   ├── revision2_behavioral_recovery.py
│   └── verify_revision2_behavioral_recovery.py
└── requirements.txt
```

## Data files

### Behavior

`data/revision2/behavior_blocks_pooled.csv` is the block table behind every behavioral result of
the current manuscript. Its columns are described in `data/revision2/README.md`.

`data/group/behavioral_trial_level.csv` holds the cleaned trial-level records of the 23 analysed
participants as saved by the experiment program (801 blocks; for `sub-008`, the nine restart
blocks only). `data/behavioral_revision2/sub-008_original_blocks.csv` adds the 27 recovered blocks.
`data/group/behavioral_trial_level_excluded.csv` has the same format for `sub-015`, `016` and
`027`. The raw files in `data/behavioral/` contain list-valued columns that break naive CSV
parsing; the group table is the cleaned version of the same records.

| Column | Description |
|---|---|
| `phase` | `time_estimation` or `recognition` |
| `session_type` | `active`, `passive` or `constant` |
| `rep`, `session_order`, `block_order_in_session` | Repetition, order of the sequence in the session, order of the block in the sequence |
| `n_pictures` | Block length (9, 12 or 18) |
| `actual_duration` | Block duration (s) |
| `estimated_duration` | Estimated duration (s) |
| `estimation_ratio` | `estimated / actual` |
| `per_picture_durations`, `per_fixation_durations` | Duration of each picture and of each fixation interval (s) |
| `image_files` | File names of the photographs shown |
| `recognition_correct`, `recognition_rt` | Correctness and response time (s) of the recognition probe |

### Eye tracking

`data/et_summaries/sub-XXX_et_summary.csv` gives fixation count, duration and rate, saccade
amplitude and peak velocity, and pupil diameter per participant and condition.
`sub-XXX_et_fixations.csv` and `sub-XXX_et_saccades.csv` list the single events. The tables for
gaze during the fixation intervals and for eye movements by repetition are in `data/revision2/`.

### EEG

`data/erp_summaries/sub-XXX_erp_summary.csv`: mean picture-locked amplitude (µV) per condition,
time window and electrode cluster; epochs from −200 to 1000 ms, baseline corrected.

`data/frp_summaries/sub-XXX_frp_summary.csv`: mean fixation-locked amplitude (µV) in the same
structure. Windows: `lambda` (60–120 ms), `N1_frp` (120–200 ms), `P2_frp` (200–350 ms), `Late_frp`
(350–600 ms). The `n` column gives the number of fixation-locked epochs in the average.

`data/group/erp_summary_all.csv` and `frp_summary_all.csv` stack the per-participant files.
`data/group/grand_avg_*-ave.fif` are MNE-Python grand-average Evoked objects for Self-paced,
Automatic and their difference (`mne.read_evokeds(path)`).

`data/revision/` holds retained epoch counts per participant, pre-onset amplitudes, window means
with and without baseline correction, the fixation-locked condition comparisons, and the check
that the Self-paced and Automatic blocks shared durations but no photographs. `data/revision2/`
holds the cluster test, the half-peak latencies and the single-fixation amplitudes.

### Superseded by the second revision

The second revision relinked the fixation epochs of `sub-008` to the photographs of the first
recording and fitted the single-fixation models at O1, Oz and O2. The earlier versions in
`data/revision/` (`frp_single_fixation_epoch_amplitudes.csv.gz`, `lambda_scrolling_watching_saccade.csv`,
`frp_mixedlm_condition_image_re.csv`, `lambda_saccade_covariate_lmer_output.txt`) are kept for the
record and are no longer reported.

## Earlier analyses

The scripts of the first release (`code/01_…06_*.py`) and of the first revision (`code/revision/`,
`code/figures/`) are kept unchanged. Their behavioral results use the 801 blocks available at the
time and differ slightly from the current ones; they use the earlier condition labels throughout.

| Script | Content |
|---|---|
| `01_behavioral_analysis.py` | Time estimation and recognition (801 blocks) |
| `02_erp_statistics.py`, `06_erp_waveforms.py` | Picture-locked amplitudes in five windows; grand-average waveforms |
| `05_brain_behavior.py` | Correlations between ERP measures and behavior |
| `revision/revision_behavioral_audit.py` | Paired contrasts, exclusion sensitivity, position and lag-1 models |
| `revision/analysis_2026*.py`, `revision/diagnostic_20260918_ratio_denominator.py` | Position, repetition, sequential-assimilation and fixation-interval analyses |
| `revision/frp_single_fixation_models.R`, `revision/fit_lambda_saccade_covariate.R` | Single-fixation models on the superseded tables |
| `revision/figure_S4_position.py`, `revision/figures_supplement.py` | Supplementary figures of the first revision |
| `figures/figures_2026*.py` | Figures 1–5 of the first revision (the eye-movement and fixation-locked figures are no longer main figures) |

## EEG preprocessing summary

1. **Filtering**: 0.1–30 Hz bandpass, 50 Hz notch
2. **Online reference recovery**: FCz re-added to the scalp channels
3. **Re-referencing**: average of TP9 and TP10 (mastoids)
4. **ICA**: ICLabel; eye (≥ 0.8) and artefact (≥ 0.9) components rejected
5. **Epoching**: picture onset −200 to 1000 ms; fixation onset −200 to 800 ms
6. **Epoch rejection**: AutoReject for picture epochs (150 µV peak-to-peak fallback); 150 µV peak-to-peak for fixation epochs
7. **Baseline correction**: −200 to 0 ms; picture-locked tests also compare amplitudes without subtraction

## License

Data and code are released under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).