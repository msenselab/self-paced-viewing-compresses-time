# Revision-2 behavioural recovery data

`sub-008_original_blocks.csv` contains the 27 recovered formal blocks from the original recording for the same pseudonymous participant already present in the R1 public data. It is an additive revision: no R1 file is replaced or modified.

## Scope and privacy

The file contains only fields needed for the public duration and recognition analyses: pseudonymous participant and recording keys, block structure, condition, picture-count condition, logged duration and estimate, and recognition coding. `participant_id` and `recording_key` must be read as strings. The participant key remains `008`; its recovered recording key is `008:original`, distinct from the historical R1 key `008:r1` assigned by the loader.

The 27 rows are formal task blocks only. They are recovered observations, not imputed values. No slider start position, images, timing arrays, source filenames, dates, paths, or other unavailable original fields are included or inferred.

## Use

Do not concatenate this file manually with a participant-level copy of the historical data. Run `code/revision2_behavioral_recovery.py`, which loads `data/group/behavioral_trial_level.csv` as the R1 public baseline and appends these 27 rows in memory. The pooled analysis has 828 blocks from 23 participants. It writes summary tables only; it does not create a duplicate merged trial-level data file.

The block table `data/revision2/behavior_blocks_pooled.csv` holds the same 27 blocks together with all other blocks and the derived quantities (fixation-interval time, sequence position). `code/revision2/behavior_pooled_analysis.py` uses that table and checks it against this file on every run.
