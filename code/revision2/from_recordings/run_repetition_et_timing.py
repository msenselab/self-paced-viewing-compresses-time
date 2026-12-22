#!/usr/bin/env python3
# Eye movements by repetition (Supplement S8) and the duration of the formal task (Methods).
# Produces: data/revision2/eye_movements_by_repetition.csv, session_timing_summary.csv
# Needs the raw recordings, EEG epochs or stimulus files, which are not in this repository.
# Kept as documentation of how the tables above were derived. It ran in the lab's project
# folder as manuscript/revision-2/analyses/repetition/run_repetition_et_timing.py; its paths refer to that layout.
"""Reviewer-2 R2.2b ET repetition and session-timing reaggregation.

Run from any directory:
    python manuscript/revision-2/analyses/repetition/run_repetition_et_timing.py

Reads the canonical raw EyeLink EDF files and existing canonical ET summaries.
Writes only files next to this script.  Definitions are frozen in ANALYSIS_SPEC.md.
"""
from __future__ import annotations

import hashlib
import json
import re
import subprocess
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import eyelinkio
from datetime import datetime

ROOT = Path(".")  # the project that holds the recordings
OUT = ROOT / "manuscript" / "revision-2" / "analyses" / "repetition"
CANONICAL_SUBJECTS = tuple(
    f"{i:03d}" for i in range(1, 28) if f"{i:03d}" not in {"015", "016", "023", "027"}
)
CONDITIONS = ("active", "passive", "constant")
COND_LABELS = {"active": "Scrolling", "passive": "Watching", "constant": "Baseline"}
PX_PER_DEG = 35.3
SENTINEL = 1e7
MARGIN = 100
SCREEN_W, SCREEN_H = 1680, 1050
BLOCK_START_RE = re.compile(r"BLOCK_START\s+(\w+)\s+rep=(\d+)\s+session=(\d+)\s+n_pics=(\d+)")
BLOCK_END_RE = re.compile(r"BLOCK_END\s+(\w+)\s+rep=(\d+)\s+duration=([-+0-9.eE]+)")


def et_path(subject: str) -> Path:
    standard = ROOT / "data" / f"sub-{subject}" / "et"
    nested = ROOT / "data" / f"sub-{subject}" / "eeg" / "et"
    folder = nested if nested.is_dir() else standard
    candidates = [folder / f"sub{subject}.EDF", folder / f"sub-{subject}.EDF", folder / f"{subject}.EDF"]
    for path in candidates:
        if path.exists():
            return path
    matches = sorted(folder.glob("*.EDF")) + sorted(folder.glob("*.edf"))
    if matches:
        return matches[0]
    raise FileNotFoundError(f"No EDF for canonical subject {subject}")


def clean_condition(value: str) -> str:
    value = value.lower().replace("geometry", "constant")
    if value not in CONDITIONS:
        raise ValueError(f"Unexpected block condition {value!r}")
    return value


def load_canonical_event_derivatives(subject: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load exactly the event derivatives used by the canonical ET summary producer."""
    folder = ROOT / "analysis" / "output" / f"sub-{subject}"
    fix_path = folder / "et_fixations.csv"
    sacc_path = folder / "et_saccades.csv"
    if not fix_path.exists() or not sacc_path.exists():
        raise FileNotFoundError(f"Missing canonical ET event derivative for retained subject {subject}")
    fix = pd.read_csv(fix_path, usecols=["stime", "etime", "duration_ms"])
    sacc = pd.read_csv(sacc_path, usecols=["stime", "etime", "amplitude"])
    fix["subject"] = subject
    sacc["subject"] = subject
    sacc = sacc.rename(columns={"amplitude": "amplitude_px"})
    return fix, sacc


def parse_edf(subject: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict, int]:
    """Return formal blocks, all fixation events, canonically cleaned saccades, and anchors."""
    edf_file = et_path(subject)
    edf = eyelinkio.read_edf(str(edf_file))
    messages = [(float(t), m.decode(errors="replace").strip()) for t, m in edf.discrete["messages"]]
    blocks: list[dict] = []
    current: dict | None = None
    starts = []
    ends = []
    for time_s, message in messages:
        if message == "EXPERIMENT_START":
            starts.append(time_s)
            continue
        if message == "EXPERIMENT_END":
            ends.append(time_s)
            continue
        start = BLOCK_START_RE.fullmatch(message)
        if start:
            if current is not None:
                raise RuntimeError(f"Unclosed block before a new block for canonical subject {subject}")
            current = {
                "subject": subject,
                "condition": clean_condition(start.group(1)),
                "rep": int(start.group(2)),
                "session": int(start.group(3)),
                "n_pictures": int(start.group(4)),
                "start_s": time_s,
            }
            continue
        end = BLOCK_END_RE.fullmatch(message)
        if end:
            if current is None:
                raise RuntimeError(f"BLOCK_END without BLOCK_START for canonical subject {subject}")
            end_condition = clean_condition(end.group(1))
            if end_condition != current["condition"] or int(end.group(2)) != current["rep"]:
                raise RuntimeError(f"Mismatched BLOCK_END for canonical subject {subject}")
            current["end_s"] = time_s
            current["logged_duration_s"] = float(end.group(3))
            if current["end_s"] <= current["start_s"]:
                raise RuntimeError(f"Nonpositive block duration for canonical subject {subject}")
            if current["rep"] > 0:
                blocks.append(current)
            current = None
    if current is not None:
        raise RuntimeError(f"Unclosed final block for canonical subject {subject}")

    block_df = pd.DataFrame(blocks)
    if block_df.empty:
        raise RuntimeError(f"No formal blocks for canonical subject {subject}")

    fix, sacc = load_canonical_event_derivatives(subject)

    anchors = {
        "experiment_start_count": len(starts),
        "experiment_end_count": len(ends),
        "experiment_start_s": starts[0] if len(starts) == 1 else np.nan,
        "experiment_end_s": ends[0] if len(ends) == 1 else np.nan,
    }
    return block_df, fix, sacc, anchors, edf_file.stat().st_size


def parse_behavioral_csv(path: Path) -> pd.DataFrame:
    """Use the project's bracket-aware CSV parsing convention."""
    with path.open("r", encoding="utf-8-sig") as handle:
        lines = handle.readlines()
    header = [h.strip().lstrip("\ufeff") for h in lines[0].strip().rstrip(",").split(",")]
    rows = []
    for line in lines[1:]:
        line = line.strip()
        if not line:
            continue
        fields, current = [], []
        in_quotes = False
        bracket_depth = 0
        for char in line:
            if char == '"' and bracket_depth == 0:
                in_quotes = not in_quotes
                current.append(char)
            elif char == "[" and in_quotes:
                bracket_depth += 1
                current.append(char)
            elif char == "]" and bracket_depth > 0:
                bracket_depth -= 1
                current.append(char)
            elif char == "," and not in_quotes and bracket_depth == 0:
                fields.append("".join(current).strip())
                current = []
            else:
                current.append(char)
        fields.append("".join(current).strip())
        rows.append({header[i]: fields[i] if i < len(fields) else "" for i in range(len(header))})
    return pd.DataFrame(rows)


def behavioral_completion_keys() -> pd.DataFrame:
    """Return the formal blocks completed in the behavioral task ledger."""
    frames = []
    for subject in CANONICAL_SUBJECTS:
        files = sorted((ROOT / "data" / f"sub-{subject}" / "beh").glob("*.csv"))
        if len(files) != 1:
            raise RuntimeError(f"Expected exactly one behavioral CSV for canonical subject {subject}")
        data = parse_behavioral_csv(files[0])
        data = data[
            data["phase"].astype(str).str.strip().eq("time_estimation")
            & data["session_type"].astype(str).str.strip().str.lower().isin(CONDITIONS)
        ].copy()
        data["rep"] = pd.to_numeric(data["rep"], errors="raise").astype(int)
        data["n_pictures"] = pd.to_numeric(data["n_pictures"], errors="raise").astype(int)
        data["condition"] = data["session_type"].astype(str).str.strip().str.lower()
        data["subject"] = subject
        frames.append(data[["subject", "condition", "rep", "n_pictures"]])
    keys = pd.concat(frames, ignore_index=True)
    if keys.duplicated().any():
        raise AssertionError("Behavioral completion ledger contains duplicate formal block keys")
    per_subject = Counter(keys.groupby("subject").size().to_list())
    if per_subject != Counter({36: 22, 9: 1}):
        raise AssertionError(f"Unexpected behavioral formal-block topology: {dict(per_subject)}")
    per_rep = keys.groupby("rep")["subject"].nunique().to_dict()
    if per_rep != {1: 23, 2: 22, 3: 22, 4: 22}:
        raise AssertionError(f"Unexpected behavioral repetition coverage: {per_rep}")
    return keys


def assign_events(events: pd.DataFrame, blocks: pd.DataFrame, value_column: str) -> pd.DataFrame:
    """Assign by start time using the canonical inclusive block-bound rule."""
    out: list[dict] = []
    for block in blocks.itertuples(index=False):
        in_block = (
            events["subject"].eq(block.subject)
            & events["stime"].ge(block.start_s)
            & events["stime"].le(block.end_s)
        )
        values = events.loc[in_block, value_column].to_numpy(float)
        out.append({
            "subject": block.subject,
            "condition": block.condition,
            "rep": block.rep,
            "session": block.session,
            "n_pictures": block.n_pictures,
            "block_duration_s": block.end_s - block.start_s,
            "n_events": int(values.size),
            "value_sum": float(values.sum()) if values.size else 0.0,
            "value_mean": float(values.mean()) if values.size else np.nan,
        })
    return pd.DataFrame(out)


def build_cell_table(blocks: pd.DataFrame, fix: pd.DataFrame, sacc: pd.DataFrame) -> pd.DataFrame:
    fix_blocks = assign_events(fix, blocks, "duration_ms").rename(
        columns={"n_events": "n_fixations", "value_sum": "fixation_duration_sum_ms"}
    )
    sacc_blocks = assign_events(sacc, blocks, "amplitude_px").rename(
        columns={"n_events": "n_saccades", "value_sum": "saccade_amplitude_sum_px"}
    )
    keys = ["subject", "condition", "rep", "session", "n_pictures", "block_duration_s"]
    per_block = fix_blocks[keys + ["n_fixations", "fixation_duration_sum_ms"]].merge(
        sacc_blocks[keys + ["n_saccades", "saccade_amplitude_sum_px"]], on=keys, validate="one_to_one"
    )
    cell_keys = ["subject", "condition", "rep"]
    cell = per_block.groupby(cell_keys, as_index=False).agg(
        n_blocks=("session", "size"),
        total_block_duration_s=("block_duration_s", "sum"),
        n_fixations=("n_fixations", "sum"),
        fixation_duration_sum_ms=("fixation_duration_sum_ms", "sum"),
        n_saccades=("n_saccades", "sum"),
        saccade_amplitude_sum_px=("saccade_amplitude_sum_px", "sum"),
    )
    cell["fixation_rate_fix_per_s"] = cell["n_fixations"] / cell["total_block_duration_s"]
    cell["mean_fixation_duration_ms"] = cell["fixation_duration_sum_ms"] / cell["n_fixations"]
    cell["mean_saccade_amplitude_deg"] = (cell["saccade_amplitude_sum_px"] / cell["n_saccades"]) / PX_PER_DEG
    return cell


def validate_topology(blocks: pd.DataFrame, cells: pd.DataFrame, unmatched_raw_blocks: int) -> dict:
    blocks_per_subject = blocks.groupby("subject").size()
    topology = Counter(blocks_per_subject.to_list())
    if topology != Counter({36: 22, 9: 1}):
        raise AssertionError(f"Expected 22 subjects with 36 formal blocks and 1 with 9; got {dict(topology)}")
    if set(blocks["rep"].unique()) != {1, 2, 3, 4}:
        raise AssertionError("Formal repetitions are not exactly 1–4")
    if not (cells["n_blocks"] == 3).all():
        raise AssertionError("Every participant-condition-repetition cell must contain three blocks")
    per_rep_cond = cells.groupby(["rep", "condition"])["subject"].nunique().unstack()
    if not (per_rep_cond.loc[1] == 23).all() or not (per_rep_cond.loc[[2, 3, 4]] == 22).all().all():
        raise AssertionError("Unexpected all-available repetition coverage")
    complete_subjects = cells.groupby("subject").size()
    complete_subjects = tuple(sorted(complete_subjects[complete_subjects == 12].index))
    if len(complete_subjects) != 22:
        raise AssertionError(f"Expected 22 complete-repetition participants; found {len(complete_subjects)}")
    return {
        "formal_blocks_per_subject_distribution": {str(k): int(v) for k, v in sorted(topology.items())},
        "all_available_participants_by_repetition_condition": {
            str(rep): {cond: int(n) for cond, n in values.items()}
            for rep, values in per_rep_cond.to_dict(orient="index").items()
        },
        "n_complete_repetition_participants": len(complete_subjects),
        "unmatched_raw_edf_blocks_excluded_by_behavioral_ledger": int(unmatched_raw_blocks),
        "complete_subjects": complete_subjects,
    }


def reconstruct_saved_et_summary(cells: pd.DataFrame) -> dict:
    """Recreate saved full-condition summaries from raw events; fail on definition drift."""
    recomposed = cells.groupby(["subject", "condition"], as_index=False).agg(
        total_block_duration_s=("total_block_duration_s", "sum"),
        n_fixations=("n_fixations", "sum"),
        fixation_duration_sum_ms=("fixation_duration_sum_ms", "sum"),
        n_saccades=("n_saccades", "sum"),
        saccade_amplitude_sum_px=("saccade_amplitude_sum_px", "sum"),
    )
    recomposed["fix_rate"] = recomposed["n_fixations"] / recomposed["total_block_duration_s"]
    recomposed["mean_fix_dur"] = recomposed["fixation_duration_sum_ms"] / recomposed["n_fixations"]
    recomposed["mean_sacc_amp"] = recomposed["saccade_amplitude_sum_px"] / recomposed["n_saccades"]
    saved = []
    for subject in CANONICAL_SUBJECTS:
        path = ROOT / "analysis" / "output" / f"sub-{subject}" / "et_summary.csv"
        if not path.exists():
            raise FileNotFoundError(path)
        d = pd.read_csv(path, dtype={"subject": str})
        d["subject"] = d["subject"].astype(str).str.zfill(3)
        d = d.rename(columns={"block_type": "condition", "duration_s": "saved_duration_s"})
        saved.append(d[["subject", "condition", "n_fix", "mean_fix_dur", "saved_duration_s", "fix_rate", "n_sacc", "mean_sacc_amp"]])
    saved = pd.concat(saved, ignore_index=True)
    check = recomposed.merge(saved, on=["subject", "condition"], validate="one_to_one", suffixes=("_raw", "_saved"))
    pairs = {
        "n_fixations": ("n_fixations", "n_fix"),
        "total_block_duration_s": ("total_block_duration_s", "saved_duration_s"),
        "fix_rate": ("fix_rate", "fix_rate"),
        "n_saccades": ("n_saccades", "n_sacc"),
        "mean_fix_dur": ("mean_fix_dur", "mean_fix_dur"),
        "mean_sacc_amp": ("mean_sacc_amp", "mean_sacc_amp"),
    }
    max_abs = {}
    for label, (raw_col, saved_col) in pairs.items():
        if raw_col == saved_col:
            raw = check[f"{raw_col}_raw"]
            saved_values = check[f"{saved_col}_saved"]
        else:
            raw = check[raw_col]
            saved_values = check[saved_col]
        err = float(np.nanmax(np.abs(raw.to_numpy(float) - saved_values.to_numpy(float))))
        max_abs[label] = err
        if err > 1e-8:
            raise AssertionError(f"Canonical ET summary reconstruction failed for {label}: max error={err}")
    return {"n_subject_condition_rows": int(len(check)), "max_absolute_error": max_abs}


def summarize_et(cells: pd.DataFrame, complete_subjects: tuple[str, ...]) -> pd.DataFrame:
    rows: list[dict] = []
    for scope, table in [
        ("all_available_repetition_cells", cells),
        ("complete_repetition_participants", cells[cells["subject"].isin(complete_subjects)].copy()),
    ]:
        for (condition, rep), d in table.groupby(["condition", "rep"], sort=True):
            if not (d["n_blocks"] == 3).all():
                raise AssertionError("A summarized cell lacks its three source blocks")
            row = {
                "analysis_scope": scope,
                "condition": COND_LABELS[condition],
                "condition_code": condition,
                "repetition": int(rep),
                "n_participants": int(d["subject"].nunique()),
                "n_participant_cells": int(len(d)),
                "n_blocks": int(d["n_blocks"].sum()),
                "total_block_duration_s": float(d["total_block_duration_s"].sum()),
                "total_fixations": int(d["n_fixations"].sum()),
                "total_saccades": int(d["n_saccades"].sum()),
            }
            for column, stem in [
                ("fixation_rate_fix_per_s", "fixation_rate_fix_per_s"),
                ("mean_fixation_duration_ms", "mean_fixation_duration_ms"),
                ("mean_saccade_amplitude_deg", "mean_saccade_amplitude_deg"),
            ]:
                values = d[column].dropna()
                row[f"{stem}_mean"] = float(values.mean())
                row[f"{stem}_sd"] = float(values.std(ddof=1)) if len(values) > 1 else np.nan
                row[f"{stem}_n"] = int(len(values))
            rows.append(row)
    result = pd.DataFrame(rows)
    return result.sort_values(["analysis_scope", "repetition", "condition_code"]).reset_index(drop=True)


# One retained participant's task was restarted after 27 formal blocks. The EEG recording of the
# first run is <subject>.vmrk and that of the restart is listed here; the eye-tracker file of the
# first run is the canonical EDF. Duration estimates exist only for the nine blocks after the restart.
EEG_RESTART_RUNS = {"008": ("0085",)}
EEG_BLOCK_START = {10, 20, 30}      # self-paced, automatic, single-picture block start
EEG_PICTURE_ONSET = {12, 22, 32}
PRACTICE_N_PICTURES = 3


def read_eeg_markers(vmrk: Path) -> pd.DataFrame:
    """Stimulus markers of one BrainVision recording with wall-clock times.

    Samples are contiguous within a recording segment only; every "New Segment" marker carries the
    recorder's date and time, so a paused recording still yields correct elapsed time.
    """
    header = vmrk.with_suffix(".vhdr").read_text(errors="replace")
    sample_s = float(re.search(r"SamplingInterval=([\d.]+)", header).group(1)) / 1e6
    rows, segment = [], None
    pattern = re.compile(r"^Mk\d+=([^,]*),([^,]*),(\d+),\d+,\d+(?:,(\d{20}))?", re.M)
    for m in pattern.finditer(vmrk.read_text(errors="replace")):
        kind, label, position, stamp = m.group(1), m.group(2), int(m.group(3)), m.group(4)
        if kind == "New Segment":
            start = pd.Timestamp(datetime.strptime(stamp[:14], "%Y%m%d%H%M%S")) + pd.Timedelta(microseconds=int(stamp[14:]))
            segment = (position, start)
        elif kind == "Stimulus":
            if segment is None:
                raise RuntimeError(f"Stimulus marker before the first segment in {vmrk.name}")
            rows.append({"code": int(label.replace("S", "").strip()),
                         "time": segment[1] + pd.Timedelta(seconds=(position - segment[0]) * sample_s)})
    return pd.DataFrame(rows)


def eeg_formal_blocks(subject: str) -> pd.DataFrame:
    """Formal viewing blocks of one participant on the EEG recorder's wall clock."""
    folder = ROOT / "data" / f"sub-{subject}" / "eeg"
    frames = []
    for run in (subject, *EEG_RESTART_RUNS.get(subject, ())):
        events = read_eeg_markers(folder / f"{run}.vmrk")
        blocks, current, n_pictures = [], None, 0
        for event in events.itertuples(index=False):
            if event.code in EEG_BLOCK_START:
                current, n_pictures = event, 0
            elif current is not None and event.code in EEG_PICTURE_ONSET:
                n_pictures += 1
            elif current is not None and event.code == current.code + 9:
                blocks.append({"code": current.code, "start": current.time, "end": event.time, "n_pictures": n_pictures})
                current = None
        run_blocks = pd.DataFrame(blocks)
        first = run_blocks.iloc[0]
        if first["code"] == 10 and first["n_pictures"] == PRACTICE_N_PICTURES:
            run_blocks = run_blocks.iloc[1:]         # the three-picture practice block that opens a run
        frames.append(run_blocks)
    formal = pd.concat(frames, ignore_index=True)
    formal["duration_s"] = (formal["end"] - formal["start"]).dt.total_seconds()
    if len(formal) != 36:
        raise AssertionError(f"Expected 36 formal blocks in the EEG markers of subject {subject}; found {len(formal)}")
    return formal


def eeg_clock_spans(et_blocks: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """First formal block start to last formal block end per participant, in elapsed wall-clock time."""
    rows, worst = [], 0.0
    for subject in CANONICAL_SUBJECTS:
        formal = eeg_formal_blocks(subject)
        rows.append({"subject": subject, "span_s": float((formal["end"].max() - formal["start"].min()).total_seconds())})
        if subject not in EEG_RESTART_RUNS:
            # Same 36 blocks on both clocks: summed block time must agree.
            et = et_blocks[et_blocks["subject"] == subject]
            difference = abs(float((et["end_s"] - et["start_s"]).sum()) - float(formal["duration_s"].sum()))
            worst = max(worst, difference)
            if difference > 2.0:
                raise AssertionError(f"Summed block time differs between EEG and EyeLink clocks for subject {subject}: {difference:.2f} s")
    return pd.DataFrame(rows), {"max_abs_summed_block_time_difference_s_eeg_vs_eyelink": worst,
                                "restarted_participants_spanning_two_eeg_recordings": len(EEG_RESTART_RUNS)}


def timing_table(blocks: pd.DataFrame, all_raw_blocks: pd.DataFrame, anchors: dict) -> tuple[pd.DataFrame, dict]:
    formal_rows = []
    for subject, d in blocks.groupby("subject"):
        formal_rows.append({"subject": subject, "span_s": float(d["end_s"].max() - d["start_s"].min())})
    formal = pd.DataFrame(formal_rows)
    exp_rows = []
    message_anchor_counts = Counter()
    raw_counts = all_raw_blocks.groupby("subject").size()
    selected_counts = blocks.groupby("subject").size()
    for subject, value in anchors.items():
        start_count = value["experiment_start_count"]
        end_count = value["experiment_end_count"]
        message_anchor_counts[(start_count, end_count)] += 1
        start, end = value["experiment_start_s"], value["experiment_end_s"]
        raw_scope_matches_ledger = raw_counts[subject] == selected_counts[subject]
        if (raw_scope_matches_ledger and start_count == 1 and end_count == 1
                and np.isfinite(start) and np.isfinite(end) and end > start):
            exp_rows.append({"subject": subject, "span_s": float(end - start)})
    experiment = pd.DataFrame(exp_rows)

    def row(estimand: str, definition: str, d: pd.DataFrame, scope_note: str, clock: str = "EyeLink message clock") -> dict:
        values = d["span_s"].to_numpy(float)
        return {
            "timing_estimand": estimand,
            "clock": clock,
            "anchor_definition": definition,
            "n_participants": int(len(values)),
            "mean_minutes": float(values.mean() / 60),
            "sd_minutes": float(values.std(ddof=1) / 60) if len(values) > 1 else np.nan,
            "median_minutes": float(np.median(values) / 60),
            "min_minutes": float(values.min() / 60),
            "max_minutes": float(values.max() / 60),
            "scope_note": scope_note,
        }

    eeg_formal, eeg_meta = eeg_clock_spans(blocks)
    timing = pd.DataFrame([
        row(
            "first_to_last_formal_task_span_elapsed",
            "first formal block-start trigger to last formal block-end trigger (36 blocks per participant)",
            eeg_formal,
            "Primary session-length result. Elapsed time between anchors, including judgments, instructions, breaks and recalibrations (and, for the one restarted participant, the restart); excludes setup/initial calibration/practice before the first formal block and anything after the final formal block.",
            clock="EEG recorder wall clock",
        ),
        row(
            "first_to_last_formal_block_recorded_eyelink_time",
            "first behaviorally completed formal BLOCK_START (rep > 0) to last matching formal BLOCK_END (rep > 0)",
            formal,
            "NOT elapsed session time: the tracker recorded only during viewing blocks and the message times read from the EDF do not advance between recordings, so this value is close to summed block time. It was reported as session length before 11 Dec 2026 in error.",
        ),
        row(
            "experiment_message_span",
            "EXPERIMENT_START to EXPERIMENT_END exact message pair",
            experiment,
            "NOT elapsed session time, for the same reason as the row above. Reported only where raw EDF formal blocks exactly match the behavioral completion ledger.",
        ),
    ])
    metadata = {
        "formal_task_anchor_n": int(len(formal)),
        "experiment_message_anchor_n": int(len(experiment)),
        "eeg_clock": eeg_meta,
        "experiment_start_end_count_distribution": {f"{a}/{b}": int(n) for (a, b), n in sorted(message_anchor_counts.items())},
        "total_apparatus_time_status": "unresolved: no verified setup-start and terminal apparatus/end anchor in the task messages; not inferred from block durations or EDF extent",
    }
    return timing, metadata


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_head() -> str:
    try:
        return subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return "unavailable"


def write_report(et_summary: pd.DataFrame, timing: pd.DataFrame, validation: dict) -> None:
    def metric_table(scope: str) -> list[str]:
        d = et_summary[et_summary["analysis_scope"] == scope]
        lines = ["| Rep. | Condition | Cells | Fixation rate, M (SD) [n] | Fixation duration, M (SD) ms [n] | Saccade amplitude, M (SD) ° [n] | Blocks | Fixations | Saccades |", "|---:|---|---:|---:|---:|---:|---:|---:|---:|"]
        for r in d.itertuples(index=False):
            lines.append(
                f"| {r.repetition} | {r.condition} | {r.n_participants} | {r.fixation_rate_fix_per_s_mean:.3f} ({r.fixation_rate_fix_per_s_sd:.3f}) [{r.fixation_rate_fix_per_s_n}] | {r.mean_fixation_duration_ms_mean:.1f} ({r.mean_fixation_duration_ms_sd:.1f}) [{r.mean_fixation_duration_ms_n}] | {r.mean_saccade_amplitude_deg_mean:.2f} ({r.mean_saccade_amplitude_deg_sd:.2f}) [{r.mean_saccade_amplitude_deg_n}] | {r.n_blocks} | {r.total_fixations} | {r.total_saccades} |"
            )
        return lines

    lines = [
        "# Reviewer-2 R2.2b: repetition eye tracking and session timing",
        "",
        "## Scope and verification",
        "",
        f"- Canonical retained sample: N = {validation['n_canonical_subjects']}; formal-block topology: 22 participants supplied all four repetitions and one supplied repetition 1 only.",
        "- Event definitions and cleaning are frozen in `ANALYSIS_SPEC.md` and reproduce `analysis/09_et_individual.py`. The canonical event-derivative reconstruction matched every saved participant-condition ET summary within floating-point tolerance. Eighteen raw EDF blocks absent from the behavioral completion ledger were excluded before the repetition reaggregation.",
        "- Tables are descriptive condition × repetition reaggregations; they do not test fatigue, its cause, or a condition-by-repetition interaction.",
        "",
        "## All available repetition cells",
        "",
        *metric_table("all_available_repetition_cells"),
        "",
        "Repetition 1 uses N = 23; repetitions 2–4 use N = 22 because one retained participant has only the first formal repetition.",
        "",
        "## Comparable complete-repetition sensitivity",
        "",
        *metric_table("complete_repetition_participants"),
        "",
        "This sensitivity uses the same N = 22 participants in every repetition. It is included to make repetition-to-repetition descriptive comparisons comparable, not to replace the all-available table.",
        "",
        "## Session timing",
        "",
        "| Estimand | N | Mean min (SD) | Median min | Range min |",
        "|---|---:|---:|---:|---:|",
    ]
    for r in timing.itertuples(index=False):
        lines.append(f"| {r.timing_estimand} | {r.n_participants} | {r.mean_minutes:.2f} ({r.sd_minutes:.2f}) | {r.median_minutes:.2f} | {r.min_minutes:.2f}–{r.max_minutes:.2f} |")
    lines.extend([
        "",
        "`first_to_last_formal_task_span_elapsed` is the session-length result reported in the manuscript. It is elapsed time on the EEG recorder's wall clock from the first formal block-start trigger to the last formal block-end trigger, across recording pauses. For the one participant whose task was restarted after 27 blocks, it runs from the first block of the first run to the last block of the restart. Summed block time agrees between the EEG and EyeLink clocks for every other participant (see `validation.json`).",
        "",
        "The two EyeLink rows are kept for the record only. The tracker recorded only during viewing blocks, and the message times read from the EDF do not advance between recordings, so those values are close to summed block time and are not session length. The first of them was reported as session length before 11 December 2026 in error. Neither clock measures setup time before the first block or time after the last block.",
        "",
        "## Files and reproducibility",
        "",
        "- `run_repetition_et_timing.py` is the executable producer; run it from any directory with the local project data mounted at the project root.",
        "- `et_repetition_condition_summary.csv` contains the numeric table, event totals, exposure, and both participant scopes. `session_timing_summary.csv` contains the timing estimates and exact anchor scope.",
        "- `validation.json` records parsing topology, reconstruction checks, anchor coverage, source revision, and output hashes. No participant-level rows or identifiers are exported.",
    ])
    (OUT / "evidence_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    all_blocks, all_fix, all_sacc, anchors = [], [], [], {}
    input_bytes = 0
    for subject in CANONICAL_SUBJECTS:
        blocks, fix, sacc, anchor, size = parse_edf(subject)
        all_blocks.append(blocks)
        all_fix.append(fix)
        all_sacc.append(sacc)
        anchors[subject] = anchor
        input_bytes += size
    all_raw_blocks = pd.concat(all_blocks, ignore_index=True)
    fix = pd.concat(all_fix, ignore_index=True)
    sacc = pd.concat(all_sacc, ignore_index=True)
    behavioral_keys = behavioral_completion_keys()
    blocks = all_raw_blocks.merge(
        behavioral_keys, on=["subject", "condition", "rep", "n_pictures"], how="inner", validate="one_to_one"
    )
    if len(blocks) != len(behavioral_keys):
        raise AssertionError("At least one behavioral formal block lacks a matching raw ET block")
    unmatched_raw_blocks = len(all_raw_blocks) - len(blocks)
    raw_cells = build_cell_table(all_raw_blocks, fix, sacc)
    reconstruction = reconstruct_saved_et_summary(raw_cells)
    cells = build_cell_table(blocks, fix, sacc)
    topology = validate_topology(blocks, cells, unmatched_raw_blocks)
    et_summary = summarize_et(cells, topology["complete_subjects"])
    timing, timing_meta = timing_table(blocks, all_raw_blocks, anchors)

    et_path_out = OUT / "et_repetition_condition_summary.csv"
    timing_path_out = OUT / "session_timing_summary.csv"
    et_summary.to_csv(et_path_out, index=False, float_format="%.10f")
    timing.to_csv(timing_path_out, index=False, float_format="%.10f")

    validation = {
        "analysis": "reviewer_2_R2.2b_repetition_et_and_session_timing",
        "project_git_head": git_head(),
        "n_canonical_subjects": len(CANONICAL_SUBJECTS),
        "n_raw_edf_files": len(CANONICAL_SUBJECTS),
        "raw_edf_total_bytes": input_bytes,
        "topology": {k: v for k, v in topology.items() if k != "complete_subjects"},
        "canonical_summary_reconstruction": reconstruction,
        "timing": timing_meta,
        "source_files": {
            "canonical_et_producer": "analysis/09_et_individual.py",
            "canonical_et_summary_glob": "analysis/output/sub-*/et_summary.csv",
            "task_message_source": "experiment/trials.py",
            "task_loop_source": "run_experiment.py",
            "analysis_spec": "manuscript/revision-2/analyses/repetition/ANALYSIS_SPEC.md",
        },
    }
    validation_path = OUT / "validation.json"
    validation_path.write_text(json.dumps(validation, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    write_report(et_summary, timing, validation)
    report_path = OUT / "evidence_report.md"
    validation["output_sha256"] = {
        et_path_out.name: sha256(et_path_out),
        timing_path_out.name: sha256(timing_path_out),
        report_path.name: sha256(report_path),
        "ANALYSIS_SPEC.md": sha256(OUT / "ANALYSIS_SPEC.md"),
        Path(__file__).name: sha256(Path(__file__)),
    }
    validation_path.write_text(json.dumps(validation, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    print(f"Canonical retained sample: N={len(CANONICAL_SUBJECTS)}")
    print("Formal block topology:", validation["topology"]["formal_blocks_per_subject_distribution"])
    print("Saved:", et_path_out)
    print("Saved:", timing_path_out)
    print("Saved:", report_path)
    print("Saved:", validation_path)


if __name__ == "__main__":
    main()
