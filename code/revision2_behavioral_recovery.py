"""Revision-2 behavioural recovery analysis.

Combines the historical R1 public group table with the 27 recovered original
blocks for the same pseudonymous participant. The program writes only derived
summary tables to a user-supplied output directory; it never creates a merged
participant-level copy of the historical data.

Usage (from the repository root):
    python code/revision2_behavioral_recovery.py --output /path/to/output
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import linalg, stats
from statsmodels.stats.multitest import multipletests

ROOT = Path(__file__).resolve().parents[1]
R1_TABLE = ROOT / "data/group/behavioral_trial_level.csv"
RECOVERED_TABLE = ROOT / "data/behavioral_revision2/sub-008_original_blocks.csv"
CONDITIONS = ["active", "passive", "constant"]
LENGTHS = [9, 12, 18]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def as_bool(values: pd.Series) -> pd.Series:
    mapped = values.astype("string").str.strip().str.lower().map(
        {"true": True, "false": False, "1": True, "0": False}
    )
    if mapped.isna().any():
        raise ValueError("recognition correctness contains a non-Boolean value")
    return mapped.astype(bool)


def _standardize_r1() -> pd.DataFrame:
    old = pd.read_csv(R1_TABLE, dtype={"sub": "string"})
    included = old["included_analysis_subject"].astype("string").str.lower().eq("true")
    old = old.loc[included & old["phase"].eq("time_estimation")].copy()
    old["participant_id"] = old["sub"].astype("string").str.zfill(3)
    old["recording_key"] = old["participant_id"].map(lambda value: f"{value}:r1")
    old["native_block_ordinal"] = pd.NA
    old["actual_duration_s"] = pd.to_numeric(old["actual_duration_s"], errors="raise")
    old["estimated_duration_s"] = pd.to_numeric(old["estimated_duration_s"], errors="raise")
    old["recognition_correct"] = as_bool(old["recognition_correct"])
    old["recognition_is_old"] = as_bool(old["recognition_is_old"])
    old = old.rename(columns={"session_type": "condition"})
    return old[
        [
            "participant_id",
            "recording_key",
            "native_block_ordinal",
            "rep",
            "condition",
            "session_order",
            "block_order_in_session",
            "n_pictures",
            "actual_duration_s",
            "estimated_duration_s",
            "recognition_is_old",
            "recognition_response",
            "recognition_correct",
        ]
    ].copy()


def _standardize_recovered() -> pd.DataFrame:
    new = pd.read_csv(
        RECOVERED_TABLE,
        dtype={"participant_id": "string", "recording_key": "string"},
    )
    required = {
        "participant_id", "recording_key", "native_block_ordinal", "rep", "condition",
        "session_order", "block_order_in_session", "n_pictures", "actual_duration_s",
        "estimated_duration_s", "recognition_is_old", "recognition_response",
        "recognition_correct",
    }
    if set(new.columns) != required:
        raise ValueError("recovered table has an unexpected schema")
    new["participant_id"] = new["participant_id"].astype("string")
    new["recording_key"] = new["recording_key"].astype("string")
    for column in [
        "native_block_ordinal", "rep", "session_order", "block_order_in_session",
        "n_pictures", "actual_duration_s", "estimated_duration_s",
    ]:
        new[column] = pd.to_numeric(new[column], errors="raise")
    new["recognition_is_old"] = as_bool(new["recognition_is_old"])
    new["recognition_correct"] = as_bool(new["recognition_correct"])
    return new


def load_revision2_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return the R1, recovered, and pooled R2 trial tables after strict checks."""
    old = _standardize_r1()
    new = _standardize_recovered()
    if len(old) != 801 or old["participant_id"].nunique() != 23:
        raise ValueError("R1 table does not contain the expected 801 blocks from 23 participants")
    if len(new) != 27 or set(new["participant_id"]) != {"008"}:
        raise ValueError("recovered table must contain exactly 27 blocks from participant 008")
    if set(new["recording_key"]) != {"008:original"}:
        raise ValueError("recovered table must use the string recording key '008:original'")
    if old.loc[old["participant_id"].eq("008"), "recording_key"].nunique() != 1:
        raise ValueError("historical participant 008 must have one R1 recording key")
    if set(old.loc[old["participant_id"].eq("008"), "recording_key"]) != {"008:r1"}:
        raise ValueError("historical participant 008 recording key is not distinct from the original key")
    if new["condition"].value_counts().to_dict() != {"active": 9, "passive": 9, "constant": 9}:
        raise ValueError("recovered blocks must contain nine blocks per condition")
    if new.duplicated(["participant_id", "recording_key", "native_block_ordinal"]).any():
        raise ValueError("recovered blocks have duplicate participant/recording/native-block keys")

    pooled = pd.concat([old, new], ignore_index=True)
    if len(pooled) != 828 or pooled["participant_id"].nunique() != 23:
        raise ValueError("pooled R2 data must contain 828 blocks from 23 participants")
    if not pooled["condition"].isin(CONDITIONS).all():
        raise ValueError("unknown condition in behavioural data")
    pooled["ratio"] = pooled["estimated_duration_s"] / pooled["actual_duration_s"]
    pooled["accuracy"] = pooled["recognition_correct"].astype(float)
    return old, new, pooled


def paired_timing_contrasts(frame: pd.DataFrame, track: str) -> pd.DataFrame:
    rows = []
    for measure, value in [("seconds", "estimated_duration_s"), ("ratio", "ratio")]:
        means = frame.groupby(["participant_id", "condition"], as_index=False)[value].mean()
        wide = means.pivot(index="participant_id", columns="condition", values=value).reindex(columns=CONDITIONS)
        candidates = []
        for left, right in [("active", "passive"), ("active", "constant"), ("passive", "constant")]:
            difference = (wide[left] - wide[right]).dropna()
            t_stat, p_value = stats.ttest_1samp(difference, 0.0)
            candidates.append(
                {
                    "track": track,
                    "measure": measure,
                    "contrast": f"{left} - {right}",
                    "n": len(difference),
                    "mean_difference": difference.mean(),
                    "sd_difference": difference.std(ddof=1),
                    "t": t_stat,
                    "p": p_value,
                }
            )
        _, p_holm, _, _ = multipletests([item["p"] for item in candidates], method="holm")
        for item, adjusted in zip(candidates, p_holm, strict=True):
            item["p_holm"] = adjusted
            rows.append(item)
    return pd.DataFrame(rows)


def repeated_measures(frame: pd.DataFrame, conditions: list[str], measure: str, track: str, scope: str) -> pd.DataFrame:
    means = frame.groupby(["participant_id", "condition", "n_pictures"], as_index=False)[measure].mean()
    columns = pd.MultiIndex.from_product([conditions, LENGTHS], names=["condition", "n_pictures"])
    wide = means.pivot(index="participant_id", columns=["condition", "n_pictures"], values=measure).reindex(columns=columns).dropna()
    array = wide.to_numpy().reshape(len(wide), len(conditions), len(LENGTHS))
    n = len(wide)
    condition_contrast = linalg.helmert(len(conditions))
    length_contrast = linalg.helmert(len(LENGTHS))
    terms = [
        ("condition", array.mean(axis=2) @ condition_contrast.T),
        ("length", array.mean(axis=1) @ length_contrast.T),
        ("condition x length", (condition_contrast @ array @ length_contrast.T).reshape(n, -1)),
    ]
    rows = []
    for term, scores in terms:
        covariance = np.atleast_2d(np.cov(scores.T))
        df1 = scores.shape[1]
        df2 = (n - 1) * df1
        epsilon = np.trace(covariance) ** 2 / (df1 * np.trace(covariance @ covariance))
        f_stat = n * np.sum(scores.mean(axis=0) ** 2) / np.trace(covariance)
        rows.append(
            {
                "track": track,
                "scope": scope,
                "measure": measure,
                "term": term,
                "n": n,
                "df1": df1,
                "df2": df2,
                "F": f_stat,
                "p": stats.f.sf(f_stat, df1, df2),
                "epsilon_GG": epsilon,
                "p_GG": stats.f.sf(f_stat, df1 * epsilon, df2 * epsilon),
                "partial_eta_squared": f_stat / (f_stat + n - 1),
            }
        )
    return pd.DataFrame(rows)


def recognition_by_length(frame: pd.DataFrame, track: str) -> pd.DataFrame:
    cells = frame.groupby(["participant_id", "condition", "n_pictures"], as_index=False)["accuracy"].mean()
    summary = cells.groupby(["condition", "n_pictures"], as_index=False)["accuracy"].mean()
    summary.insert(0, "track", track)
    return summary


def analysis_tracks(old: pd.DataFrame, new: pd.DataFrame, pooled: pd.DataFrame) -> dict[str, pd.DataFrame]:
    original_only = pd.concat([old.loc[~old["participant_id"].eq("008")], new], ignore_index=True)
    for frame in [old, original_only]:
        frame["ratio"] = frame["estimated_duration_s"] / frame["actual_duration_s"]
        frame["accuracy"] = frame["recognition_correct"].astype(float)
    if len(original_only) != 819:
        raise ValueError("original-only sensitivity must contain 819 blocks")
    return {"restart_only": old, "pooled": pooled, "original_only": original_only}


def run_analysis(output: Path) -> None:
    if output.exists() and any(output.iterdir()):
        raise ValueError(f"output directory must be absent or empty: {output}")
    output.mkdir(parents=True, exist_ok=True)
    old, new, pooled = load_revision2_data()
    tracks = analysis_tracks(old, new, pooled)

    timing = paired_timing_contrasts(pooled, "pooled")
    omnibus = []
    recognition = []
    recognition_cells = []
    for track, frame in tracks.items():
        if track == "pooled":
            omnibus.extend(
                [
                    repeated_measures(frame, CONDITIONS, "estimated_duration_s", track, "timing_3x3"),
                    repeated_measures(frame, CONDITIONS, "ratio", track, "timing_3x3"),
                ]
            )
        omnibus.append(repeated_measures(frame, ["active", "passive"], "accuracy", track, "recognition_2x3"))
        recognition_cells.append(recognition_by_length(frame, track))
        condition_means = frame.groupby(["participant_id", "condition"], as_index=False)["accuracy"].mean()
        wide = condition_means.pivot(index="participant_id", columns="condition", values="accuracy")
        active_passive = (wide["active"] - wide["passive"]).dropna()
        recognition.append(
            {
                "track": track,
                "blocks": len(frame),
                "participants": frame["participant_id"].nunique(),
                "active_accuracy": wide["active"].mean(),
                "passive_accuracy": wide["passive"].mean(),
                "active_minus_passive": active_passive.mean(),
                "paired_t": stats.ttest_1samp(active_passive, 0.0).statistic,
                "paired_p": stats.ttest_1samp(active_passive, 0.0).pvalue,
            }
        )

    timing.to_csv(output / "timing_contrasts.csv", index=False)
    pd.concat(omnibus, ignore_index=True).to_csv(output / "omnibus.csv", index=False)
    pd.DataFrame(recognition).to_csv(output / "recognition_sensitivity.csv", index=False)
    pd.concat(recognition_cells, ignore_index=True).to_csv(output / "recognition_by_length.csv", index=False)
    (output / "run_metadata.json").write_text(
        json.dumps(
            {
                "inputs": {
                    "historical_r1_group_table_sha256": sha256(R1_TABLE),
                    "recovered_original_blocks_sha256": sha256(RECOVERED_TABLE),
                },
                "counts": {"r1_blocks": len(old), "recovered_blocks": len(new), "pooled_blocks": len(pooled), "participants": 23},
                "scope": "R1 public group data plus 27 recovered original blocks; no merged trial-level table is written.",
            },
            indent=2,
        )
        + "\n"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the revision-2 behavioural recovery analysis.")
    parser.add_argument("--output", type=Path, required=True, help="empty directory for derived summary tables")
    args = parser.parse_args()
    run_analysis(args.output)


if __name__ == "__main__":
    main()
