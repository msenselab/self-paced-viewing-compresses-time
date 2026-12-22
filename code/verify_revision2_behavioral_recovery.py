"""Independent checks for the revision-2 behavioural recovery release.

Usage (from the repository root):
    python code/verify_revision2_behavioral_recovery.py --output /path/to/analysis-output
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from revision2_behavioral_recovery import (
    RECOVERED_TABLE,
    analysis_tracks,
    load_revision2_data,
    paired_timing_contrasts,
    repeated_measures,
)


def close(actual: float, expected: float, label: str, tolerance: float = 1e-10) -> None:
    if not np.isclose(actual, expected, rtol=tolerance, atol=tolerance):
        raise AssertionError(f"{label}: expected {expected}, got {actual}")


def row(frame: pd.DataFrame, **query: object) -> pd.Series:
    mask = pd.Series(True, index=frame.index)
    for key, value in query.items():
        mask &= frame[key].eq(value)
    matched = frame.loc[mask]
    if len(matched) != 1:
        raise AssertionError(f"expected one row for {query}, found {len(matched)}")
    return matched.iloc[0]


def verify(output: Path) -> None:
    expected_files = {
        "timing_contrasts.csv",
        "omnibus.csv",
        "recognition_sensitivity.csv",
        "recognition_by_length.csv",
        "run_metadata.json",
    }
    actual_files = {path.name for path in output.iterdir() if path.is_file()}
    allowed_files = expected_files | {"verification.json"}
    if actual_files - allowed_files or not expected_files <= actual_files:
        raise AssertionError(f"unexpected analysis-output files: {sorted(actual_files)}")

    old, new, pooled = load_revision2_data()
    assert len(old) == 801 and len(new) == 27 and len(pooled) == 828
    assert pooled["participant_id"].nunique() == 23
    assert old["participant_id"].dtype.name.startswith("string")
    assert new["recording_key"].dtype.name.startswith("string")
    assert set(new["recording_key"]) == {"008:original"}
    assert set(old.loc[old["participant_id"].eq("008"), "recording_key"]) == {"008:r1"}
    assert not old.loc[old["participant_id"].eq("008"), "recording_key"].isin(new["recording_key"]).any()
    assert set(new.columns) == {
        "participant_id", "recording_key", "native_block_ordinal", "rep", "condition",
        "session_order", "block_order_in_session", "n_pictures", "actual_duration_s",
        "estimated_duration_s", "recognition_is_old", "recognition_response", "recognition_correct",
    }
    forbidden = {"source_edf", "image_files", "recognition_image", "estimation_start_pos", "per_picture_durations", "per_fixation_durations", "constant_image"}
    assert not forbidden & set(pd.read_csv(RECOVERED_TABLE, nrows=0).columns)

    timing_saved = pd.read_csv(output / "timing_contrasts.csv")
    timing_direct = paired_timing_contrasts(pooled, "pooled")
    pd.testing.assert_frame_equal(timing_saved, timing_direct, check_exact=False, rtol=1e-12, atol=1e-12)
    seconds = row(timing_saved, measure="seconds", contrast="active - passive")
    ratio = row(timing_saved, measure="ratio", contrast="active - passive")
    close(seconds["mean_difference"], -2.3822463768115942, "pooled seconds active-passive mean")
    close(seconds["p_holm"], 0.002605068002949281, "pooled seconds active-passive Holm p")
    close(ratio["mean_difference"], -0.03463042065642953, "pooled ratio active-passive mean")

    omnibus = pd.read_csv(output / "omnibus.csv")
    timing_omnibus = repeated_measures(pooled, ["active", "passive", "constant"], "estimated_duration_s", "pooled", "timing_3x3")
    saved_timing = omnibus.query("track == 'pooled' and scope == 'timing_3x3' and measure == 'estimated_duration_s'")
    pd.testing.assert_frame_equal(saved_timing.reset_index(drop=True), timing_omnibus, check_exact=False, rtol=1e-12, atol=1e-12)
    condition = row(omnibus, track="pooled", scope="timing_3x3", measure="estimated_duration_s", term="condition")
    close(condition["F"], 12.382326074100478, "pooled timing condition F")
    close(condition["p_GG"], 0.0014611367895040438, "pooled timing condition GG p")

    tracks = analysis_tracks(old, new, pooled)
    expected_recognition = {
        "restart_only": (801, 0.7999533722564987),
        "pooled": (828, 0.08945076217748532),
        "original_only": (819, 0.027612089313097207),
    }
    for track, (blocks, expected_p) in expected_recognition.items():
        direct = repeated_measures(tracks[track], ["active", "passive"], "accuracy", track, "recognition_2x3")
        saved = omnibus.query("track == @track and scope == 'recognition_2x3' and measure == 'accuracy'")
        pd.testing.assert_frame_equal(saved.reset_index(drop=True), direct, check_exact=False, rtol=1e-12, atol=1e-12)
        interaction = row(saved, term="condition x length")
        close(interaction["p_GG"], expected_p, f"{track} recognition interaction GG p")
        assert len(tracks[track]) == blocks

    metadata = json.loads((output / "run_metadata.json").read_text())
    assert metadata["counts"] == {"r1_blocks": 801, "recovered_blocks": 27, "pooled_blocks": 828, "participants": 23}
    (output / "verification.json").write_text(
        json.dumps(
            {
                "status": "pass",
                "checks": {
                    "r1_blocks": 801,
                    "recovered_blocks": 27,
                    "pooled_blocks": 828,
                    "participants": 23,
                    "distinct_recording_keys_for_participant_008": ["008:original", "008:r1"],
                    "pooled_timing_condition_GG_p": float(condition["p_GG"]),
                    "recognition_interaction_GG_p": {track: value[1] for track, value in expected_recognition.items()},
                },
            },
            indent=2,
        )
        + "\n"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify revision-2 behavioural recovery output.")
    parser.add_argument("--output", type=Path, required=True, help="analysis output directory to verify")
    args = parser.parse_args()
    verify(args.output)


if __name__ == "__main__":
    main()
