#!/usr/bin/env python3
# Gaze on the crosses between pictures (Supplement S9): extracts the interval table from the raw EyeLink EDF files.
# Produces: data/revision2/gaze_fixation_intervals.csv.gz, gaze_native_blocks.csv
# Needs the raw recordings, EEG epochs or stimulus files, which are not in this repository.
# Kept as documentation of how the tables above were derived. It ran in the lab's project
# folder as manuscript/revision-2/analyses/fixation-interval/run_fixation_interval_analysis.py; its paths refer to that layout.
"""Bounded raw EyeLink gaze analysis for reviewer point R2.4.

Run from the repository root:
  .venv/bin/python manuscript/revision-2/analyses/fixation-interval/run_fixation_interval_analysis.py

Inputs are raw EDF files only; all outputs are written beside this script.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import eyelinkio
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[4]
OUT = Path(__file__).resolve().parent
RAW = ROOT / "data"
CANONICAL = tuple(f"{x:03d}" for x in (1,2,3,4,5,6,7,8,9,10,11,12,13,14,17,18,19,20,21,22,24,25,26))
CENTER_X, CENTER_Y, CENTER_RADIUS_PX = 840.0, 525.0, 100.0
MIN_COVERAGE = 0.80
MAX_CONTIGUOUS_GAP_S = 0.100
MAX_SAMPLE_STEP_S = 0.004
BLOCK_RE = re.compile(r"^BLOCK_START\s+(ACTIVE|PASSIVE|CONSTANT)\s+rep=(\d+)\s+session=(\d+)\s+n_pics=(\d+)")
ISI_RE = re.compile(r"^ISI_ON\s+pic=(\d+)/(\d+)")
IMAGE_RE = re.compile(r"^IMAGE_ON\s+.*\spic=(\d+)/(\d+)(?:\s|$)")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def edf_for_subject(sub: str) -> Path:
    if sub == "001":
        p = RAW / "Sub001 data" / "sub001.EDF"
    else:
        p = RAW / f"sub-{sub}" / "et" / f"sub{sub}.EDF"
    if not p.exists():
        raise FileNotFoundError(p)
    return p


def msg_text(m: bytes) -> str:
    return m.decode(errors="replace").strip()


def parse_intervals(edf, sub: str) -> tuple[list[dict], list[dict], dict]:
    """Parse only native messages; return R2.4 candidate intervals and blocks."""
    messages = [(float(t), msg_text(m)) for t, m in edf.discrete["messages"]]
    intervals: list[dict] = []
    blocks: list[dict] = []
    current: dict | None = None
    pending_isi: dict | None = None
    marker = {"block_start": 0, "block_end": 0, "isi_on": 0, "image_on": 0,
              "matched_true_intervals": 0, "excluded_initial_isi": 0, "excluded_practice_isi": 0,
              "unmatched_isi": 0, "pic_mismatch": 0}
    for t, text in messages:
        bm = BLOCK_RE.match(text)
        if bm:
            if pending_isi is not None:
                marker["unmatched_isi"] += 1
                pending_isi = None
            if current is not None:
                # unclosed block is retained in QC but cannot be a normal matched source
                current["closed"] = False
                blocks.append(current)
            current = {"sub": sub, "condition": bm.group(1).lower(), "rep": int(bm.group(2)),
                       "session_order": int(bm.group(3)), "n_pics": int(bm.group(4)),
                       "block_start_s": t, "block_end_s": np.nan, "closed": False,
                       "n_isi_markers": 0, "n_image_markers": 0}
            marker["block_start"] += 1
            continue
        if current is None:
            continue
        if text.startswith("BLOCK_END"):
            if pending_isi is not None:
                marker["unmatched_isi"] += 1
                pending_isi = None
            current["block_end_s"] = t
            current["closed"] = True
            blocks.append(current)
            current = None
            marker["block_end"] += 1
            continue
        im = ISI_RE.match(text)
        if im:
            marker["isi_on"] += 1
            current["n_isi_markers"] += 1
            if pending_isi is not None:
                marker["unmatched_isi"] += 1
            pending_isi = {"isi_on_s": t, "pic": int(im.group(1)), "n_pics_marker": int(im.group(2)),
                           "condition": current["condition"], "rep": current["rep"],
                           "session_order": current["session_order"], "n_pics": current["n_pics"]}
            continue
        pm = IMAGE_RE.match(text)
        if pm:
            marker["image_on"] += 1
            current["n_image_markers"] += 1
            if pending_isi is not None:
                image_pic, image_total = int(pm.group(1)), int(pm.group(2))
                if image_pic != pending_isi["pic"] or image_total != pending_isi["n_pics_marker"]:
                    marker["pic_mismatch"] += 1
                elif pending_isi["condition"] in ("active", "passive"):
                    if pending_isi["rep"] <= 0:
                        marker["excluded_practice_isi"] += 1
                    elif pending_isi["pic"] == 1:
                        marker["excluded_initial_isi"] += 1
                    else:
                        intervals.append({**pending_isi, "sub": sub, "image_on_s": t,
                                          "interval_id": f"{sub}_{pending_isi['condition']}_r{pending_isi['rep']}_s{pending_isi['session_order']}_n{pending_isi['n_pics']}_p{pending_isi['pic']}"})
                        marker["matched_true_intervals"] += 1
                pending_isi = None
    if pending_isi is not None:
        marker["unmatched_isi"] += 1
    if current is not None:
        current["closed"] = False
        blocks.append(current)
    return intervals, blocks, marker


def overlap_any(starts: np.ndarray, ends: np.ndarray, lo: float, hi: float) -> bool:
    return bool(np.any((starts < hi) & (ends > lo)))


def weighted_metrics(times: np.ndarray, x: np.ndarray, y: np.ndarray, pupil: np.ndarray,
                     lo: float, hi: float, blink_starts: np.ndarray, blink_ends: np.ndarray) -> dict:
    """No interpolation: use only valid adjacent sample spans within the marker interval."""
    duration = hi - lo
    if duration <= 0:
        return {"rejection_reason": "nonpositive_bounds"}
    a, b = np.searchsorted(times, [lo, hi], side="left")
    t, xx, yy, pp = times[a:b], x[a:b], y[a:b], pupil[a:b]
    if t.size < 2:
        return {"rejection_reason": "too_few_samples", "duration_s": duration}
    finite = np.isfinite(xx) & np.isfinite(yy) & np.isfinite(pp) & (pp > 0) & (np.abs(xx) < 1e7) & (np.abs(yy) < 1e7)
    # A span contributes only if both sample endpoints are valid and the native clock is continuous.
    dt = np.diff(t)
    span_ok = finite[:-1] & finite[1:] & (dt > 0) & (dt <= MAX_SAMPLE_STEP_S)
    span_dt = dt[span_ok]
    coverage_s = float(span_dt.sum())
    coverage = coverage_s / duration
    d = np.hypot(xx - CENTER_X, yy - CENTER_Y)
    if coverage_s:
        mean_distance = float(np.average(d[:-1][span_ok], weights=span_dt))
        central_occupancy = float(np.average((d[:-1][span_ok] <= CENTER_RADIUS_PX).astype(float), weights=span_dt))
    else:
        mean_distance = np.nan
        central_occupancy = np.nan
    valid_index = np.flatnonzero(finite)
    first_cross_latency = np.nan
    if valid_index.size:
        crossing = valid_index[d[valid_index] <= CENTER_RADIUS_PX]
        if crossing.size:
            first_cross_latency = float(t[crossing[0]] - lo)
        last_i = valid_index[-1]
        preceding_last_distance = float(d[last_i]) if last_i >= 0 else np.nan
    else:
        preceding_last_distance = np.nan
    # Coverage spans are [t_i, t_{i+1}]. Include interval edges to quantify the largest uncovered run.
    spans = [(float(t[i]), float(t[i + 1])) for i in np.flatnonzero(span_ok)]
    merged: list[list[float]] = []
    for s, e in spans:
        if not merged or s > merged[-1][1] + 1e-12:
            merged.append([s, e])
        else:
            merged[-1][1] = max(merged[-1][1], e)
    edges = [lo]
    for s, e in merged:
        edges.extend([s, e])
    edges.append(hi)
    max_uncovered_gap_s = max([edges[i + 1] - edges[i] for i in range(0, len(edges) - 1, 2)] or [duration])
    blink_overlap = overlap_any(blink_starts, blink_ends, lo, hi)
    reason = "eligible"
    if coverage < MIN_COVERAGE:
        reason = "coverage_below_80pct"
    elif max_uncovered_gap_s > MAX_CONTIGUOUS_GAP_S:
        reason = "gap_over_100ms"
    return {"duration_s": duration, "n_samples": int(t.size), "n_valid_samples": int(finite.sum()),
            "coverage_s": coverage_s, "valid_coverage": coverage, "max_uncovered_gap_s": float(max_uncovered_gap_s),
            "blink_overlap": bool(blink_overlap), "mean_distance_px": mean_distance,
            "central_occupancy": central_occupancy, "first_cross_latency_s": first_cross_latency,
            "last_valid_distance_in_interval_px": preceding_last_distance, "rejection_reason": reason}


def preceding_position(times, x, y, pupil, onset: float) -> dict:
    i = int(np.searchsorted(times, onset, side="left")) - 1
    while i >= 0:
        if np.isfinite(x[i]) and np.isfinite(y[i]) and np.isfinite(pupil[i]) and pupil[i] > 0 and abs(x[i]) < 1e7 and abs(y[i]) < 1e7:
            return {"preceding_valid_time_s": float(times[i]),
                    "preceding_valid_lag_s": float(onset - times[i]),
                    "preceding_distance_px": float(np.hypot(x[i] - CENTER_X, y[i] - CENTER_Y))}
        i -= 1
    return {"preceding_valid_time_s": np.nan, "preceding_valid_lag_s": np.nan, "preceding_distance_px": np.nan}


def paired_test(wide: pd.DataFrame, measure: str, label: str) -> dict:
    z = wide[["active", "passive"]].dropna()
    diff = (z["active"] - z["passive"]).to_numpy(float)
    n = diff.size
    if n < 3:
        return {"contrast": label, "outcome": measure, "n": n, "status": "insufficient_paired_support"}
    res = stats.ttest_1samp(diff, 0.0)
    se = diff.std(ddof=1) / np.sqrt(n)
    critical = stats.t.ppf(.975, n - 1)
    mean = float(diff.mean())
    return {"contrast": label, "outcome": measure, "n": n, "mean_active_minus_passive": mean,
            "sd_paired_difference": float(diff.std(ddof=1)), "ci95_low": float(mean - critical * se),
            "ci95_high": float(mean + critical * se), "t": float(res.statistic), "df": n - 1,
            "p_raw": float(res.pvalue), "dz": float(mean / diff.std(ddof=1)), "status": "tested"}


def holm(rows: list[dict]) -> None:
    tested = [r for r in rows if r.get("status") == "tested"]
    ordered = sorted(tested, key=lambda r: r["p_raw"])
    prev = 0.0
    m = len(ordered)
    for rank, row in enumerate(ordered):
        adj = max(prev, min(1.0, (m - rank) * row["p_raw"]))
        row["p_holm"] = adj
        prev = adj
    for row in rows:
        if row.get("status") != "tested":
            row["p_holm"] = np.nan


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    manifests, interval_rows, block_rows, marker_rows = [], [], [], []
    for sub in CANONICAL:
        path = edf_for_subject(sub)
        edf = eyelinkio.read_edf(str(path))
        info = edf.info
        if tuple(info.get("screen_coords", [])) != (1681, 1051) or float(info.get("sfreq", 0)) != 1000.0:
            raise RuntimeError(f"Unexpected geometry or sampling rate for {path}: {info.get('screen_coords')}, {info.get('sfreq')}")
        manifests.append({"sub": sub, "edf_path": str(path.relative_to(ROOT)), "sha256": sha256(path),
                          "bytes": path.stat().st_size, "screen_coords": "1681x1051", "sfreq_hz": 1000.0})
        candidates, blocks, markers = parse_intervals(edf, sub)
        marker_rows.append({"sub": sub, **markers})
        block_rows.extend(blocks)
        times, x, y, pupil = edf["times"], edf["samples"][0], edf["samples"][1], edf["samples"][2]
        blinks = edf.discrete["blinks"]
        blink_starts = np.asarray(blinks["stime"], dtype=float)
        blink_ends = np.asarray(blinks["etime"], dtype=float)
        for row in candidates:
            metrics = weighted_metrics(times, x, y, pupil, row["isi_on_s"], row["image_on_s"], blink_starts, blink_ends)
            prev = preceding_position(times, x, y, pupil, row["isi_on_s"])
            midpoint = (row["isi_on_s"] + row["image_on_s"]) / 2
            # Store a second, independently bounded half measure under the same fixed validity rules.
            early = weighted_metrics(times, x, y, pupil, row["isi_on_s"], midpoint, blink_starts, blink_ends)
            late = weighted_metrics(times, x, y, pupil, midpoint, row["image_on_s"], blink_starts, blink_ends)
            interval_rows.append({**row, **metrics, **prev,
                                  "early_rejection_reason": early.get("rejection_reason"),
                                  "early_mean_distance_px": early.get("mean_distance_px"),
                                  "early_central_occupancy": early.get("central_occupancy"),
                                  "late_rejection_reason": late.get("rejection_reason"),
                                  "late_mean_distance_px": late.get("mean_distance_px"),
                                  "late_central_occupancy": late.get("central_occupancy")})
        del edf

    intervals = pd.DataFrame(interval_rows).sort_values(["sub", "condition", "rep", "session_order", "pic"])
    blocks_df = pd.DataFrame(block_rows).sort_values(["sub", "block_start_s"])
    manifest = pd.DataFrame(manifests)
    markers = pd.DataFrame(marker_rows)
    # A candidate must be a true between-image interval, have coherent message bounds, and pass fixed coverage.
    assert (intervals["pic"] > 1).all()
    assert (intervals["image_on_s"] > intervals["isi_on_s"]).all()
    intervals["eligible"] = intervals["rejection_reason"].eq("eligible")
    eligible = intervals[intervals["eligible"]].copy()
    for half in ("early", "late"):
        eligible[f"{half}_eligible"] = eligible[f"{half}_rejection_reason"].eq("eligible")

    # Equal-weight participants: first condition means, then paired differences.
    outcomes = ["mean_distance_px", "central_occupancy", "first_cross_latency_s", "preceding_distance_px"]
    candidate_counts = intervals.groupby(["sub", "condition"], as_index=False).size().rename(columns={"size": "n_candidate_intervals"})
    participant = eligible.groupby(["sub", "condition"], as_index=False).agg(
        n_eligible_intervals=("interval_id", "size"),
        mean_distance_px=("mean_distance_px", "mean"), central_occupancy=("central_occupancy", "mean"),
        first_cross_latency_s=("first_cross_latency_s", "mean"), n_observed_first_cross=("first_cross_latency_s", "count"),
        preceding_distance_px=("preceding_distance_px", "mean"), mean_valid_coverage=("valid_coverage", "mean"),
        n_blink_overlap=("blink_overlap", "sum"))
    participant = candidate_counts.merge(participant, on=["sub", "condition"], how="left", validate="one_to_one")
    # support gate for early/late is evaluated before testing.
    half_part = []
    for half in ("early", "late"):
        h = eligible[eligible[f"{half}_eligible"]].groupby(["sub", "condition"], as_index=False).agg(
            n_intervals=("interval_id", "size"), mean_distance_px=(f"{half}_mean_distance_px", "mean"),
            central_occupancy=(f"{half}_central_occupancy", "mean"))
        h["half"] = half
        half_part.append(h)
    half_participant = pd.concat(half_part, ignore_index=True)
    sufficient_half = (half_participant.assign(sufficient=lambda d: d["n_intervals"] >= 3)
                       .groupby(["half", "condition"])["sufficient"].sum().unstack(fill_value=0))
    early_late_supported = bool((sufficient_half.reindex(index=["early", "late"], columns=["active", "passive"], fill_value=0) >= 12).all().all())

    tests = []
    for outcome in outcomes[:3]:
        wide = participant.pivot(index="sub", columns="condition", values=outcome)
        tests.append(paired_test(wide, outcome, "active_minus_passive"))
    if early_late_supported:
        half_w = half_participant[half_participant["n_intervals"] >= 3].pivot_table(index=["sub", "half"], columns="condition", values="central_occupancy")
        hi = half_w.unstack("half")
        # Difference-in-differences: (active-passive)_late minus (active-passive)_early.
        did = pd.DataFrame({"active": (hi[("active", "late")] - hi[("passive", "late")]) - (hi[("active", "early")] - hi[("passive", "early")]),
                            "passive": np.zeros(len(hi))}, index=hi.index)
        tests.append(paired_test(did, "central_occupancy_early_late_interaction", "(active-passive)_late_minus_early"))
    holm(tests)

    coverage_summary = (intervals.groupby("condition", as_index=False).agg(
        candidates=("interval_id", "size"), eligible=("eligible", "sum"), participants_candidates=("sub", "nunique"),
        participants_eligible=("sub", lambda s: s[intervals.loc[s.index, "eligible"]].nunique()),
        mean_coverage=("valid_coverage", "mean"), median_coverage=("valid_coverage", "median"),
        blink_overlap_intervals=("blink_overlap", "sum"), coverage_rejected=("rejection_reason", lambda s: (s == "coverage_below_80pct").sum()),
        gap_rejected=("rejection_reason", lambda s: (s == "gap_over_100ms").sum())))
    early_late_support = sufficient_half.reset_index()

    manifest.to_csv(OUT / "raw_edf_manifest.csv", index=False)
    markers.to_csv(OUT / "native_marker_reconciliation.csv", index=False)
    blocks_df.to_csv(OUT / "native_blocks.csv", index=False)
    intervals.to_csv(OUT / "intervals.csv", index=False)
    participant.to_csv(OUT / "participant_condition_means.csv", index=False)
    half_participant.to_csv(OUT / "participant_half_means.csv", index=False)
    coverage_summary.to_csv(OUT / "coverage_summary.csv", index=False)
    early_late_support.to_csv(OUT / "early_late_support.csv", index=False)
    pd.DataFrame(tests).to_csv(OUT / "paired_contrasts.csv", index=False)
    report = {
        "analysis": "R2.4 raw-gaze fixation-interval analysis", "canonical_n": len(CANONICAL),
        "geometry": {"screen_coords": [1681, 1051], "center_px": [CENTER_X, CENTER_Y], "radius_px": CENTER_RADIUS_PX},
        "interval_gate": {"valid_coverage_min": MIN_COVERAGE, "max_uncovered_gap_s": MAX_CONTIGUOUS_GAP_S,
                          "max_sample_step_s": MAX_SAMPLE_STEP_S},
        "marker_totals": {k: int(markers[k].sum()) for k in markers.columns if k != "sub"},
        "interval_totals": {"candidates": int(len(intervals)), "eligible": int(len(eligible)),
                            "participants_eligible": int(eligible["sub"].nunique())},
        "early_late_supported": early_late_supported,
        "contrast_file": "paired_contrasts.csv",
        "spec_sha256": sha256(OUT / "analysis-spec.md"),
    }
    (OUT / "analysis_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
