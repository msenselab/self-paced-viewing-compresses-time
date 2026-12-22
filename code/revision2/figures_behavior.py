#!/usr/bin/env python3
"""Behavioural figures of the second revision (pooled data, N = 23, 828 blocks).

Draws Figure 2 and Supplementary Figures S3.1, S4.1, S4.2 and S4.3.

Run from the repository root, after code/revision2/behavior_pooled_analysis.py:
    OPENBLAS_NUM_THREADS=1 python code/revision2/figures_behavior.py

Inputs: data/revision2/behavior_blocks_pooled.csv and the result tables in
output/revision2/behavior_pooled/. Output: PNG figures and the plotted values
(plotting_values.csv, qc.json) in output/revision2/figures/. Participant summaries
are equal-weighted; all pairing and lags remain within recording.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "output/revision2/behavior_pooled"
OUT = ROOT / "output/revision2/figures"
FIG = OUT

CONDS = ["S", "A", "B"]
LABEL = {"S": "Self-paced", "A": "Automatic", "B": "Single picture"}
COL_F2 = {"S": "#000000", "A": "#D55E00", "B": "#0072B2"}
COL_SUPP = {"S": "#222222", "A": "#d95f02", "B": "#1f77b4"}
INK, MUTED, GRID = "#222222", "#6b6b6b", "#bdbdbd"
EXCLUDE = {"015", "016", "023", "027"}
EXPECTED_SUBS = {f"{n:03d}" for n in (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 17, 18, 19, 20, 21, 22, 24, 25, 26)}


def require(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def ci_t(values: pd.Series | np.ndarray) -> tuple[float, float, float]:
    x = np.asarray(pd.Series(values).dropna(), dtype=float)
    mean = float(x.mean())
    sem = stats.sem(x)
    q = stats.t.ppf(0.975, len(x) - 1)
    return mean, mean - q * sem, mean + q * sem


def bootstrap_ci(values: np.ndarray, seed: int, n_boot: int = 5000) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    boot = rng.choice(np.asarray(values, float), size=(n_boot, len(values)), replace=True).mean(axis=1)
    return tuple(np.percentile(boot, [2.5, 97.5]))


def paired_row(paired: pd.DataFrame, test: str, dv: str) -> pd.Series:
    r = paired[(paired.track == "pooled") & (paired.test == test) & (paired.dv == dv)]
    require(len(r) == 1, f"Expected one pooled paired row for {test}/{dv}, got {len(r)}")
    return r.iloc[0]


def coefficient(coeff: pd.DataFrame, model: str, term: str) -> pd.Series:
    r = coeff[(coeff.track == "pooled") & (coeff.model == model) & (coeff.term == term)]
    require(len(r) == 1 and bool(r.iloc[0].ok), f"Expected one converged coefficient for {model}/{term}")
    return r.iloc[0]


def forest(ax, rows, series, xlabel, group_gap=0.6, legend_below=False):
    y, ylab, ypos, prev = 0.0, [], {}, None
    for group, lab in rows:
        if prev is not None and group != prev:
            y += group_gap
        ypos[(group, lab)] = y
        ylab.append((y, lab))
        prev = group
        y += 1
    offsets = np.linspace(-0.18, 0.18, len(series)) if len(series) > 1 else [0.0]
    for spec, off in zip(series, offsets):
        first = True
        for key, (est, lo, hi) in spec["data"].items():
            if key not in ypos:
                continue
            yy = ypos[key] + off
            ax.plot([lo, hi], [yy, yy], color=spec.get("line", INK), lw=1.2, zorder=2)
            ax.plot(est, yy, spec["marker"], ms=6, mfc=spec["face"], mec=INK, mew=0.9, zorder=3,
                    label=spec["name"] if first else None)
            first = False
    ax.set_yticks([p for p, _ in ylab])
    ax.set_yticklabels([lab for _, lab in ylab])
    ax.invert_yaxis()
    ax.axvline(0, color=GRID, lw=0.8, ls="--", zorder=0)
    ax.set_xlabel(xlabel)
    seen = []
    for (group, _), p in ypos.items():
        if group and group not in seen:
            seen.append(group)
            ax.text(-0.02, p - 0.62, group, transform=ax.get_yaxis_transform(), ha="right", va="bottom",
                    fontsize=8.5, fontweight="bold", color=INK)
    handles, labels = ax.get_legend_handles_labels()
    unique = dict(zip(labels, handles))
    if len(series) > 1:
        if legend_below:
            ax.legend(unique.values(), unique.keys(), frameon=False, fontsize=8, ncol=len(series),
                      loc="upper center", bbox_to_anchor=(0.5, -0.32), handletextpad=0.3, columnspacing=1.2)
        else:
            ax.legend(unique.values(), unique.keys(), frameon=False, fontsize=8, loc="best")
    return ypos


def save(fig, name: str, dpi: int) -> None:
    fig.tight_layout()
    fig.savefig(FIG / f"{name}.png", dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def append_rows(rows: list[dict], figure: str, panel: str, source: str, values: dict) -> None:
    rows.append({"figure": figure, "panel": panel, "source": source, **values})


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    blocks = pd.read_csv(ROOT / "data/revision2/behavior_blocks_pooled.csv", dtype={"sub": str, "recording": str})
    paired = pd.read_csv(RESULTS / "paired.csv")
    coef = pd.read_csv(RESULTS / "coefficients.csv")
    summary = pd.read_csv(RESULTS / "summary.csv")

    main_d = blocks[~blocks["sub"].isin(EXCLUDE)].copy()
    require(set(main_d["sub"]) == EXPECTED_SUBS, "Main pooled sample is not the canonical N=23")
    require(main_d["sub"].nunique() == 23 and len(main_d) == 828, "Expected 23 participants and 828 pooled blocks")
    require(not main_d.duplicated(["sub", "recording", "run", "block"]).any(), "Duplicate recording/run/block key")
    require((main_d.groupby(["sub", "recording", "rep", "length"]).size() == 3).all(), "Incomplete within-recording triplet")
    require(set(main_d.loc[main_d["sub"] == "008", "recording"]) == {"008", "0085"}, "Both sub-008 recordings absent")
    require(summary.loc[summary.track.eq("pooled"), "blocks"].item() == 828, "Summary block count mismatch")

    # Equal-weight participant means, preserving the original Figure 2 estimator.
    subj_cond = main_d.groupby(["sub", "cond"], as_index=False)[["seconds", "ratio", "credit", "removed", "actual", "gap"]].mean()
    wide = subj_cond.pivot(index="sub", columns="cond", values=["seconds", "ratio", "credit", "removed"])
    require(wide.index.size == 23 and not wide.isna().any().any(), "Missing participant condition means")
    values: list[dict] = []

    # ---------------------------------------------------------------- Figure 2
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans", "Arial", "Liberation Sans"],
        "font.size": 8.5, "axes.titlesize": 9.5, "axes.labelsize": 8.5,
        "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
        "axes.spines.top": False, "axes.spines.right": False,
    })
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 3.0), gridspec_kw={"wspace": 0.42})
    x = np.arange(3, dtype=float)
    for ax, metric, ylabel, ylim, ref in [
        (axes[0], "seconds", "Estimated duration (s)", (0, 125), None),
        (axes[1], "ratio", "Estimate / actual", (0, 1.38), 1.0),
    ]:
        vals = wide[metric]
        for i, cond in enumerate(CONDS):
            m = vals[cond].mean()
            lo, hi = bootstrap_ci(vals[cond].to_numpy(), 20260519 + i)
            ax.bar(i, m, 0.62, color=COL_F2[cond], edgecolor="black", linewidth=0.7,
                   yerr=[[m - lo], [hi - m]], error_kw={"elinewidth": 0.8, "capsize": 2.5, "capthick": 0.8, "ecolor": "black"}, zorder=2)
            append_rows(values, "Fig2", "A" if metric == "seconds" else "B", "participant mean/bootstrap 95% CI",
                        {"condition": cond, "metric": metric, "n": 23, "estimate": m, "ci_low": lo, "ci_high": hi})
        rng = np.random.default_rng(20260519)
        for _, row in vals.loc[:, CONDS].iterrows():
            offset = rng.normal(0, 0.04)
            ax.plot(x + offset, row.to_numpy(float), color="#555555", alpha=0.18, linewidth=0.6, zorder=1)
            ax.scatter(x + offset, row.to_numpy(float), color="white", edgecolor="#333333", s=9, linewidth=0.35, alpha=0.65, zorder=3)
        ax.set_xticks(x)
        ax.set_xticklabels([LABEL[c] for c in CONDS], rotation=20, ha="right")
        ax.set_ylabel(ylabel)
        ax.set_ylim(*ylim)
        if ref is not None:
            ax.axhline(ref, color="#777777", linewidth=0.8, linestyle=(0, (4, 3)), zorder=0)
        ax.text(-0.14, 1.05, "A" if metric == "seconds" else "B", transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom")
    actual = float(subj_cond.groupby("sub").actual.mean().mean())
    axes[0].axhline(actual, color="#777777", linewidth=1.0, linestyle=(0, (5, 3)), zorder=1)
    axes[0].text(axes[0].get_xlim()[1], actual + 0.8, f"mean actual duration ({actual:.1f} s)", ha="right", va="bottom", fontsize=6.8, color="#555555")

    def bracket(ax, x0, x1, y, text):
        ax.plot([x0, x0, x1, x1], [y, y * 1.015, y * 1.015, y], color="#333333", linewidth=0.65)
        ax.text((x0 + x1) / 2, y * 1.02, text, ha="center", va="bottom", fontsize=7)

    bracket(axes[0], 0, 1, 105.0, "**")
    bracket(axes[0], 1, 2, 105.0, "**")
    bracket(axes[0], 0, 2, 114.0, "**")
    bracket(axes[1], 0, 1, 1.17, "*")
    bracket(axes[1], 1, 2, 1.17, "***")
    bracket(axes[1], 0, 2, 1.27, "***")

    ax = axes[2]
    width = 0.28
    for i, cond in enumerate(CONDS):
        raw = wide["seconds"][cond]
        credit = wide["credit"][cond]
        raw_m = raw.mean()
        credit_m = credit.mean()
        gap_m = credit_m - raw_m
        lo, hi = bootstrap_ci(raw.to_numpy(), 20260519 + i)
        ax.bar(i - width / 2, raw_m, width, color=COL_F2[cond], edgecolor="black", linewidth=0.7, zorder=2)
        ax.errorbar(i - width / 2, raw_m, yerr=[[raw_m - lo], [hi - raw_m]], color="black", capsize=2.5, linewidth=0.8, zorder=3)
        ax.bar(i + width / 2, raw_m, width, color=COL_F2[cond], edgecolor="black", linewidth=0.7, alpha=0.45, zorder=2)
        ax.bar(i + width / 2, gap_m, bottom=raw_m, width=width, facecolor="white", edgecolor="black", linewidth=0.7, hatch="////", zorder=2)
        ax.text(i + width / 2, credit_m + 1.2, f"{credit_m:.1f}", ha="center", va="bottom", fontsize=7)
        append_rows(values, "Fig2", "C", "participant mean/bootstrap 95% CI", {"condition": cond, "metric": "credit", "n": 23, "estimate": credit_m, "raw_estimate": raw_m, "gap_component": gap_m, "raw_ci_low": lo, "raw_ci_high": hi})
    ax.set_xticks(x)
    ax.set_xticklabels([LABEL[c] for c in CONDS], rotation=20, ha="right")
    ax.set_ylabel("Duration accounted for (s)")
    ax.set_ylim(0, 65)
    ax.axhline(actual, color="#777777", linewidth=1.0, linestyle=(0, (5, 3)), zorder=1)
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, facecolor="#666666", edgecolor="black", label="Raw estimate"),
                       plt.Rectangle((0, 0), 1, 1, facecolor="white", edgecolor="black", hatch="////", label="Fixation intervals")],
              frameon=False, loc="upper left", bbox_to_anchor=(0.0, 0.88), fontsize=7, handlelength=1.6,
              handletextpad=0.5, borderaxespad=0.3)
    ax.text(-0.14, 1.05, "C", transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom")
    fig.savefig(FIG / "fig2_time_compression_gap.png", dpi=600, bbox_inches="tight")
    plt.close(fig)

    # ---------------------------------------------------------------- Figure S3.1
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": MUTED, "xtick.color": INK, "ytick.color": INK})
    contrast_label = {"S-A": "Self-paced − Automatic", "S-B": "Self-paced − Single picture", "A-B": "Automatic − Single picture"}
    rows_s3 = [("", contrast_label[c]) for c in ["S-A", "S-B", "A-B"]]
    def pdat(metric: str):
        out = {}
        for code, lab in contrast_label.items():
            r = paired_row(paired, "N23 " + code, metric)
            out[("", lab)] = (r["mean"], r["lo"], r["hi"])
            append_rows(values, "S3.1", "A" if metric in {"seconds", "credit"} else "B", "paired.csv pooled N23", {"contrast": code, "metric": metric, "n": int(r.n), "estimate": r["mean"], "ci_low": r["lo"], "ci_high": r["hi"], "p": r.p, "holm_p": r.holm})
        return out
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.4))
    forest(axes[0], rows_s3, [{"name": "Raw estimate", "marker": "o", "face": "white", "data": pdat("seconds")}, {"name": "Estimate + fixation intervals", "marker": "o", "face": INK, "data": pdat("credit")}], "Paired difference (s)", legend_below=True)
    axes[0].set_title("A  Duration (s)", loc="left")
    forest(axes[1], rows_s3, [{"name": "Raw ratio", "marker": "s", "face": "white", "data": pdat("ratio")}, {"name": "Fixation-removed ratio", "marker": "s", "face": INK, "data": pdat("removed")}], "Paired difference (ratio)", legend_below=True)
    axes[1].set_yticklabels([])
    axes[1].set_title("B  Estimation ratio", loc="left")
    save(fig, "figS3_1_fixation_accounting", 300)

    # ---------------------------------------------------------------- Figure S4.1
    # Panel A preserves the original all-block participant-mean display.
    pos_mean = main_d[main_d.cond.isin(["A", "B"])].groupby(["sub", "cond", "pos"]).seconds.mean().unstack("pos")
    require(set(pos_mean.index.get_level_values("cond")) == {"A", "B"}, "S4.1 condition set mismatch")

    # Panel B follows the original exploratory lag-1 model exactly: no cross-recording lag,
    # all blocks after each recording's first sequence, participant random intercept, ML fit.
    lag_d = main_d.sort_values(["sub", "recording", "run", "block"]).copy()
    lag_d["lag"] = lag_d.groupby("recording").ratio.shift()
    lag_d = lag_d[lag_d.run > 1].copy()
    require(len(lag_d) == 756 and lag_d.lag.notna().all(), "Expected 756 within-recording lag rows")
    lag_d["lag"] = lag_d.lag - lag_d.lag.mean()
    assim = smf.mixedlm("ratio ~ cond + lag + C(length) + C(rep)", lag_d, groups=lag_d["sub"]).fit(reml=False)
    stored_g = coefficient(coef, "assim", "lag")
    require(np.isclose(assim.params["lag"], stored_g.b, atol=1e-8), "Re-fit assimilation coefficient differs from saved result")
    lag_d["prediction"] = assim.fittedvalues

    def s41_effects(data: pd.DataFrame, col: str) -> dict[str, pd.Series]:
        a = data[data.cond == "A"].groupby(["sub", "pos"])[col].mean().unstack()
        b = data[data.cond == "B"].groupby(["sub", "pos"])[col].mean().unstack()
        s = data[data.cond == "S"][["sub", "recording", "rep", "length", col]]
        a_match = data[data.cond == "A"][["sub", "recording", "rep", "length", "pos", col]]
        m = s.merge(a_match, on=["sub", "recording", "rep", "length"], suffixes=("_s", "_a"))
        m["difference"] = m[f"{col}_s"] - m[f"{col}_a"]
        split = m.groupby(["sub", "pos"])["difference"].mean().unstack()
        return {"Automatic: 3rd − 2nd": a[3] - a[2], "Single picture: 3rd − 2nd": b[3] - b[2], "S − A, Automatic after Self-paced": split[2], "S − A, Automatic after Single picture": split[3]}

    observed, predicted = s41_effects(lag_d, "ratio"), s41_effects(lag_d, "prediction")
    fig, axes = plt.subplots(1, 2, figsize=(7.8, 3.3), gridspec_kw={"width_ratios": [1, 1.05]})
    ax = axes[0]
    x0 = {"A": 0.0, "B": 1.6}
    for cond in ["A", "B"]:
        dat = pos_mean.xs(cond, level="cond").dropna()
        xs = np.array([x0[cond], x0[cond] + 0.6])
        for _, r in dat.iterrows():
            ax.plot(xs, [r[2], r[3]], color=COL_SUPP[cond], alpha=0.25, lw=0.8)
        mean = dat[[2, 3]].mean().to_numpy()
        ci_low, ci_high = [], []
        for p in [2, 3]:
            _, lo, hi = ci_t(dat[p])
            ci_low.append(lo); ci_high.append(hi)
            append_rows(values, "S4.1", "A", "blocks.csv, all-block participant mean/t 95% CI", {"condition": cond, "position": int(p), "metric": "seconds", "n": len(dat), "estimate": float(dat[p].mean()), "ci_low": lo, "ci_high": hi})
        ax.errorbar(xs, mean, yerr=[mean - np.array(ci_low), np.array(ci_high) - mean], fmt="o-", color=COL_SUPP[cond], lw=2, capsize=3, zorder=5)
    ax.set_xticks([0, 0.6, 1.6, 2.2])
    ax.set_xticklabels(["2nd\nafter\nSelf-paced", "3rd\nafter\nSingle\npicture", "2nd\nafter\nSelf-paced", "3rd\nafter\nAutomatic"], fontsize=8)
    ax.text(0.3, ax.get_ylim()[1] * 0.98, "Automatic", ha="center", va="top", color=COL_SUPP["A"], fontweight="bold")
    ax.text(1.9, ax.get_ylim()[1] * 0.98, "Single picture", ha="center", va="top", color=COL_SUPP["B"], fontweight="bold")
    ax.set_ylabel("Estimated duration (s)")
    ax.set_xlabel("Position within repetition")
    ax.set_title("A  Estimates by session position", loc="left")
    ax = axes[1]
    for i, lab in enumerate(observed):
        for source, effect, off, face in [("Observed", observed[lab], -0.15, INK), ("Assimilation model", predicted[lab], 0.15, "white")]:
            mean, lo, hi = ci_t(effect)
            ax.plot([lo, hi], [i + off] * 2, color=INK, lw=1.2, zorder=2)
            ax.plot(mean, i + off, "o", ms=6, mfc=face, mec=INK, mew=0.9, zorder=3, label=(f"Assimilation model (g = {stored_g.b:.2f})" if source != "Observed" else "Observed") if i == 0 else None)
            append_rows(values, "S4.1", "B", "within-recording lag mixed model/fitted values" if source != "Observed" else "blocks.csv observed", {"quantity": lab, "source": source, "metric": "ratio", "n": int(effect.dropna().size), "estimate": mean, "ci_low": lo, "ci_high": hi})
    ax.axvline(0, color="#999999", lw=0.8, ls="--", zorder=0)
    ax.set_yticks(range(4))
    ax.set_yticklabels(["Automatic\n3rd − 2nd", "Single picture\n3rd − 2nd", "S − A, Automatic\nafter Self-paced", "S − A, Automatic\nafter Single picture"])
    ax.invert_yaxis()
    ax.set_xlabel("Difference (estimation ratio)")
    ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.4, -0.2), ncol=2)
    ax.set_title("B  Sequential assimilation", loc="left")
    save(fig, "figS4_position_context", 300)

    # ---------------------------------------------------------------- Figure S4.2
    def add_paired_value(fig_name, panel, group, label, test):
        r = paired_row(paired, test, "seconds")
        append_rows(values, fig_name, panel, "paired.csv pooled", {"group": group, "label": label, "contrast": test, "metric": "seconds", "n": int(r.n), "estimate": r["mean"], "ci_low": r["lo"], "ci_high": r["hi"], "p": r.p})
        return (r["mean"], r["lo"], r["hi"])

    G1, G2, G3, G4 = "All blocks", "By repetition", "By context", "Sensitivity"
    sw = {(G1, "Matched pairs"): add_paired_value("S4.2", "A", G1, "Matched pairs", "N23 S-A")}
    for i in range(1, 5):
        sw[(G2, f"Repetition {i}")] = add_paired_value("S4.2", "A", G2, f"Repetition {i}", f"complete rep{i} S-A")
    sw[(G3, "Automatic right after Self-paced")] = add_paired_value("S4.2", "A", G3, "Automatic right after Self-paced", "S-A A2")
    sw[(G3, "Automatic after Single picture")] = add_paired_value("S4.2", "A", G3, "Automatic after Single picture", "S-A A3")
    sw[(G4, "First & last sequence removed")] = add_paired_value("S4.2", "A", G4, "First & last sequence removed", "inner matched pairs")
    for model, label in [("M3_seconds", "Model, seq. 2–11, no time term"), ("M4_seconds", "Model, seq. 2–11, linear order"), ("M5_seconds", "Model, seq. 2–11, repetition"), ("lag_seconds", "Lag-1 model, without lag term"), ("lag+prev_seconds", "Lag-1 model, with lag term")]:
        r = coefficient(coef, model, "cond[T.S]")
        sw[(G4, label)] = (r.b, r.lo, r.hi)
        append_rows(values, "S4.2", "A", "coefficients.csv pooled", {"group": G4, "label": label, "model": model, "term": "cond[T.S]", "metric": "seconds", "estimate": r.b, "ci_low": r.lo, "ci_high": r.hi, "p": r.p})

    # Original S4.2B's position rows compare B-A at the same position and B-S paired
    # within native recording/repetition/length. Reconstruct them from the pooled blocks.
    poswide = main_d[main_d.cond.isin(["A", "B"])].groupby(["sub", "cond", "pos"]).seconds.mean().unstack(["cond", "pos"])
    bw = {}
    for p in [2, 3]:
        mean, lo, hi = ci_t(poswide[("B", p)] - poswide[("A", p)])
        key = "Automatic 2nd\n(after Self-paced)" if p == 2 else "Automatic 3rd\n(after Single picture)"
        bw[(G3, key)] = (mean, lo, hi)
        append_rows(values, "S4.2", "B", "blocks.csv same-position participant contrast", {"group": G3, "label": key, "contrast": f"B{p}-A{p}", "metric": "seconds", "n": 23, "estimate": mean, "ci_low": lo, "ci_high": hi})
    bs = {}
    for p in [2, 3]:
        r = paired_row(paired, f"B-S B{p}", "seconds")
        key = f"Single picture {p}nd" if p == 2 else "Single picture 3rd"
        bs[(G3, key)] = (r["mean"], r["lo"], r["hi"])
        append_rows(values, "S4.2", "B", "paired.csv pooled", {"group": G3, "label": key, "contrast": f"B-S B{p}", "metric": "seconds", "n": int(r.n), "estimate": r["mean"], "ci_low": r["lo"], "ci_high": r["hi"], "p": r.p})
    for i in range(1, 5):
        bw[(G2, f"Repetition {i}")] = add_paired_value("S4.2", "B", G2, f"Repetition {i}", f"complete rep{i} B-A")
        bs[(G2, f"Repetition {i}")] = add_paired_value("S4.2", "B", G2, f"Repetition {i}", f"complete rep{i} B-S")

    fig, axes = plt.subplots(1, 2, figsize=(7.4, 4.6), gridspec_kw={"width_ratios": [1.05, 1]})
    forest(axes[0], list(sw.keys()), [{"name": "Self-paced − Automatic", "marker": "D", "face": INK, "data": sw}], "Self-paced − Automatic (s)")
    axes[0].set_title("A  Self-paced contrast", loc="left", pad=14)
    rows_b = [(G2, f"Repetition {i}") for i in range(1, 5)] + [(G3, "Automatic 2nd\n(after Self-paced)"), (G3, "Automatic 3rd\n(after Single picture)"), (G3, "Single picture 2nd"), (G3, "Single picture 3rd")]
    forest(axes[1], rows_b, [{"name": "Single picture − Automatic", "marker": "o", "face": COL_SUPP["A"], "data": bw}, {"name": "Single picture − Self-paced", "marker": "s", "face": "white", "data": bs}], "Single picture − sequence condition (s)")
    axes[1].set_title("B  Single-picture contrasts", loc="left", pad=14)
    axes[1].get_legend().remove()
    axes[1].legend(*axes[1].get_legend_handles_labels(), frameon=False, fontsize=8, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    save(fig, "figS4_2_contexts_models", 300)

    # ---------------------------------------------------------------- Figure S4.3
    samples = [("N23", "N = 23 (analysed)", "o", INK), ("N24", "N = 24", "s", "#8c8c8c"), ("N26", "N = 26", "^", "white")]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.5))
    for ax, dv, xlabel, title in [(axes[0], "seconds", "Paired difference (s)", "A  Estimate"), (axes[1], "ratio", "Paired difference (ratio)", "B  Estimation ratio")]:
        ser = []
        for sample, name, marker, face in samples:
            dct = {}
            for code, lab in contrast_label.items():
                r = paired_row(paired, f"{sample} {code}", dv)
                dct[("", lab)] = (r["mean"], r["lo"], r["hi"])
                append_rows(values, "S4.3", "A" if dv == "seconds" else "B", "paired.csv pooled", {"sample": sample, "contrast": code, "metric": dv, "n": int(r.n), "estimate": r["mean"], "ci_low": r["lo"], "ci_high": r["hi"], "p": r.p, "holm_p": r.holm})
            ser.append({"name": name, "marker": marker, "face": face, "data": dct})
        forest(ax, rows_s3, ser, xlabel)
        ax.set_title(title, loc="left")
    axes[1].set_yticklabels([])
    axes[1].get_legend().remove()
    save(fig, "figS4_3_exclusion_sensitivity", 300)

    plotting = pd.DataFrame(values)
    plotting.to_csv(OUT / "plotting_values.csv", index=False)
    images = ["fig2_time_compression_gap.png", "figS3_1_fixation_accounting.png", "figS4_position_context.png", "figS4_2_contexts_models.png", "figS4_3_exclusion_sensitivity.png"]
    qc = {"n_participants": 23, "n_blocks": 828, "n_triplets": 276, "actual_duration_mean_s": actual, "assimilation_lag_g": float(stored_g.b), "figures": {}}
    from PIL import Image
    for image in images:
        path = FIG / image
        require(path.exists() and path.stat().st_size > 10_000, f"Missing or suspicious export: {path}")
        with Image.open(path) as im:
            extrema = im.convert("L").getextrema()
            require(extrema[0] < extrema[1], f"Blank export: {path}")
            qc["figures"][image] = {"pixels": list(im.size), "bytes": path.stat().st_size, "grayscale_extrema": list(extrema)}
    (OUT / "qc.json").write_text(json.dumps(qc, indent=2) + "\n")
    print(json.dumps(qc, indent=2))


if __name__ == "__main__":
    main()
