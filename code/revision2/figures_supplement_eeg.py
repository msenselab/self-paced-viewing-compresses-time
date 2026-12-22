"""Supplementary Figures S5.1, S6.1 and S6.2 of the second revision (EEG checks).

  S5.1  picture-locked window differences, with and without baseline correction
        (data/revision/erp_windows_*.csv)
  S6.1  exploratory fixation-locked grid: three clusters x four windows x three contrasts
        (data/revision/frp_condition_comparisons.csv)
  S6.2  single-fixation mixed models at O1/Oz/O2 and the saccade-amplitude covariate
        (data/revision2/frp_reported_*.csv; refit with code/revision2/frp_single_fixation_models.R)

The input tables carry the condition names of the first submission (Scrolling, Watching,
Baseline). relabel.disp() turns them into Self-paced, Automatic and Single picture where text
is drawn. The behavioural supplementary figures (S3.1, S4.1-S4.3) are drawn by
code/revision2/figures_behavior.py.

Run from the repository root:
    python code/revision2/figures_supplement_eeg.py
PNGs are written to output/revision2/figures/.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from relabel import OLD_LABELS, OUT, ROOT, disp

RV = ROOT / "data/revision"  # tables of the first revision
R2 = ROOT / "data/revision2"
COL = {"Scrolling": "#222222", "Watching": "#d95f02", "Baseline": "#1f77b4"}
INK, MUTED, GRID = "#222222", "#6b6b6b", "#bdbdbd"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": MUTED, "xtick.color": INK, "ytick.color": INK})


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / f"{name}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("saved", OUT / f"{name}.png")


def zero(ax, axis="x"):
    (ax.axvline if axis == "x" else ax.axhline)(0, color=GRID, lw=0.8, ls="--", zorder=0)


def forest(ax, rows, series, xlabel, group_gap=0.6, legend_below=False):
    """rows: list of (group, label). series: list of dicts(name, marker, face, data{(group,label): (est, lo, hi)})."""
    y, ylab, ypos, prev = 0.0, [], {}, None
    for g, lab in rows:
        if prev is not None and g != prev:
            y += group_gap
        ypos[(g, lab)] = y
        ylab.append((y, lab))
        prev = g
        y += 1
    k = len(series)
    offs = np.linspace(-0.18, 0.18, k) if k > 1 else [0.0]
    for s, off in zip(series, offs):
        first = True
        for key, (est, lo, hi) in s["data"].items():
            if key not in ypos:
                continue
            yy = ypos[key] + off
            ax.plot([lo, hi], [yy, yy], color=s.get("line", INK), lw=1.2, zorder=2)
            ax.plot(est, yy, s["marker"], ms=6, mfc=s["face"], mec=INK, mew=0.9, zorder=3,
                    label=disp(s["name"]) if first else None)
            first = False
    ax.set_yticks([p for p, _ in ylab])
    ax.set_yticklabels([disp(l) for _, l in ylab])
    ax.invert_yaxis()
    zero(ax)
    ax.set_xlabel(disp(xlabel))
    # group headers
    seen = []
    for (g, _), p in ypos.items():
        if g and g not in seen:
            seen.append(g)
            ax.text(-0.02, p - 0.62, g, transform=ax.get_yaxis_transform(), ha="right", va="bottom",
                    fontsize=8.5, fontweight="bold", color=INK)
    h, l = ax.get_legend_handles_labels()
    uniq = dict(zip(l, h))
    if len(series) > 1:
        if legend_below:
            ax.legend(uniq.values(), uniq.keys(), frameon=False, fontsize=8, ncol=len(series),
                      loc="upper center", bbox_to_anchor=(0.5, -0.32), handletextpad=0.3, columnspacing=1.2)
        else:
            ax.legend(uniq.values(), uniq.keys(), frameon=False, fontsize=8, loc="best")
    return ypos


def t_ci(diff, t, df=22):
    se = diff / t
    q = stats.t.ppf(0.975, df)
    return diff - q * se, diff + q * se


# ---------------------------------------------------------------- S5.1 ERP windows
bc = pd.read_csv(RV / "erp_windows_baseline_corrected.csv")
uc = pd.read_csv(RV / "erp_windows_uncorrected.csv")
lab = {"P1_like_early_positive": "P1-like (80–130 ms)", "P2_like_posterior_positive": "P2-like (140–300 ms)"}
wl = lambda w, l: lab.get(w, "LPP (300–500 ms)" if "LPP" in w.upper() or "late" in w.lower() else l)
dat = lambda d: {("", wl(x.window, x.window_label)): (x.mean_diff_uV, x.ci95_low_uV, x.ci95_high_uV) for x in d.itertuples()}
fig, ax = plt.subplots(figsize=(4.6, 2.2))
forest(ax, [("", wl(x.window, x.window_label)) for x in bc.itertuples()], [
    {"name": "Baseline-corrected", "marker": "o", "face": INK, "data": dat(bc)},
    {"name": "Uncorrected", "marker": "o", "face": "white", "data": dat(uc)}],
    "Scrolling − Watching (µV)", legend_below=True)
save(fig, "figS5_1_erp_windows")

# ---------------------------------------------------------------- S6.1 FRP grid
fr = pd.read_csv(RV / "frp_condition_comparisons.csv")
fr = fr[fr.cluster.isin(["occipital", "posterior", "frontal"])].copy()
fr["lo"], fr["hi"] = zip(*[t_ci(d, t) for d, t in zip(fr.mean_diff_uv, fr.t_stat)])
wins = [("lambda", "Lambda\n60–120"), ("N1", "N1\n120–200"), ("P2", "P2\n200–350"), ("late", "Late\n350–600")]
comps = [("active_vs_passive", "Scrolling − Watching", "D", INK),
         ("active_vs_constant", "Scrolling − Baseline", "s", "white"),
         ("passive_vs_constant", "Watching − Baseline", "o", COL["Watching"])]
fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.7), sharey=True)
for ax, cl in zip(axes, ["occipital", "posterior", "frontal"]):
    for j, (ckey, cname, mk, face) in enumerate(comps):
        for i, (wkey, _) in enumerate(wins):
            x = fr[(fr.cluster == cl) & (fr.comparison == ckey) & fr.window.str.lower().str.startswith(wkey.lower())]
            if x.empty:
                continue
            x = x.iloc[0]
            xx = i + (j - 1) * 0.22
            ax.plot([xx, xx], [x.lo, x.hi], color=INK, lw=1.1, zorder=2)
            ax.plot(xx, x.mean_diff_uv, mk, ms=5.5, mfc=face, mec=INK, mew=0.9, zorder=3,
                    label=disp(cname) if (i == 0 and cl == "occipital") else None)
    zero(ax, "y")
    ax.set_xticks(range(4))
    ax.set_xticklabels([w for _, w in wins], fontsize=7.5)
    ax.set_title(cl.capitalize(), loc="left")
axes[0].set_ylabel("Paired difference (µV)")
fig.legend(loc="lower center", ncol=3, frameon=False, fontsize=8, bbox_to_anchor=(0.5, -0.02))
fig.tight_layout(rect=(0, 0.07, 1, 1))
fig.savefig(OUT / "figS6_1_frp_grid.png", dpi=300, bbox_inches="tight")
plt.close(fig)
print("saved", OUT / "figS6_1_frp_grid.png")

# ---------------------------------------------------------------- S6.2 single-fixation models
# occipital (O1, Oz, O2) fits with the recovered image labels of the participant who restarted
mm = pd.read_csv(R2 / "frp_reported_window_contrasts.csv").query("cluster == 'occipital'")
sign = {"active_minus_passive": ("Scrolling − Watching", 1), "active_minus_constant": ("Scrolling − Baseline", 1),
        "constant_minus_passive": ("Watching − Baseline", -1)}
wl6 = {"lambda": "Lambda", "N1_frp": "N1", "P2_frp": "P2", "Late_frp": "Late"}
cm = (pd.read_csv(R2 / "frp_reported_saccade_covariate_models.csv")
      .query("cluster == 'occipital' and term == 'condition'").set_index("model"))
cov = {}
for tag, lab in [("m0", "Without saccade amplitude"), ("m1", "With saccade amplitude")]:
    est, se = cm.loc[tag, "estimate_uv"], cm.loc[tag, "se"]
    cov[lab] = (est, est - 1.96 * se, est + 1.96 * se)
fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.6), gridspec_kw={"width_ratios": [1.6, 1]})
ax = axes[0]
for j, (ck, (cname, sg)) in enumerate(sign.items()):
    mk, face = {0: ("D", INK), 1: ("s", "white"), 2: ("o", COL["Watching"])}[j]
    for i, (wk, wlab) in enumerate(wl6.items()):
        x = mm[(mm.window == wk) & (mm.contrast == ck)]
        if x.empty:
            continue
        x = x.iloc[0]
        est, lo, hi = sg * x.estimate_uv, sorted([sg * x.ci_low, sg * x.ci_high])[0], sorted([sg * x.ci_low, sg * x.ci_high])[1]
        xx = i + (j - 1) * 0.22
        ax.plot([xx, xx], [lo, hi], color=INK, lw=1.1, zorder=2)
        ax.plot(xx, est, mk, ms=5.5, mfc=face, mec=INK, mew=0.9, zorder=3, label=disp(cname) if i == 0 else None)
zero(ax, "y")
ax.set_xticks(range(4))
ax.set_xticklabels(list(wl6.values()))
ax.set_ylabel("Model coefficient (µV)")
ax.set_title("A  Occipital, crossed participant and image effects", loc="left", fontsize=8.5)
# round 2: the longer contrast names need 7 pt and tighter columns to fit the width the round-1 legend had
ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.14), handletextpad=0.3,
          **({"fontsize": 8} if OLD_LABELS else {"fontsize": 7, "columnspacing": 1.0}))
ax = axes[1]
for i, (lab, (est, lo, hi)) in enumerate(cov.items()):
    ax.plot([i, i], [lo, hi], color=INK, lw=1.2)
    ax.plot(i, est, "D", ms=6, mfc=INK if i == 0 else "white", mec=INK)
zero(ax, "y")
ax.set_xticks([0, 1])
ax.set_xticklabels(["Without", "With"])
ax.set_xlabel("Saccade amplitude in model")
ax.set_xlim(-0.6, 1.6)
ax.set_ylabel(disp("Scrolling − Watching lambda (µV)"))
ax.set_title("B  Saccade-amplitude covariate", loc="left", fontsize=8.5)
save(fig, "figS6_2_frp_models")
