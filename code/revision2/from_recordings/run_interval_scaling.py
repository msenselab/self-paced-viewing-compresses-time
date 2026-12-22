#!/usr/bin/env python3
# Follow-up analyses of the second review round; part C gives the eye-movement slopes across repetitions (Supplement S8).
# Produces: data/revision2/eye_movement_slopes_by_repetition.csv
# Needs the raw recordings, EEG epochs or stimulus files, which are not in this repository.
# Kept as documentation of how the tables above were derived. It ran in the lab's project
# folder as manuscript/revision-2/analyses/interval-scaling/run_interval_scaling.py; its paths refer to that layout.
"""Round 2 follow-up analyses A-C. Decision rules: ANALYSIS_SPEC.md (written first).

Run:  uv run python manuscript/revision-2/analyses/interval-scaling/run_interval_scaling.py
Writes CSV/JSON next to this script.
"""
from __future__ import annotations

import importlib.util
import json
import sys
import warnings
from ast import literal_eval
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats
from statsmodels.stats.multitest import multipletests

ROOT = Path(".")  # the project that holds the recordings
OUT = Path(__file__).resolve().parent
TRIAL_CSV = ROOT / "results/behavioral_20260511_exclude027/behavioral_trial_level_exclude027_20260511.csv"
EXCL = {"015", "016", "023", "027"}
LAB = {"active": "Self-paced", "passive": "Automatic", "constant": "Single picture"}
res: dict = {}


def tci(x, label=""):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    n = len(x)
    m, se = x.mean(), stats.sem(x)
    lo, hi = stats.t.interval(0.95, n - 1, loc=m, scale=se)
    t, p = stats.ttest_1samp(x, 0)
    return dict(label=label, n=n, mean=m, sd=x.std(ddof=1), ci_low=lo, ci_high=hi, t=t, p=p, dz=m / x.std(ddof=1))


def parse_list(s):
    if isinstance(s, str):
        v = literal_eval(s)
        if isinstance(v, str):
            v = literal_eval(v)
        return list(v)
    return []


raw = pd.read_csv(TRIAL_CSV)
raw["sub"] = raw["sub"].astype(str).str.zfill(3)
d = raw[(raw.phase == "time_estimation") & ~raw["sub"].isin(EXCL)].copy()
assert d["sub"].nunique() == 23
d["cond"] = d.session_type.map(LAB)
d["est"] = d.estimated_duration_s
d["T"] = d.actual_duration_s
d["position"] = ((d.session_order - 1) % 3) + 1
d["G"] = d.per_fixation_durations.map(lambda s: float(np.sum(parse_list(s))))
d["P"] = d.per_picture_durations.map(lambda s: float(np.sum(parse_list(s))))
res["slider_start_positions"] = sorted(map(float, d.estimation_start_pos.dropna().unique()))
res["block_duration_s"] = dict(mean=d["T"].mean(), sd=d["T"].std(), min=d["T"].min(), max=d["T"].max())

key = ["sub", "rep", "n_pictures"]
assert not d.duplicated(key + ["cond"]).any()
w = d.pivot(index=key, columns="cond", values=["est", "T", "G", "P", "position"])
w.columns = [f"{a}_{b.split()[0]}" for a, b in w.columns]
w = w.reset_index().dropna(subset=["est_Self-paced", "est_Automatic", "est_Single"])
res["n_triplets"] = len(w)
res["gap_time_check"] = dict(
    max_abs_G_diff_selfpaced_vs_automatic=float((w["G_Self-paced"] - w["G_Automatic"]).abs().max()),
    mean_G_seq=float(w["G_Self-paced"].mean()), mean_G_single=float(w["G_Single"].mean()),
    mean_P_seq=float(w["P_Self-paced"].mean()), corr_G_P=float(np.corrcoef(w["G_Self-paced"], w["P_Self-paced"])[0, 1]),
    corr_G_npics=float(np.corrcoef(w["G_Self-paced"], w["n_pictures"])[0, 1]),
)

# ---------------------------------------------------------------- A. scaling of the shortfall
long = []
for c in ["Self-paced", "Automatic"]:
    t = w[key].copy()
    t["seq"] = c
    t["D"] = w["est_Single"] - w[f"est_{c}"]
    t["G"] = w[f"G_{c}"]
    t["P"] = w[f"P_{c}"]
    t["T"] = w[f"T_{c}"]
    long.append(t)
L = pd.concat(long, ignore_index=True)
L["Gc"] = L.G - L.G.mean()
L["Pc"] = L.P - L.P.mean()
L["auto"] = (L.seq == "Automatic").astype(float)


def fit_mixed(formula, re_formula=None, data=L):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = smf.mixedlm(formula, data, groups=data["sub"], re_formula=re_formula).fit(reml=True)
    return m


def coef_rows(m, name):
    ci = m.conf_int()
    rows = []
    for k in m.fe_params.index:
        rows.append(dict(model=name, term=k, b=m.fe_params[k], se=m.bse[k], ci_low=ci.loc[k, 0], ci_high=ci.loc[k, 1],
                         z=m.tvalues[k], p=m.pvalues[k], converged=bool(m.converged)))
    return rows


rows = []
m1 = fit_mixed("D ~ Gc + Pc + auto")
rows += coef_rows(m1, "mixed_random_intercept")
# contrast beta_G - beta_P
cov = m1.cov_params().loc[["Gc", "Pc"], ["Gc", "Pc"]]
diff = m1.fe_params["Gc"] - m1.fe_params["Pc"]
se = float(np.sqrt(cov.loc["Gc", "Gc"] + cov.loc["Pc", "Pc"] - 2 * cov.loc["Gc", "Pc"]))
rows.append(dict(model="mixed_random_intercept", term="Gc - Pc", b=diff, se=se, ci_low=diff - 1.96 * se,
                 ci_high=diff + 1.96 * se, z=diff / se, p=2 * stats.norm.sf(abs(diff / se)), converged=bool(m1.converged)))
try:
    m2 = fit_mixed("D ~ Gc + Pc + auto", re_formula="~Gc + Pc")
    rows += coef_rows(m2, "mixed_random_slopes")
except Exception as e:  # noqa: BLE001
    res["random_slopes_error"] = str(e)
# participant fixed effects, cluster-robust
ols = smf.ols("D ~ Gc + Pc + auto + C(sub)", L).fit(cov_type="cluster", cov_kwds={"groups": L["sub"].astype("category").cat.codes})
ci = ols.conf_int()
for k in ["Gc", "Pc", "auto"]:
    rows.append(dict(model="ols_participant_FE_cluster", term=k, b=ols.params[k], se=ols.bse[k], ci_low=ci.loc[k, 0],
                     ci_high=ci.loc[k, 1], z=ols.tvalues[k], p=ols.pvalues[k], converged=True))
# two-stage: per-participant OLS slopes, then t test (22 with >= 2 repetitions)
ps = []
for s, g in L.groupby("sub"):
    if g.rep.nunique() < 2:
        continue
    b = smf.ols("D ~ Gc + Pc + auto", g).fit().params
    ps.append(dict(sub=s, bG=b["Gc"], bP=b["Pc"]))
ps = pd.DataFrame(ps)
for k, nm in [("bG", "Gc"), ("bP", "Pc")]:
    r = tci(ps[k])
    rows.append(dict(model="two_stage_participant_slopes", term=nm, b=r["mean"], se=r["sd"] / np.sqrt(r["n"]),
                     ci_low=r["ci_low"], ci_high=r["ci_high"], z=r["t"], p=r["p"], converged=True))
r = tci(ps.bG - ps.bP)
rows.append(dict(model="two_stage_participant_slopes", term="Gc - Pc", b=r["mean"], se=r["sd"] / np.sqrt(r["n"]),
                 ci_low=r["ci_low"], ci_high=r["ci_high"], z=r["t"], p=r["p"], converged=True))
res["two_stage_n_positive_bG"] = int((ps.bG > 0).sum())
res["two_stage_n"] = int(len(ps))
# separate sequence conditions
for c in ["Self-paced", "Automatic"]:
    mc = fit_mixed("D ~ Gc + Pc", data=L[L.seq == c])
    rows += coef_rows(mc, f"mixed_random_intercept_{c}")
A = pd.DataFrame(rows)
A.to_csv(OUT / "A_shortfall_scaling_models.csv", index=False)

# secondary: shortfall by block length
bl = []
cell = d.groupby(["sub", "cond", "n_pictures"]).agg(est=("est", "mean"), G=("G", "mean"), T=("T", "mean")).reset_index()
cw = cell.pivot(index=["sub", "n_pictures"], columns="cond", values="est").reset_index()
gw = cell[cell.cond == "Self-paced"].set_index(["sub", "n_pictures"])[["G", "T"]]
for n, g in cw.groupby("n_pictures"):
    seq = (g["Self-paced"] + g["Automatic"]) / 2
    for nm, x in [("Single - Self-paced", g["Single picture"] - g["Self-paced"]),
                  ("Single - Automatic", g["Single picture"] - g["Automatic"]),
                  ("Single - mean sequence", g["Single picture"] - seq)]:
        r = tci(x, nm)
        r.update(n_pictures=n, mean_gap_time=float(gw.xs(n, level="n_pictures").G.mean()) - 0.85,
                 mean_block_duration=float(gw.xs(n, level="n_pictures")["T"].mean()))
        bl.append(r)
BL = pd.DataFrame(bl)
BL.to_csv(OUT / "A_shortfall_by_block_length.csv", index=False)
# linear trend of shortfall across block length (per participant slope per picture)
piv = cw.assign(D=cw["Single picture"] - (cw["Self-paced"] + cw["Automatic"]) / 2).pivot(index="sub", columns="n_pictures", values="D")
slopes = piv.apply(lambda r: np.polyfit([9, 12, 18], r.values, 1)[0], axis=1)
res["shortfall_slope_per_picture"] = tci(slopes, "s per additional picture")
res["shortfall_18_minus_9"] = tci(piv[18] - piv[9], "18 - 9 pictures")

# ---------------------------------------------------------------- B. repetition
comp = d.groupby("sub").rep.nunique()
comp = comp[comp == 4].index
dc = d[d["sub"].isin(comp)]
rc = dc.groupby(["sub", "rep", "cond"]).est.mean().unstack("cond").reset_index()
B = []
for c in ["Self-paced", "Automatic", "Single picture"]:
    x = rc.pivot(index="sub", columns="rep", values=c)
    B.append(dict(analysis="rise rep1->rep2", **tci(x[2] - x[1], c)))
    B.append(dict(analysis="change rep2->rep4", **tci(x[4] - x[2], c)))
    for r in [1, 2, 3, 4]:
        B.append(dict(analysis=f"mean rep{r}", label=c, n=len(x), mean=x[r].mean(), sd=x[r].std(ddof=1)))
rise = {c: rc.pivot(index="sub", columns="rep", values=c).pipe(lambda x: x[2] - x[1]) for c in LAB.values()}
B.append(dict(analysis="rise interaction", **tci(rise["Single picture"] - (rise["Self-paced"] + rise["Automatic"]) / 2,
                                                  "Single rise - sequence rise")))
B.append(dict(analysis="rise interaction", **tci(rise["Self-paced"] - rise["Automatic"], "Self-paced rise - Automatic rise")))
allc = rc.assign(m=rc[list(LAB.values())].mean(axis=1)).pivot(index="sub", columns="rep", values="m")
B.append(dict(analysis="rise rep1->rep2", **tci(allc[2] - allc[1], "All conditions")))
for r in [1, 2, 3, 4]:
    g = rc[rc.rep == r]
    B.append(dict(analysis=f"contrast rep{r}", **tci(g["Single picture"] - g["Self-paced"], "Single - Self-paced")))
    B.append(dict(analysis=f"contrast rep{r}", **tci(g["Single picture"] - g["Automatic"], "Single - Automatic")))
    B.append(dict(analysis=f"contrast rep{r}", **tci(g["Self-paced"] - g["Automatic"], "Self-paced - Automatic")))
# also all-available rep 1 (N=23)
r1 = d[d.rep == 1].groupby(["sub", "cond"]).est.mean().unstack()
B.append(dict(analysis="contrast rep1 N23", **tci(r1["Single picture"] - r1["Self-paced"], "Single - Self-paced")))
B.append(dict(analysis="contrast rep1 N23", **tci(r1["Single picture"] - r1["Automatic"], "Single - Automatic")))
B.append(dict(analysis="contrast rep1 N23", **tci(r1["Self-paced"] - r1["Automatic"], "Self-paced - Automatic")))
# Self-paced - Automatic by repetition x position of Automatic (all 23 where available)
pos = d[d.cond == "Automatic"].groupby(["sub", "rep"]).position.first().rename("auto_pos")
ra = d.groupby(["sub", "rep", "cond"]).est.mean().unstack("cond").join(pos).reset_index()
ra["SA"] = ra["Self-paced"] - ra["Automatic"]
for (r, p_), g in ra.groupby(["rep", "auto_pos"]):
    if len(g) > 1:
        B.append(dict(analysis=f"Self-paced - Automatic rep{r}", **tci(g.SA, f"Automatic position {int(p_)}")))
    else:
        B.append(dict(analysis=f"Self-paced - Automatic rep{r}", label=f"Automatic position {int(p_)}", n=len(g), mean=g.SA.mean()))
res["automatic_second_counts_by_rep"] = {int(r): int((g.auto_pos == 2).sum()) for r, g in ra.groupby("rep")}
pd.DataFrame(B).to_csv(OUT / "B_repetition.csv", index=False)

# ---------------------------------------------------------------- C. eye movements across repetitions
spec = importlib.util.spec_from_file_location("rep_et", ROOT / "manuscript/revision-2/analyses/repetition/run_repetition_et_timing.py")
rep_et = importlib.util.module_from_spec(spec)
sys.modules["rep_et"] = rep_et
spec.loader.exec_module(rep_et)
blocks_all, fix_all, sacc_all = [], [], []
for s in rep_et.CANONICAL_SUBJECTS:
    b, f, sc, _, _ = rep_et.parse_edf(s)
    blocks_all.append(b); fix_all.append(f); sacc_all.append(sc)
blocks_all = pd.concat(blocks_all, ignore_index=True)
fix = pd.concat(fix_all, ignore_index=True)
sacc = pd.concat(sacc_all, ignore_index=True)
bk = rep_et.behavioral_completion_keys()
blocks = blocks_all.merge(bk, on=["subject", "condition", "rep", "n_pictures"], how="inner", validate="one_to_one")
cells = rep_et.build_cell_table(blocks, fix, sacc)
nrep = cells.groupby("subject").rep.nunique()
cc = cells[cells.subject.isin(nrep[nrep == 4].index)]
C = []
for meas in ["fixation_rate_fix_per_s", "mean_fixation_duration_ms", "mean_saccade_amplitude_deg"]:
    for cond in rep_et.CONDITIONS:
        x = cc[cc.condition == cond].pivot(index="subject", columns="rep", values=meas)
        sl = x.apply(lambda r: np.polyfit(r.dropna().index.values.astype(float), r.dropna().values, 1)[0], axis=1)
        C.append(dict(measure=meas, condition=LAB[cond], **tci(sl, "slope per repetition"),
                      rep1=x[1].mean(), rep4=x[4].mean()))
C = pd.DataFrame(C)
C["p_holm"] = multipletests(C.p, method="holm")[1]
C.to_csv(OUT / "C_eye_movement_slopes.csv", index=False)


# ---------------------------------------------------------------- D. where the early rise happens (post hoc)
d["blk"] = (d.session_order - 1) * 3 + d.block_order_in_session
d["ratio"] = d.est / d["T"]
d["trend1"] = np.where(d.rep == 1, d.blk - 9, 0.0)
for r in (2, 3, 4):
    d[f"rep{r}"] = (d.rep == r).astype(float)
D = []
for dv in ["est", "ratio"]:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        md = smf.mixedlm(f"{dv} ~ C(cond, Treatment('Self-paced')) + C(n_pictures) + trend1 + rep2 + rep3 + rep4",
                         d, groups=d["sub"]).fit(reml=True)
    D += coef_rows(md, f"trajectory_{dv}")
    traj = d[d.rep <= 2].groupby("blk")[dv].agg(["mean", "count"]).reset_index()
    traj.to_csv(OUT / f"D_trajectory_first18_blocks_{dv}.csv", index=False)
r1 = d[d.rep == 1]
for c in LAB.values():
    g = r1[r1.cond == c].groupby(["sub", "block_order_in_session"]).ratio.mean().unstack()
    D.append(dict(model="rep1_within_sequence_ratio", term=f"{c}: block 3 - block 1", **{k: v for k, v in tci(g[3] - g[1]).items() if k in ("mean", "ci_low", "ci_high", "p", "n")}))
pd.DataFrame(D).to_csv(OUT / "D_early_rise.csv", index=False)

# ---------------------------------------------------------------- E. blocks beyond the 120-s response scale
over = d[d["T"] > 120]
res["over_120"] = dict(n_blocks=int(len(over)), n_total=int(len(d)), n_participants=int(over["sub"].nunique()),
                       by_condition=over.cond.value_counts().to_dict(),
                       ceiling_responses_by_condition=d[d.est >= 120].cond.value_counts().to_dict(),
                       ceiling_responses_in_over120=int((over.est >= 120).sum()))
bad = over[key].drop_duplicates().assign(bad=1)
dd = d.merge(bad, on=key, how="left")
dd = dd[dd.bad.isna()]
E = []
for lab_, frame in [("all blocks", d), ("triplets <= 120 s", dd)]:
    for dv in ["est", "ratio"]:
        ww = frame.groupby(["sub", "cond"])[dv].mean().unstack()
        rr = []
        for a, b in [("Self-paced", "Automatic"), ("Self-paced", "Single picture"), ("Automatic", "Single picture")]:
            rr.append(dict(sample=lab_, dv=dv, **tci(ww[a] - ww[b], f"{a} - {b}"), n_blocks=len(frame)))
        hp = multipletests([x["p"] for x in rr], method="holm")[1]
        for x, h in zip(rr, hp):
            x["p_holm"] = h
        E += rr
E = pd.DataFrame(E)
E.to_csv(OUT / "E_over120_sensitivity.csv", index=False)

(OUT / "results.json").write_text(json.dumps(res, indent=2, default=float))
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print(json.dumps(res, indent=2, default=float))
print("\n=== A models ===\n", A.round(3).to_string())
print("\n=== A by block length ===\n", BL[["n_pictures", "label", "n", "mean", "ci_low", "ci_high", "mean_gap_time", "mean_block_duration"]].round(2).to_string())
print("\n=== D ===\n", pd.DataFrame(D).round(4).to_string())
print("\n=== E ===\n", E.round(4).to_string())
print(res["over_120"])
