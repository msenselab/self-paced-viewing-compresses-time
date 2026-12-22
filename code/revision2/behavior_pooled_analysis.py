"""Pooled behavioural analysis of the second revision (N = 23, 828 blocks).

Reproduces the judged-duration, fixation-interval, viewing-order, repetition and
recognition statistics of the manuscript and of Supplement S3, S4 and S7.

Input
    data/revision2/behavior_blocks_pooled.csv   one row per block (see data/revision2/README.md)

Three tracks are analysed for the participant who restarted the session (sub-008):
    pooled     both recordings, 36 blocks (reported)
    original   first recording only, 27 blocks
    prior      restart only, 9 blocks (the first-revision data)

Output (output/revision2/behavior_pooled/)
    paired.csv         paired contrasts with 95% CI, Holm p and d_z
    descriptive.csv    condition means and SDs
    anova.csv          repeated-measures ANOVAs (3 x 3, and 2 x 3 for recognition; pingouin)
    anova_gg.csv       the same ANOVAs with exact Greenhouse-Geisser epsilon (reported)
    coefficients.csv   mixed-model coefficients; diagnostics.csv has the fit checks
    lrt.csv            Condition x Repetition likelihood-ratio tests
    summary.csv        block counts, mean durations, assimilation shifts
    cells_<track>.csv  participant x condition x block-length cell means

Condition codes: S = Self-paced (active), A = Automatic (passive), B = Single picture (constant).

Run from the repository root:
    OPENBLAS_NUM_THREADS=1 python code/revision2/behavior_pooled_analysis.py
"""

from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import pingouin as pg
import statsmodels.formula.api as smf
from scipy import stats as st, optimize
from statsmodels.stats.multitest import multipletests

ROOT = Path(__file__).resolve().parents[2]
out = ROOT / "output/revision2/behavior_pooled"
out.mkdir(parents=True, exist_ok=True)
ids = {"sub": str, "recording": str}
allrows = pd.read_csv(ROOT / "data/revision2/behavior_blocks_pooled.csv", dtype=ids)
x = allrows[allrows["sub"].isin(["015", "016", "027"])]  # exclusion-sensitivity samples only
key = ["sub", "recording", "rep", "length"]
assert len(allrows) == 936 and len(x) == 108

# The block table must agree with the trial-level files it was built from.
r1 = pd.concat(
    [
        pd.read_csv(ROOT / "data/group" / f, dtype={"sub": str})
        for f in ["behavioral_trial_level.csv", "behavioral_trial_level_excluded.csv"]
    ]
)
r1 = r1[r1.phase.eq("time_estimation")].assign(
    recording=lambda d: d["sub"].replace({"008": "0085"}),
    run=lambda d: d.session_order,
    block=lambda d: d.block_order_in_session,
    seconds=lambda d: d.estimated_duration,
    actual=lambda d: d.actual_duration,
)
new = pd.read_csv(
    ROOT / "data/behavioral_revision2/sub-008_original_blocks.csv", dtype=str
).assign(
    sub="008",
    recording="008",
    run=lambda d: d.session_order.astype(int),
    block=lambda d: d.block_order_in_session.astype(int),
    seconds=lambda d: d.estimated_duration_s.astype(float),
    actual=lambda d: d.actual_duration_s.astype(float),
)
src = pd.concat([r1, new])[["sub", "recording", "run", "block", "seconds", "actual"]]
both = allrows.merge(
    src, on=["sub", "recording", "run", "block"], suffixes=("", "_src"), validate="one_to_one"
)
assert len(both) == len(allrows) == len(src)
np.testing.assert_allclose(both.seconds, both.seconds_src)
np.testing.assert_allclose(both.actual, both.actual_src)

paired = []
aovs = []
desc = []
checks = []
fits = []
terms = []
stats = []


def test(label, dv, y):
    y = y.dropna()
    n = len(y)
    mu = y.mean()
    sd = y.std()
    t, p = st.ttest_1samp(y, 0)
    hw = st.t.ppf(0.975, n - 1) * sd / np.sqrt(n)
    row = dict(
        track=track,
        test=label,
        dv=dv,
        n=n,
        mean=mu,
        sd=sd,
        lo=mu - hw,
        hi=mu + hw,
        t=t,
        p=p,
        dz=mu / sd,
    )
    paired.append(row)
    return row


def holm(rows):
    for row, h in zip(rows, multipletests([rr["p"] for rr in rows], method="holm")[1]):
        row["holm"] = h


def pairs(g, label, dv):
    w = g.groupby(["sub", "cond"])[dv].mean().unstack().dropna()
    rows = []
    for c in "SAB":
        desc.append(
            dict(
                track=track,
                sample=label,
                dv=dv,
                cond=c,
                n=len(w),
                mean=w[c].mean(),
                sd=w[c].std(),
            )
        )
    for u, z in ["SA", "SB", "AB"]:
        row = test(label + " " + u + "-" + z, dv, w[u] - w[z])
        rows.append(row)
        row["r"] = w[u].corr(w[z])
        n = len(w)
        for k, q in [("dz_lo", 0.975), ("dz_hi", 0.025)]:
            row[k] = optimize.brentq(
                lambda a: st.nct.cdf(row["t"], n - 1, a) - q, row["t"] - 4, row["t"] + 4
            ) / np.sqrt(n)
        if dv == "acc" and u + z == "SA":
            row["tost"] = st.t.cdf(abs(row["t"]) - 0.5 * np.sqrt(n), n - 1)
    holm(rows)


def anova(d, dv, tag):
    a = pg.rm_anova(
        data=d,
        dv=dv,
        within=["cond", "length"],
        subject="sub",
        detailed=True,
        effsize="np2",
    )
    a.columns = a.columns.str.replace("-", "_")
    a["track"] = track
    a["dv"] = dv
    a["scope"] = tag
    a["n"] = d["sub"].nunique()
    aovs.append(a)


def fit(name, f, d, ml=False, sl=False, vc=False):
    opts = (
        dict(re_formula="~C(length)")
        if sl
        else (dict(vc_formula={"sc": "0+C(sub_cond)"}) if vc else {})
    )
    with warnings.catch_warnings(record=True) as ww:
        warnings.simplefilter("always")
        m = smf.mixedlm(f, d, groups=d["sub"], **opts).fit(
            reml=not ml, method=["lbfgs"] if sl else None
        )
        ci = m.conf_int()
        ev = np.linalg.eigvalsh(m.cov_re) if m.cov_re.size else m.vcomp
        ok = (
            m.converged
            and np.isfinite(m.llf)
            and np.isfinite(m.bse_fe).all()
            and ev.min() > 1e-8
            and np.linalg.matrix_rank(m.model.exog) == len(m.fe_params)
        )
        fits.append(
            dict(
                track=track,
                model=name,
                formula=f,
                opt=str(opts),
                ML=ml,
                n=len(d),
                people=d["sub"].nunique(),
                ll=m.llf,
                aic=m.aic,
                minvar=ev.min(),
                conv=m.converged,
                ok=ok,
                warning=";".join(set(str(w.message) for w in ww)),
            )
        )
        for k, vv in m.fe_params.items():
            terms.append(
                dict(
                    track=track,
                    model=name,
                    term=k,
                    b=vv,
                    lo=ci.loc[k, 0],
                    hi=ci.loc[k, 1],
                    p=m.pvalues[k],
                    ok=ok,
                )
            )
        if "W3" in f:
            h = m.t_test(
                np.array(
                    [[int(k == "W3") - int(k == "B3") for k in m.fe_params.index]],
                    float,
                )
            )
            terms.append(
                dict(
                    track=track,
                    model=name,
                    term="W3-B3",
                    b=h.effect.item(),
                    lo=h.conf_int()[0, 0],
                    hi=h.conf_int()[0, 1],
                    p=h.pvalue.item(),
                    ok=ok,
                )
            )
    return m


for track, omit in [("prior", "008"), ("pooled", "-"), ("original", "0085")]:
    d = allrows[~allrows["sub"].isin(x["sub"]) & allrows.recording.ne(omit)].copy()
    assert d["sub"].nunique() == 23
    w = d.pivot(
        index=key, columns="cond", values=["seconds", "actual", "pos", "run", "ratio"]
    )
    assert not w.isna().any().any()
    print(track, len(d), len(w))
    checks.append(
        dict(
            track=track,
            blocks=len(d),
            triplets=len(w),
            mean_clock=d.groupby("sub").actual.mean().mean(),
            mean_gap=d[d.cond == "S"].groupby("sub").gap.mean().mean(),
            block_weight_clock=d.actual.mean(),
            over120=(d.actual > 120).sum(),
        )
    )
    clean = (
        d.set_index(key)
        .loc[w["actual"].max(axis=1).loc[lambda z: z <= 120].index]
        .reset_index()
    )
    for dv in ["seconds", "ratio"]:
        for tag, g in [
            ("N23", d),
            ("N24", pd.concat([d, allrows[allrows["sub"] == "027"]])),
            ("N26", pd.concat([d, allrows[allrows["sub"].isin(x["sub"])]])),
            ("max120", clean),
        ]:
            pairs(g, tag, dv)
    for dv in ["credit", "removed", "acc"]:
        pairs(d, "N23", dv)
    cell = d.groupby(["sub", "cond", "length"])[
        ["seconds", "ratio", "credit", "removed", "acc"]
    ].mean()
    cell["SD"] = d.groupby(["sub", "cond", "length"]).seconds.std()
    cell = cell.reset_index()
    cell.to_csv(out / f"cells_{track}.csv", index=False)
    for dv in ["seconds", "ratio", "credit", "removed", "acc", "SD"]:
        anova(cell.dropna(subset=[dv]), dv, "3x3")
    pairs(cell.dropna(), "variability", "SD")
    anova(cell[cell.cond != "B"], "acc", "2x3")
    for n, g in cell[cell.cond != "B"].groupby("length"):
        checks[-1]["accuracy" + str(n)] = g.acc.mean()
    wb = d[d.cond != "S"].copy()
    wb["pos3"] = (wb.pos == 3).astype(int)
    wb["rep_c"] = wb.rep - 2.5
    for dv in ["seconds", "ratio", "actual"]:
        wide = (
            wb.groupby(["sub", "cond", "pos"])[dv]
            .mean()
            .unstack(["cond", "pos"])
            .dropna()
        )
        a2, a3, b2, b3 = [wide[c, i] for c in "AB" for i in [2, 3]]
        for label, y in [
            ("B-A", ((b2 + b3) - (a2 + a3)) / 2),
            ("3-2", (a3 + b3 - a2 - b2) / 2),
            ("interaction", (a3 - a2) - (b3 - b2)),
            ("B2-A2", b2 - a2),
            ("B3-A3", b3 - a3),
        ]:
            test("position " + label, dv, y)
        holm([test("position A3-A2", dv, a3 - a2), test("position B3-B2", dv, b3 - b2)])
        if dv == "actual":
            continue
        diff = w[dv].S - w[dv].A
        by = diff.groupby(["sub", w["pos"].A]).mean().unstack()
        test("direct context change", dv, by[3] - by[2])
        test(
            "inner matched pairs",
            dv,
            diff[(w["run"].S > 1) & (w["run"].A < 12)].groupby("sub").mean(),
        )
        for pos in [2, 3]:
            test(f"S-A A{pos}", dv, by[pos])
            test(
                f"B-S B{pos}",
                dv,
                (w[dv].B - w[dv].S)[w["pos"].B == pos].groupby("sub").mean(),
            )
        fit("position_" + dv, dv + " ~ cond * pos3 + C(length) + rep_c", wb)
    # R2 repetition table requires four repetitions in one uninterrupted recording.
    complete = d.groupby("recording").rep.nunique()
    ids = complete[complete == 4].index
    assert len(ids) == 22
    rc = (
        d[d.recording.isin(ids)]
        .groupby(["sub", "rep", "cond"])
        .seconds.mean()
        .unstack()
    )
    rise = rc.xs(2, level=1) - rc.xs(1, level=1)
    for c in "SAB":
        test("rise " + c, "seconds", rise[c])
    test("rise B-sequences", "seconds", rise.B - (rise.S + rise.A) / 2)
    test("rise overall", "seconds", rise.mean(axis=1))
    test("4-2 overall", "seconds", (rc.xs(4, level=1) - rc.xs(2, level=1)).mean(axis=1))
    for i, g in rc.groupby(level=1):
        for u, z in ["SA", "BS", "BA"]:
            test(f"complete rep{i} {u}-{z}", "seconds", g[u] - g[z])
    for (i, j), g in w.groupby(["rep", w["pos"].A]):
        test(
            f"native rep{i} A{j} S-A",
            "seconds",
            (g.seconds.S - g.seconds.A).groupby("sub").mean(),
        )
    d["run_c"] = d.run - 6.5
    d["rep_c"] = d.rep - 2.5
    d["trend1"] = np.where(d.rep == 1, 3 * (d.run - 1) + d.block - 9, 0)
    for j in [2, 3, 4]:
        d["rep" + str(j)] = (d.rep == j).astype(int)
    for dv in ["seconds", "ratio"]:
        fit(
            "step_" + dv,
            dv + ' ~ C(cond,Treatment("S")) + C(length) + trend1 + rep2 + rep3 + rep4',
            d,
        )
        sw = d[d.cond != "B"]
        m0 = fit("null_" + dv, dv + " ~ C(cond)+C(rep)+C(length)", sw, True)
        m1 = fit("full_" + dv, dv + " ~ C(cond)*C(rep)+C(length)", sw, True)
        lr = 2 * (m1.llf - m0.llf)
        stats.append(
            dict(
                track=track, test="repetition LRT", dv=dv, chi2=lr, p=st.chi2.sf(lr, 3)
            )
        )
        for j, adj in enumerate(["", "+ C(rep)", "", "+ run_c", "+ C(rep)"], 1):
            fit(
                "M" + str(j) + "_" + dv,
                dv + " ~ cond + C(length) " + adj,
                d if j <= 2 else d[d.run.between(2, 11)],
                sl=True,
            )
        for j in [1, 2, 3]:
            fit(
                "block" + str(j) + "_" + dv,
                dv + " ~ cond + C(length) + C(rep)",
                d[d.block == j],
                sl=True,
            )
        d["prev"] = d.groupby("recording")[dv].shift()
        q = d.dropna(subset=["prev"]).copy()
        q["prev"] -= q.prev.mean()
        assert len(q) == len(d) - d.recording.nunique()
        for adj in ["", "+prev"]:
            fit(
                "lag" + adj + "_" + dv,
                dv + " ~ cond + C(length)+rep_c" + adj,
                q,
                sl=True,
            )
    # Common previous-sequence support; lag is the preceding block ratio, not a sequence mean.
    d["lag_ratio"] = d.groupby("recording").ratio.shift()
    m = d[d.run > 1].copy()
    m["lag"] = m.lag_ratio - m.lag_ratio.mean()
    m["W3"] = ((m.cond == "A") & (m.pos == 3)).astype(int)
    m["B3"] = ((m.cond == "B") & (m.pos == 3)).astype(int)
    m["first"] = (m.block == 1).astype(int)
    m["switch"] = m.lag * m["first"]
    m["within"] = m.lag * (1 - m["first"])
    m["sub_cond"] = m["sub"] + "_" + m.cond
    assert len(m) == len(d) - 3 * d.recording.nunique() and m.lag.notna().all()
    for tag, adj in [
        ("pos", "W3+B3"),
        ("assim", "lag"),
        ("combined", "W3+B3+lag"),
        ("carry", "first+switch+within"),
        ("carryVC", "first+switch+within"),
    ]:
        model = fit(
            tag,
            "ratio ~ cond + " + adj + " + C(length)+C(rep)",
            m,
            ml=True,
            vc=tag == "carryVC",
        )
        if tag == "assim":
            m["prediction"] = model.fittedvalues
            for dv in ["ratio", "prediction"]:
                for c in "AB":
                    tab = m[m.cond == c].groupby(["sub", "pos"])[dv].mean().unstack()
                    checks[-1][c + "shift_" + dv] = (tab[3] - tab[2]).mean()
    for name, lst in [
        ("paired", paired),
        ("descriptive", desc),
        ("diagnostics", fits),
        ("coefficients", terms),
        ("lrt", stats),
        ("summary", checks),
    ]:
        pd.DataFrame(lst).to_csv(out / (name + ".csv"), index=False)
    pd.concat(aovs).to_csv(out / "anova.csv", index=False)

# Greenhouse-Geisser epsilon from orthonormal within-participant contrasts. pingouin's epsilon
# (anova.csv) is approximate for the interaction of two three-level factors, so the corrected
# degrees of freedom and p values quoted in the manuscript come from this table.
from scipy import linalg as la

gg = []


def rm(cell, scope, dv, cs):
    m = cell[cell.cond.isin(cs)].pivot(index="sub", columns=["cond", "length"], values=dv)
    m = m.dropna()[[(c, n) for c in cs for n in (9, 12, 18)]]
    n = len(m)
    arr = m.to_numpy().reshape(n, len(cs), 3)
    hc, hl = la.helmert(len(cs)), la.helmert(3)
    for term, R in [
        ("cond", arr.mean(2) @ hc.T),
        ("length", arr.mean(1) @ hl.T),
        ("cond * length", (hc @ arr @ hl.T).reshape(n, -1)),
    ]:
        cov = np.atleast_2d(np.cov(R.T))
        df = R.shape[1]
        eps = np.trace(cov) ** 2 / (df * np.trace(cov @ cov))
        F = n * np.sum(R.mean(0) ** 2) / np.trace(cov)
        gg.append(
            dict(
                track=track, scope=scope, dv=dv, term=term, n=n, df1=df, df2=(n - 1) * df,
                F=F, p=st.f.sf(F, df, (n - 1) * df), eps=eps,
                pGG=st.f.sf(F, df * eps, (n - 1) * df * eps), eta2p=F / (F + n - 1),
            )
        )


for track in ["prior", "pooled", "original"]:
    cell = pd.read_csv(out / f"cells_{track}.csv", dtype={"sub": str})
    for dv in ["seconds", "ratio", "acc", "credit", "removed", "SD"]:
        rm(cell, "3x3", dv, list("SAB"))
    rm(cell, "2x3", "acc", list("SA"))
# Recognition without the restart probes that had been displayed in the first recording.
audit = pd.read_csv(ROOT / "data/revision2/recognition_probe_audit.csv")
seen = set(zip(audit.condition[audit.previously_seen], audit.n_pics[audit.previously_seen]))
d = allrows[~allrows["sub"].isin(x["sub"])]
drop = d.recording.eq("0085") & np.array([k in seen for k in zip(d.session_type, d.length)])
assert drop.sum() == 5
track = "omit_exposed_probes"
cell = d[~drop].groupby(["sub", "cond", "length"]).acc.mean().reset_index()
rm(cell, "3x3", "acc", list("SAB"))
rm(cell, "2x3", "acc", list("SA"))
pd.DataFrame(gg).to_csv(out / "anova_gg.csv", index=False)
print("wrote", out)
