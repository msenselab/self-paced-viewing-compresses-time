# Single-fixation amplitudes for the fixation-locked mixed models (Supplement S6), rebuilt from the fixation epochs.
# Produces: data/revision2/frp_single_fixation_amplitudes.csv.gz, frp_lambda_saccade_subset.csv.gz
# Needs the raw recordings, EEG epochs or stimulus files, which are not in this repository.
# Kept as documentation of how the tables above were derived. It ran in the lab's project
# folder as code/analysis_20261219_frp_recovered_labels.py; its paths refer to that layout.
"""
2026-12-19 Single-fixation FRP mixed models with the recovered sub-008 image labels.

Why
---
The archived models (results/frp_image_random_effect_20260521/ and
results/frp_lambda_saccade_covariate_20260602/) linked sub-008's fixation epochs to
the nine restart blocks, although the EEG comes from the first recording (237 epochs
mislabelled, 906 left without an image). They also averaged eight posterior-occipital
electrodes, whereas Methods defines the lambda cluster as O1, Oz, O2
(manuscript/revision-2/statistics-audit.md, section 1).

What
----
Rebuilds the single-fixation amplitudes from the saved fixation epochs, relinks
sub-008 to the recovered first-recording image order, and refits

    window models     amplitude ~ condition + (1 | subject) + (1 | image)
    covariate models  amplitude ~ condition [+ saccade amplitude] + (1 | subject) + (1 | image)
                      (Self-paced and Automatic fixations with a reconstructable incoming saccade)

in R lme4 (maximum likelihood) for the occipital cluster (O1, Oz, O2; reported) and the
eight-electrode posterior-occipital cluster (comparison with the archive).

The rebuild, relinking and saccade reconstruction are imported from
manuscript/revision-2/analyses/check_fixation_statistics.py, which asserts every
amplitude against the archived table and the participant-level occipital summary.

Outputs: results/frp_recovered_labels_20261219/
    single_fixation_amplitudes.csv.gz   all retained epochs x four windows
    lambda_saccade_subset.csv           covariate sample
    window_contrasts.csv                condition contrasts by window (Wald 95% CI)
    saccade_covariate_models.csv        coefficients without / with saccade amplitude
    saccade_covariate_lrt.csv           attenuation and likelihood-ratio test of condition
    fit_lmer.R, lmer_output.txt

Run from the study root: .venv/bin/python -B code/analysis_20261219_frp_recovered_labels.py
"""
import importlib.util
import os
import subprocess
from pathlib import Path

import mne
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/frp_recovered_labels_20261219"
OUT.mkdir(parents=True, exist_ok=True)
os.chdir(ROOT)  # the imported check uses paths relative to the study root

spec = importlib.util.spec_from_file_location(
    "check_fixation", ROOT / "manuscript/revision-2/analyses/check_fixation_statistics.py")
chk = importlib.util.module_from_spec(spec)
spec.loader.exec_module(chk)

R_FIT = r"""
suppressMessages(library(lme4))
args <- commandArgs(TRUE)
out <- args[1]
prep <- function(d) {
  d$condition <- factor(d$condition, levels = c("passive", "active", "constant"))
  d$subject <- factor(d$subject); d$image_id <- factor(d$image_id); droplevels(d)
}
dv <- c(occipital = "amplitude_occipital_uv", posterior_occipital = "amplitude_posterior_occipital_uv")

# ---- window models -------------------------------------------------------
amp <- prep(read.csv(gzfile(file.path(out, "single_fixation_amplitudes.csv.gz"))))
L <- rbind(active_minus_passive = c(0, 1, 0), constant_minus_passive = c(0, 0, 1),
           active_minus_constant = c(0, 1, -1))
rows <- list()
for (cl in names(dv)) for (win in unique(amp$window)) {
  d <- droplevels(amp[amp$window == win, ]); d$y <- d[[dv[cl]]]
  m <- lmer(y ~ condition + (1 | subject) + (1 | image_id), d, REML = FALSE)
  est <- as.vector(L %*% fixef(m)); se <- sqrt(diag(L %*% as.matrix(vcov(m)) %*% t(L)))
  rows[[length(rows) + 1]] <- data.frame(
    cluster = cl, window = win, contrast = rownames(L), estimate_uv = est, se = se,
    ci_low = est - qnorm(.975) * se, ci_high = est + qnorm(.975) * se, z = est / se,
    p = 2 * pnorm(-abs(est / se)), n_epochs = nobs(m), n_subjects = nlevels(d$subject),
    n_images = nlevels(d$image_id), singular = isSingular(m))
}
write.csv(do.call(rbind, rows), file.path(out, "window_contrasts.csv"), row.names = FALSE)

# ---- saccade-amplitude covariate ----------------------------------------
s <- prep(read.csv(file.path(out, "lambda_saccade_subset.csv")))
s$sacc_c <- s$sacc_amp_deg - mean(s$sacc_amp_deg)
coefs <- list(); lrt <- list()
for (cl in names(dv)) {
  s$y <- s[[dv[cl]]]
  m0 <- lmer(y ~ condition + (1 | subject) + (1 | image_id), s, REML = FALSE)
  m1 <- lmer(y ~ condition + sacc_c + (1 | subject) + (1 | image_id), s, REML = FALSE)
  m1n <- lmer(y ~ sacc_c + (1 | subject) + (1 | image_id), s, REML = FALSE)
  cat("\n=====", cl, ": n =", nobs(m0), ", images =", nlevels(s$image_id), "\n")
  cat("m0: amplitude ~ condition\n"); print(coef(summary(m0)))
  cat("m1: amplitude ~ condition + saccade amplitude\n"); print(coef(summary(m1)))
  a <- anova(m1n, m1); print(a)
  for (tag in c("m0", "m1")) {
    cf <- coef(summary(get(tag)))
    coefs[[length(coefs) + 1]] <- data.frame(
      cluster = cl, model = tag,
      term = c("intercept", "condition", "saccade_amplitude")[seq_len(nrow(cf))],
      estimate_uv = cf[, 1], se = cf[, 2], t = cf[, 3], row.names = NULL)
  }
  lrt[[length(lrt) + 1]] <- data.frame(
    cluster = cl, n_epochs = nobs(m0), n_images = nlevels(s$image_id),
    condition_unadjusted_uv = fixef(m0)[["conditionactive"]],
    condition_adjusted_uv = fixef(m1)[["conditionactive"]],
    attenuation = 1 - fixef(m1)[["conditionactive"]] / fixef(m0)[["conditionactive"]],
    lrt_chisq = a$Chisq[2], lrt_df = a$Df[2], lrt_p = a$`Pr(>Chisq)`[2])
}
write.csv(do.call(rbind, coefs), file.path(out, "saccade_covariate_models.csv"), row.names = FALSE)
write.csv(do.call(rbind, lrt), file.path(out, "saccade_covariate_lrt.csv"), row.names = FALSE)
"""


def main():
    mne.set_log_level("ERROR")
    old = pd.read_csv(chk.OLD)
    new = chk.rebuild(old).rename(columns={
        "occipital": "amplitude_occipital_uv", "broad": "amplitude_posterior_occipital_uv"})
    assert new.image_id.notna().all()
    keep = ["subject", "condition", "session", "image_id", "window", "fix_onset_sample",
            "source_fixation_index", "screen_x", "screen_y",
            "amplitude_occipital_uv", "amplitude_posterior_occipital_uv"]
    new[keep].to_csv(OUT / "single_fixation_amplitudes.csv.gz", index=False)
    subset = chk.incoming(new)[[c for c in keep if c != "window"] + ["sacc_amp_deg"]]
    subset.to_csv(OUT / "lambda_saccade_subset.csv", index=False)
    lam = new[new.window == "lambda"]
    print("epochs", len(lam), lam.groupby("condition").size().to_dict(),
          "images", lam.image_id.nunique(), "| saccade subset", len(subset), flush=True)

    script = OUT / "fit_lmer.R"
    script.write_text(R_FIT)
    res = subprocess.run(["Rscript", "--vanilla", str(script), str(OUT)],
                         capture_output=True, text=True)
    (OUT / "lmer_output.txt").write_text(res.stdout + "\n--- stderr ---\n" + res.stderr)
    print(res.stdout)
    res.check_returncode()


if __name__ == "__main__":
    main()
