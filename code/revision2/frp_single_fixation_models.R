# Single-fixation mixed models of fixation-locked amplitude (Supplement S6, Figure S6.2).
#
#   window models     amplitude ~ condition + (1 | subject) + (1 | image)
#   covariate models  amplitude ~ condition [+ saccade amplitude] + (1 | subject) + (1 | image)
#                     (Self-paced and Automatic fixations with a reconstructable incoming saccade)
#
# Fitted by maximum likelihood with lme4 for the occipital cluster (O1, Oz, O2; reported) and
# the eight-electrode posterior-occipital cluster (for comparison).
# Condition codes: active = Self-paced, passive = Automatic, constant = Single picture.
#
# Inputs  data/revision2/frp_single_fixation_amplitudes.csv.gz
#         data/revision2/frp_lambda_saccade_subset.csv.gz
# Output  output/revision2/frp_single_fixation_models/
#           window_contrasts.csv, saccade_covariate_models.csv, saccade_covariate_lrt.csv
# The reported values are also stored as data/revision2/frp_reported_*.csv.
#
# Run from the repository root:
#   Rscript code/revision2/frp_single_fixation_models.R
suppressMessages(library(lme4))
data_dir <- "data/revision2"
out <- "output/revision2/frp_single_fixation_models"
dir.create(out, recursive = TRUE, showWarnings = FALSE)
prep <- function(d) {
  d$condition <- factor(d$condition, levels = c("passive", "active", "constant"))
  d$subject <- factor(d$subject); d$image_id <- factor(d$image_id); droplevels(d)
}
dv <- c(occipital = "amplitude_occipital_uv", posterior_occipital = "amplitude_posterior_occipital_uv")

# ---- window models -------------------------------------------------------
amp <- prep(read.csv(gzfile(file.path(data_dir, "frp_single_fixation_amplitudes.csv.gz"))))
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
s <- prep(read.csv(gzfile(file.path(data_dir, "frp_lambda_saccade_subset.csv.gz"))))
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
