################################################################################
#
#  ESSnet AIML4OS - Work Package 8 (WP8)
#
#  Script : 00_generate_dummy_data.R
#  Purpose: Generate SYNTHETIC (dummy) data with the same structure as the
#           Farm Structure Survey (FSS) extract used by WP8model_ORTIVE.R, so
#           that the prototype can be run without access to confidential
#           microdata.
#
#  The data are fully simulated. They contain a planted systematic error
#  that mimics the one studied in the use case: for a share of holdings
#  with greenhouse vegetables, the respondent includes the greenhouse area
#  (SERRAORT_ETTARI) in the irrigated vegetable area (IRRORT_ETTARI), so the
#  edit rule
#
#        IRRORT_ETTARI <= ORT1_ETTARI + ORT2_ETTARI
#
#  fails. The models should therefore point to SERRAORT_ETTARI as a
#  variable outside the rule that explains the inconsistency. All other
#  variables are noise; some are "tricky" (almost always zero, small values,
#  a few very large ones) to disturb the models.
#
#  Output (semicolon-separated, decimal comma, as read by read.csv2):
#    data/dati_originali.csv        all simulated holdings
#    data/errati_irrort_AI4OS.csv   only holdings failing the edit rule
#    data/Variabili_SPA.csv         list of candidate predictors (column NOME)
#
#  Usage: Rscript R/00_generate_dummy_data.R [output_dir] [n_holdings] [seed]
#
################################################################################

args       <- commandArgs(trailingOnly = TRUE)
out_dir    <- if (length(args) >= 1) args[1] else "data"
n          <- if (length(args) >= 2) as.integer(args[2]) else 6000L
seed       <- if (length(args) >= 3) as.integer(args[3]) else 2026L

set.seed(seed)
dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)

# Zero-inflated, right-skewed area in hectares: positive with probability p,
# log-normal otherwise; rounded to the are (0.01 ha) like survey data.
area <- function(n, p, meanlog = 0, sdlog = 1) {
  round(rbinom(n, 1, p) * rlnorm(n, meanlog, sdlog), 2)
}

d <- data.frame(ID_AZIENDA = sprintf("AZ%06d", seq_len(n)))

# --- Vegetable areas (the components of the edit rule) ------------------------
d$ORT1_ETTARI     <- area(n, 0.85, 0.3, 1.0)   # open-field vegetables, rotation 1
d$ORT2_ETTARI     <- area(n, 0.30, -0.3, 1.0)  # open-field vegetables, rotation 2
d$SERRAORT_ETTARI <- area(n, 0.30, 0.0, 0.9)   # vegetables under greenhouse

# --- Noise predictors: crop areas unrelated to the target --------------------
# Ordinary noise: zero-inflated areas with typical sizes.
other <- list(
  PATAT_ETTARI = 0.15, IRRPAT_ETTARI = 0.10,
  CER1_ETTARI = 0.25, CER2_ETTARI = 0.30, CER3_ETTARI = 0.10,
  CER4_ETTARI = 0.15, CER5_ETTARI = 0.08, CER6_ETTARI = 0.05,
  CER7_ETTARI = 0.05, CER8_ETTARI = 0.10, CER10_ETTARI = 0.03,
  LEG1_ETTARI = 0.10, OLIOLI_ETTARI = 0.15, CILIEG_ETTARI = 0.05,
  KIWI_ETTARI = 0.04, ALTRASUP_ETTARI = 0.40, IRRMAIS_ETTARI = 0.08,
  IRRFRUTTA_ETTARI = 0.10, IRROLIVO_ETTARI = 0.08
)
for (v in names(other)) d[[v]] <- area(n, other[[v]], 0, 1.2)

# "Tricky" noise: near-constant variables, almost always zero, small values,
# plus a handful of very large ones. A few non-zero records can create an
# association with the target that is significant but spurious, which is
# what disturbs the models on real data.
tricky <- c("IND7_ETTARI", "SEMENTI_ETTARI", "CER9_ETTARI",
            "VITE2_ETTARI", "IRRARB_ETTARI")
for (v in tricky) {
  x   <- area(n, 0.02, -1.5, 0.8)                 # rare and small
  big <- sample(n, 3)                             # rare and very large
  x[big] <- round(runif(3, 20, 200), 2)
  d[[v]] <- x
}

# --- Target: irrigated vegetable area ----------------------------------------
veg <- d$ORT1_ETTARI + d$ORT2_ETTARI

# About 10% of holdings do not irrigate vegetables; 70% irrigate all of the
# vegetable area; the rest irrigate only part of it.
irrigates <- rbinom(n, 1, 0.90)
share     <- ifelse(runif(n) < 0.70, 1, rbeta(n, 5, 2))
d$IRRORT_ETTARI <- round(irrigates * share * veg, 2)

# Planted SYSTEMATIC error: 35% of irrigating holdings with greenhouse
# vegetables add the greenhouse area to the irrigated vegetable area.
sys_err <- irrigates == 1 & d$SERRAORT_ETTARI > 0 & runif(n) < 0.35
d$IRRORT_ETTARI[sys_err] <- d$IRRORT_ETTARI[sys_err] + d$SERRAORT_ETTARI[sys_err]

# A few RANDOM errors (typing errors), unrelated to any other variable.
rnd_err <- irrigates == 1 & runif(n) < 0.01
d$IRRORT_ETTARI[rnd_err] <- round(d$IRRORT_ETTARI[rnd_err] *
                                  runif(sum(rnd_err), 1.1, 3), 2)

# --- Edit rule ----------------------------------------------------------------
# A record fails when the irrigated vegetable area exceeds the vegetable area.
fails <- d$IRRORT_ETTARI > d$ORT1_ETTARI + d$ORT2_ETTARI + 1e-6

# --- Write files --------------------------------------------------------------
write.csv2(d,          file.path(out_dir, "dati_originali.csv"),      row.names = FALSE)
write.csv2(d[fails, ], file.path(out_dir, "errati_irrort_AI4OS.csv"), row.names = FALSE)

# Candidate predictors: all area variables except the target (aggregates such
# as total irrigable area are not generated, so none needs to be excluded).
var_spa <- data.frame(NOME = setdiff(grep("_ETTARI$", names(d), value = TRUE),
                                     "IRRORT_ETTARI"))
write.csv2(var_spa, file.path(out_dir, "Variabili_SPA.csv"), row.names = FALSE)

cat("Holdings simulated:                    ", n, "\n")
cat("Holdings with IRRORT_ETTARI > 0:       ", sum(d$IRRORT_ETTARI > 0), "\n")
cat("Holdings failing the edit rule:        ", sum(fails), "\n")
cat("  of which with planted systematic err:", sum(fails & sys_err), "\n")
cat("Candidate predictors:                  ", nrow(var_spa), "\n")
cat("Files written to:", normalizePath(out_dir), "\n")
