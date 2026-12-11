################################################################################
#
#  ESSnet AIML4OS - Artificial Intelligence and Machine Learning
#                   for Official Statistics
#  Work Package 8 (WP8)
#
#  Script : WP8model_ORTIVE.R
#  Purpose: Models for irrigated vegetable crop area (IRRORT_ETTARI, hectares)
#           run on the same prepared data:
#           A) LASSO + linear regression: LASSO pre-selects candidate
#              predictors; a linear regression without intercept is then
#              fitted on them and the predictors are ranked by p-value.
#           B) Random Forest (ranger): predictors are ranked by permutation
#              importance.
#
#  Developed by ISTAT - Italian National Institute of Statistics,
#  within Work Package 8 of the ESSnet AIML4OS.
#
#  Authors: Cristina Faricelli, Renato Magistro, Fabiana Rocci, Simona Rosati
#
################################################################################


# ------------------------------------------------------------------------------
# 0. Libraries and parameters
# ------------------------------------------------------------------------------
library(glmnet)    # LASSO regression with cross-validation
library(ranger)    # fast Random Forest implementation
library(ggplot2)   # variable importance plot

# Base folder for input data (change it here only, not in every read call).
# Default: the data/ folder of the repository, with the dummy data created by
# R/00_generate_dummy_data.R. Run the scripts from the repository root.
path_data <- "data"

# Input data file. The rest of the script is identical whatever file is used:
#   "dati_originali.csv"       full original dataset
#   "errati_irrort_AI4OS.csv"  only the records flagged as erroneous for
#                              vegetable crops
# It can also be given on the command line:
#   Rscript R/WP8model_ORTIVE.R errati_irrort_AI4OS.csv
file_input <- "dati_originali.csv"
args_cli   <- commandArgs(trailingOnly = TRUE)
if (length(args_cli) >= 1) file_input <- args_cli[1]

seed <- 123        # one seed for everything: cv.glmnet folds and ranger

var_dep      <- "IRRORT_ETTARI"  # target: irrigated vegetable crop area (ha)
n_top_lasso  <- 10               # max predictors passed from LASSO to the regression
n_top_pvalue <- 5                # predictors reported by significance
n_top_plot   <- 20               # top Random Forest predictors shown in the plots

# ------------------------------------------------------------------------------
# 1. Data loading
# ------------------------------------------------------------------------------
data <- read.csv2(file.path(path_data, file_input))

# List of candidate predictors (column NOME)
var_spa     <- read.csv2(file.path(path_data, "Variabili_SPA.csv"))
var_spa_vec <- as.character(var_spa$NOME)

# ------------------------------------------------------------------------------
# 2. Data preparation (shared by both models)
# ------------------------------------------------------------------------------
# Keep only holdings with a positive irrigated vegetable area.
# FIX: the filter data[data[[var_dep]] > 0, ] returned rows full of NA when
# the target was missing; which() drops those rows instead.
data <- data[which(data[[var_dep]] > 0), ]

# Keep only the candidate variables.
# FIX: the target is added explicitly in case it is not listed in
# Variabili_SPA.csv, otherwise the models below would fail.
var_model    <- union(var_dep, var_spa_vec)
missing_vars <- setdiff(var_model, names(data))
if (length(missing_vars) > 0) {
  stop("Variables in Variabili_SPA.csv not found in the data: ",
       paste(missing_vars, collapse = ", "))
}
data <- data[, var_model]

# Candidate predictors: all candidate variables except the target
var_pred <- setdiff(var_spa_vec, var_dep)


################################################################################
# A) LASSO + LINEAR REGRESSION
################################################################################

# ------------------------------------------------------------------------------
# A1. LASSO model
# ------------------------------------------------------------------------------
X <- as.matrix(data[, var_pred])
Y <- data[[var_dep]]

set.seed(seed)     # makes the cross-validation folds of cv.glmnet reproducible

# LASSO (alpha = 1) with 10-fold cross-validation to choose lambda
cv_model <- cv.glmnet(X, Y, alpha = 1)

# LASSO refitted at the lambda that minimises the cross-validated error
lasso_model <- glmnet(X, Y, alpha = 1, lambda = cv_model$lambda.min)
cat("LASSO lambda.min:", cv_model$lambda.min, "\n")

# LASSO coefficients without the intercept (first row), named by variable
coefficients_lasso <- coef(lasso_model)[-1, ]

# Rank predictors by the absolute value of their coefficient (largest first)
abs_coef       <- abs(coefficients_lasso)
sorted_indices <- order(abs_coef, decreasing = TRUE)

# Keep only the predictors selected by LASSO (non-zero coefficient)
sorted_indices <- sorted_indices[abs_coef[sorted_indices] > 0]

# Top n_top_lasso predictors (or fewer, if LASSO selected fewer)
top_features     <- head(sorted_indices, n_top_lasso)
top_variables    <- names(coefficients_lasso)[top_features]
top_coefficients <- coefficients_lasso[top_features]

top_df <- data.frame(Variable = top_variables, Coefficient = top_coefficients)
print(paste("Top", length(top_variables), "LASSO predictors by absolute coefficient:"))
print(top_df)

# ------------------------------------------------------------------------------
# A2. Linear regression on the LASSO-selected predictors
# ------------------------------------------------------------------------------
if (length(top_variables) == 0) stop("LASSO set all coefficients to zero")

# drop = FALSE keeps a data frame even when only one predictor is selected
X_selected <- data[, top_variables, drop = FALSE]

# Linear model without intercept (-1): the target is modelled as a
# combination of the selected areas only
lm_model <- lm(vary ~ . - 1, data = cbind(X_selected, vary = data[[var_dep]]))

summary_lm <- summary(lm_model)
print(summary_lm)

# Coefficient table (no intercept row, since the model has none),
# ordered by p-value, most significant first
coef_table        <- summary_lm$coefficients
ordered_by_pvalue <- coef_table[order(coef_table[, "Pr(>|t|)"]), , drop = FALSE]

# Top n_top_pvalue predictors by significance
top_by_significance <- head(rownames(ordered_by_pvalue), n_top_pvalue)

print(paste("Top", n_top_pvalue, "predictors by significance (lowest p-value):"))
print(top_by_significance)


################################################################################
# B) RANDOM FOREST
################################################################################

# ------------------------------------------------------------------------------
# B1. Random Forest model
# ------------------------------------------------------------------------------
# Regression forest with permutation importance: each variable is scored by
# the increase in out-of-bag prediction error when its values are shuffled.
# The formula is built from var_dep (var_dep ~ .): all other columns of data
# are predictors.
rf_model <- ranger(
  formula    = reformulate(".", response = var_dep),
  data       = data,
  importance = "permutation",
  num.trees  = 300,                # fast but sufficient
  seed       = seed                # reproducibility
)

print(rf_model)  # OOB prediction error (MSE) and R squared

# ------------------------------------------------------------------------------
# B2. Variable importance
# ------------------------------------------------------------------------------
# Permutation importance of all predictors, sorted in decreasing order
importance_scores <- sort(ranger::importance(rf_model), decreasing = TRUE)

# Top n_top_plot importances, used for the plots below.
# FIX: head() avoids NA names when there are fewer predictors than requested.
# FIX: ranger::importance() ignores a 'type' argument, so the importance is
# not recomputed: the scores computed above are reused.
imp <- head(importance_scores, n_top_plot)

# ------------------------------------------------------------------------------
# B3. Plots
# ------------------------------------------------------------------------------
# Quick base-R bar plot
barplot(imp, las = 2, col = "steelblue",
        main = paste("Top", n_top_plot, "Variable Importance (Permutation)"))

# Importance table
df_imp <- data.frame(
  Variable   = names(imp),
  Importance = as.numeric(imp)
)
print(df_imp)

# ggplot version, horizontal bars sorted by importance.
# FIX: print() is needed for the plot to appear when the script is run
# with source() or Rscript.
p_imp <- ggplot(df_imp, aes(x = reorder(Variable, Importance), y = Importance)) +
  geom_bar(stat = "identity", fill = "steelblue") +
  coord_flip() +
  labs(title = paste("Top", n_top_plot, "Variable Importance (Permutation)"),
       x = "", y = "Importance") +
  theme_minimal(base_size = 12)
print(p_imp)
