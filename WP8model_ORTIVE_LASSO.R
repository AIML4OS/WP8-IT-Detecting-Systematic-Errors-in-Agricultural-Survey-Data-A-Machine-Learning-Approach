################################################################################
#
#  ESSnet AIML4OS - Artificial Intelligence and Machine Learning
#                   for Official Statistics
#  Work Package 8 (WP8)
#
#  Script : WP8model_ORTIVE_LASSO.R
#  Purpose: LASSO + linear regression model for irrigated vegetable crop
#           area (IRRORT_ETTARI, hectares). LASSO is used to pre-select
#           candidate predictors; a linear regression without intercept is
#           then fitted on them and the predictors are ranked by p-value.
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

seed <- 123
set.seed(seed)     # makes the cross-validation folds of cv.glmnet reproducible

# Base folder for input data (change it here only, not in every read call)
path_data <- "your_path"

var_dep      <- "IRRORT_ETTARI"  # target: irrigated vegetable crop area (ha)
n_top_lasso  <- 10               # max predictors passed from LASSO to the regression
n_top_pvalue <- 5                # predictors reported by significance

#-------------------------------------------------------------------------------
# 1. Data loading (numerical balance checks)
#-------------------------------------------------------------------------------
# Option A: only the records flagged as erroneous for vegetable crops.
# Uncomment this line (and comment option B) to fit the model on them.
#data <- read.csv2(paste0(path_data, "errati_irrort_AI4OS.csv"))

# Option B: full original dataset
data <- read.csv2(paste0(path_data, "dati_originali.csv"))

# List of candidate predictors (column NOME)
var_spa     <- read.csv2(paste0(path_data, "Variabili_SPA.csv"))
var_spa_vec <- as.character(var_spa$NOME)

# Keep only holdings with a positive irrigated vegetable area
# (which() also drops records with a missing target)
data <- data[which(data[[var_dep]] > 0), ]

#-------------------------------------------------------------------------------
# 2. LASSO model
#-------------------------------------------------------------------------------
# Predictor matrix (all candidate variables except the target) and target
X <- as.matrix(data[, setdiff(var_spa_vec, var_dep)])
Y <- data[[var_dep]]

# LASSO (alpha = 1) with 10-fold cross-validation to choose lambda
cv_model <- cv.glmnet(X, Y, alpha = 1)

# LASSO refitted at the lambda that minimises the cross-validated error
lasso_model <- glmnet(X, Y, alpha = 1, lambda = cv_model$lambda.min)
cv_model$lambda.min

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

#-------------------------------------------------------------------------------
# 3. Linear regression on the LASSO-selected predictors
#-------------------------------------------------------------------------------
if (length(top_variables) == 0) stop("LASSO set all coefficients to zero")

# drop = FALSE keeps a data frame even when only one predictor is selected
X_selected <- data[, top_variables, drop = FALSE]

# Linear model without intercept (-1): the target is modelled as a
# combination of the selected areas only
model <- lm(vary ~ . - 1, data = cbind(X_selected, vary = data[[var_dep]]))

summary_model <- summary(model)
print(summary_model)

# Coefficient table (no intercept row, since the model has none),
# ordered by p-value, most significant first
coef_table        <- summary_model$coefficients
ordered_by_pvalue <- coef_table[order(coef_table[, "Pr(>|t|)"]), , drop = FALSE]

# Top n_top_pvalue predictors by significance
top_by_significance <- head(rownames(ordered_by_pvalue), n_top_pvalue)

print(paste("Top", n_top_pvalue, "predictors by significance (lowest p-value):"))
print(top_by_significance)

