################################################################################
#
#  ESSnet AIML4OS - Artificial Intelligence and Machine Learning
#                   for Official Statistics
#  Work Package 8 (WP8)
#
#  Script : WP8model_ORTIVE_RF.R
#  Purpose: Random Forest model (ranger) for irrigated vegetable crop area
#           (IRRORT_ETTARI, hectares). The model is used to rank candidate
#           predictors by permutation importance.
#
#  Developed by ISTAT - Italian National Institute of Statistics,
#  within Work Package 8 of the ESSnet AIML4OS.
#
#  Authors: Cristina Faricelli, Renato Magistro, Fabiana Rocci, Simona Rosati
#
################################################################################

# ------------------------------------------------------------------------------
# 0. Libraries
# ------------------------------------------------------------------------------
library(ranger)    # fast Random Forest implementation
library(ggplot2)   # variable importance plot

# ------------------------------------------------------------------------------
# 1. Parameters
# ------------------------------------------------------------------------------
# Base folder for input data (change it here only, not in every read call)
path_data <- "insert_your_path"

var_dep    <- "IRRORT_ETTARI"  # target: irrigated vegetable crop area (ha)
n_top_plot <- 20               # number of top predictors shown in the plots

# ------------------------------------------------------------------------------
# 2. Data loading
# ------------------------------------------------------------------------------
# Option A: only the records flagged as erroneous for vegetable crops.
# Uncomment this line (and comment option B) to fit the model on it.
#data <- read.csv2(paste0(path_data, "errati_irrort_AI4OS.csv"))

# Option B: full original dataset (this is the one actually used)
data <- read.csv2(paste0(path_data, "dati_originali.csv"))

# List of candidate variables (column NOME) to keep in the model
var_spa     <- read.csv2(paste0(path_data, "Variabili_SPA.csv"))
var_spa_vec <- as.character(var_spa$NOME)

# ------------------------------------------------------------------------------
# 3. Data preparation
# ------------------------------------------------------------------------------

# Keep only holdings with a positive irrigated vegetable area.
# FIX: the original filter data[data[[var_dep]] > 0, ] returned rows full of
# NA when the target was missing; which() drops those rows instead.
data <- data[which(data[[var_dep]] > 0), ]

# Keep only the candidate variables.
# FIX: the target is added explicitly in case it is not listed in
# Variabili_SPA.csv, otherwise the model formula below would fail.
var_model <- union(var_dep, var_spa_vec)
missing_vars <- setdiff(var_model, names(data))
if (length(missing_vars) > 0) {
  stop("Variables in Variabili_SPA.csv not found in the data: ",
       paste(missing_vars, collapse = ", "))
}
data <- data[, var_model]

# ------------------------------------------------------------------------------
# 4. Random Forest model
# ------------------------------------------------------------------------------
# Regression forest with permutation importance: each variable is scored by
# the increase in out-of-bag prediction error when its values are shuffled.
model <- ranger(
  formula    = IRRORT_ETTARI ~ .,  # all remaining columns are predictors
  data       = data,
  importance = "permutation",
  num.trees  = 300,                # fast but sufficient
  seed       = 123                 # reproducibility
)

print(model)  # OOB prediction error (MSE) and R squared

# ------------------------------------------------------------------------------
# 5. Variable importance
# ------------------------------------------------------------------------------
# Permutation importance of all predictors, sorted in decreasing order
importance_scores <- sort(ranger::importance(model), decreasing = TRUE)

# Top n_top_plot importances, used for the plots below.
# FIX: head() avoids NA names when there are fewer predictors than requested.
# FIX: the original code recomputed the importance with a 'type' argument
# that ranger::importance() ignores; the scores computed above are reused.
imp <- head(importance_scores, n_top_plot)


# ------------------------------------------------------------------------------
# 6. Plots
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


