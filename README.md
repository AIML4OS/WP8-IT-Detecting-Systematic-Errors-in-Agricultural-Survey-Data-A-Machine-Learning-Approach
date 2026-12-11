# Machine learning to detect hidden variables behind systematic errors in survey data

**ESSnet AIML4OS – Work Package 8 · Use case: Statistical Data Editing (Istat, Italy)**

Prototype for Deliverable 1. It shows how feature selection methods (LASSO + OLS and
Random Forest with permutation importance) can point to the variable that is
behind a *systematic* error in survey data, using the irrigated vegetable area of
the Italian Farm Structure Survey (FSS) as a case study.

The repository runs end to end on **synthetic dummy data**: the real FSS microdata
are confidential and are not included.

---

## 1. The use case

Post-collection data editing in the FSS relies on edit rules, mostly linear
constraints. When a rule fails it shows that the variables are inconsistent, but
not *why*. If the same rule fails in many records, the error is probably
**systematic**, and its cause may lie in a variable that is **not part of the
rule**. Finding that cause is what takes experts time.

**Goal of the use case:** let the variables involved in a relationship emerge
from the data by themselves, beyond those written in the edit rule. Correcting
the errors is outside the scope of this phase.

The rule studied here is:

```
IRRORT_ETTARI  <=  ORT1_ETTARI + ORT2_ETTARI
```

| Variable | Meaning |
|---|---|
| `IRRORT_ETTARI` | irrigated vegetable area (ha) — the **target** |
| `ORT1_ETTARI`, `ORT2_ETTARI` | open-field vegetable areas (ha) — the rule components |
| other `*_ETTARI` | all other crop areas (ha) — candidate "hidden" variables |

In the FSS 2023 data the rule failed in 456 of the 5,262 holdings with a positive
irrigated vegetable area. The working hypothesis is that respondents added some
other area to `IRRORT_ETTARI`:

```
IRRORT_ETTARI = ORT1_ETTARI + ORT2_ETTARI + HIDDEN_WRONG_VARIABLE(S)
```

If so, the hidden variable should emerge as a relevant predictor of IRRORT_ETTARI 
when all area variables are offered to the model as candidate predictors. Two
complementary techniques are used and cross-checked, on two settings (all
records with a positive target, and only the records that fail the rule).
Of all the area variables that could be involved (111 in the real data), the
two techniques narrow the list down to a few candidates.

**Result on the real data:** both techniques, in both settings, converge on
`ORT1_ETTARI`, `ORT2_ETTARI` and **`SERRAORT_ETTARI`** (vegetables under
greenhouse), which is not in the rule. This supports the hypothesis that the
systematic error comes from greenhouse areas being included in the irrigated
open-field vegetable area.

## 2. The prototype

### Repository structure

```
.
├── README.md
├── R/
│   ├── 00_generate_dummy_data.R   # creates the synthetic data in data/
│   └── WP8model_ORTIVE.R          # the models: LASSO + OLS, Random Forest
└── data/                          # synthetic data (already generated)
    ├── dati_originali.csv         # all holdings
    ├── errati_irrort_AI4OS.csv    # only holdings failing the edit rule
    └── Variabili_SPA.csv          # list of candidate predictors (column NOME)
```

### What happens in `WP8model_ORTIVE.R`

1. **Load data.** Reads one input file (`dati_originali.csv` or
   `errati_irrort_AI4OS.csv`) and the list of candidate predictors
   `Variabili_SPA.csv`. CSV files are semicolon-separated with a decimal comma
   (`read.csv2`).
2. **Prepare data.** Keeps holdings with `IRRORT_ETTARI > 0` and only the
   target plus the candidate predictors; stops with a clear message if a listed
   variable is missing.
3. **A) LASSO + linear regression** (`glmnet`)
   - LASSO (α = 1, Gaussian) with 10-fold cross-validation; λ = `lambda.min`.
   - Non-zero coefficients are ranked by absolute value; the top 10 are kept.
   - A linear regression **without intercept** is fitted on them (the rule is a
     sum of areas, so a coefficient close to 1 means "this area is part of the
     total"). Predictors are ranked by p-value; the top 5 are printed.
4. **B) Random Forest** (`ranger`)
   - Regression forest, 300 trees, permutation importance, other
     hyperparameters at the `ranger` defaults (mtry = ⌊√p⌋, min.node.size = 5).
   - Prints OOB error and R², the importance table, and a bar chart of the top
     20 predictors (base R and `ggplot2`).

All randomness (CV folds, forest) is controlled by one `seed`.

### How to use it

Requirements: R ≥ 4.1 and the packages `glmnet`, `ranger`, `ggplot2`.

```r
install.packages(c("glmnet", "ranger", "ggplot2"))
```

From the repository root:

```bash
# 1. (optional) regenerate the dummy data: output dir, number of holdings, seed
Rscript R/00_generate_dummy_data.R data 6000 2026

# 2. setting 1: all holdings with a positive irrigated vegetable area
Rscript R/WP8model_ORTIVE.R dati_originali.csv

# 3. setting 2: only the holdings that fail the edit rule
Rscript R/WP8model_ORTIVE.R errati_irrort_AI4OS.csv
```

In RStudio, open the script, set `file_input` at the top and source it.
The parameters at the top of the script (`n_top_lasso`, `n_top_pvalue`,
`n_top_plot`, `seed`) can be changed there. To use real data, put the files in
`data/` with the same column names, or change `path_data`.

### The dummy data

`00_generate_dummy_data.R` simulates about 6,000 holdings with 28 area variables
(zero-inflated, right-skewed, in hectares). It plants the mechanisms of the use
case so that the prototype has something to find:

- `IRRORT_ETTARI` is normally the whole or part of `ORT1_ETTARI + ORT2_ETTARI`;
- **systematic error:** for 35% of holdings with greenhouse vegetables,
  `SERRAORT_ETTARI` is added to `IRRORT_ETTARI`, so the rule fails;
- a few **random errors** (inflated values) that no variable explains;
- all other crop areas are **pure noise**; five of them are "tricky"
  (`IND7`, `SEMENTI`, `CER9`, `VITE2`, `IRRARB`): almost always zero, small
  values and a handful of very large ones, which can create spurious
  associations and disturb the models.

Expected output on the dummy data (seed 2026):

| Setting | LASSO + OLS (p < 0.001) | Random Forest (top 3) |
|---|---|---|
| all holdings (n ≈ 4,900) | ORT1, ORT2, **SERRAORT** | ORT1, ORT2, **SERRAORT** |
| failing the rule (n ≈ 590) | ORT1, ORT2, **SERRAORT** (coef. ≈ 0.9) | ORT1, **SERRAORT**, ORT2 |

LASSO also keeps a few noise variables with small coefficients, but none is
significant at the 0.1% level. In the subset failing the rule, `SERRAORT_ETTARI`
moves up to second place in the Random Forest ranking and its OLS coefficient
gets close to 1, as expected for an area wrongly added to the total.

## 3. Design choices and differences from the use case

- **The setting is chosen by the input file.** The same script runs on all
  holdings (`dati_originali.csv`) or on the holdings failing the rule
  (`errati_irrort_AI4OS.csv`): the code does not change, only `file_input`.
  Comparing the two runs shows whether the same variables emerge in both.
- **The edit rule is applied upstream.** The subset of failing records is an
  input file; in the prototype it is produced by the dummy data generator, in
  production by the FSS editing process.
- **Candidate predictors are a list.** The choice of candidates (all `_ETTARI`
  variables, aggregates excluded) is encoded in `Variabili_SPA.csv`, so it can
  be changed without touching the code.
- **Data.** Synthetic, with fewer candidate predictors (27 instead of the 111
  in the real data) and a planted error; results are illustrative only.

## 4. Authors

Cristina Faricelli, Renato Magistro, Fabiana Rocci, Simona Rosati —
Istat, Italian National Institute of Statistics, within WP8 of the
ESSnet AIML4OS.

## License

[to be defined, e.g. EUPL-1.2]
