# Using firm histories to estimate Fama-MacBeth standard errors

The [main note](firm-note.qmd) compares ways of estimating Fama-MacBeth standard errors in simulations and monthly stock return regressions.
Two earlier notes show how to [obtain the Fama-MacBeth slope from a panel regression](fm-panel.qmd) and examine [what happens when firms share industry shocks](industry.qmd).

The baseline simulations use 500 firms in 50 equal-sized industries.
Each of the six dependence designs is run with both 40 and 600 periods for a total of 120,000 simulated panels.
The longer series approximates the length of the monthly stock sample in Bali, Engle and Murray (2016).
The parameters are fixed per period across sample lengths.
The first table contains published results from [Gow, Ormazabal and Taylor (2010), Table 1](https://doi.org/10.2308/accr.2010.85.2.483).
The remaining tables use the supplied simulation results and aggregate estimates from the monthly replications.

## Check the results and render the notes

Run these commands from the repository root with [uv](https://docs.astral.sh/uv/) and [Quarto](https://quarto.org/) installed.
The supplied CSV files contain the simulation results and aggregate estimates needed to check all nine tables in the main note and render all three notes.
These steps require no stock-level data.

```sh
uv venv --python 3.12
source .venv/bin/activate
uv pip install -r requirements.txt jupyter==1.1.1
python check_note.py
QUARTO_PYTHON="$VIRTUAL_ENV/bin/python" quarto render --to html
```

Open `firm-note.html` for the main note and `fm-panel.html` and `industry.html` for the earlier experiments.

## Rerun the simulations

To replace the main note's simulation results, run the following commands in the same environment.

```sh
python firm_note.py --workers 4
python bem_simulation.py
python check_note.py
```

The first script replaces `firm_note.csv` with results for 10,000 draws per design and sample length.
The second replaces `bem_simulation.csv` using the estimates in `bem_monthly.csv`.
The seed and design parameters are at the top of `firm_note.py`.
The same innovations are used across designs at a given sample length, and all methods share each simulated panel.
Different sample lengths have separate random streams.
Each draw combines a firm panel with an independent panel of industry observations.
The generator checks both against `era_pl.get_got_data` for selected designs.
The checker also compares direct and optimized variance calculations, validates the slope and FM standard errors against StatsPAI, and verifies the weighted two-way regression against statsmodels.
The Quarto document contains fixed tables so that it renders without a Python kernel.
After any changes to the design, update the numbers in the text, tables and checks before rendering.

## Read the results

Each row of `firm_note.csv` identifies the sample length (`periods`), firm persistence (`rho`), industry share (`share`), industry persistence (`rho_g`) and method.
The persistence parameters apply to the regressor and error separately.
The columns `mean` and `sd` summarize the average slope across samples.
The columns `mean_se` and `mean_var` summarize the estimated standard error and estimated variance.
The `t05`, `t01`, `z05` and `z01` columns give two-sided rejection proportions for the true null of a unit slope at the indicated test level.
Student cutoffs have 39 or 599 degrees of freedom.
On each firm row with Bartlett weights, `gap` gives the rejection proportion for FM-NW less that for the firm correction at the same lag count using the 5% Student cutoff.
The column `gap_mcse` gives the Monte Carlo standard error of that difference using paired rejection indicators.
Multiply both by 100 for percentage points.
The column `invalid` counts nonpositive or nonfinite estimates excluded from the standard errors and test statistics.
Every count is zero in the supplied runs.

The numbers in parentheses in the method labels are Bartlett lag counts.
Both sample lengths use 1, 6 and 39 lags.
The longer panels also use 599 lags to examine the effect of including every lag.
The code uses squared rolling sums with partial windows at both ends to compute the Bartlett quadratic form and checks the result against explicit pairwise products.
The label `Firm(all)` uses every pair in different years for the same firm with unit weight.
Only the `Industry` rows use industry membership in estimation.

## Compute CL-2 with the FM coefficient

The `CL-2 (WLS)` rows correspond to CL-2 in the tables.
For a single regressor the simulation fits a common slope after removing period means and weights observations by the reciprocal of the within-period sum of squares of the regressor.
It checks this slope against the average cross-sectional slope in every draw.
It applies the [GOT component corrections](https://github.com/iangow/got/blob/main/Code/matlab/clusterreg.m) to the weighted firm, period and firm-period scores, counting the absorbed intercepts.
The Student cutoffs are the same as for the FM rows so each comparison holds the critical value fixed.
The separate `WLS two-way` rows retain the alternative scaling of the unadjusted two-way variance by T/(T-1).

The function in `fm_cl2.py` computes the coefficient and its two-way clustered standard error for a chosen column in an array of regressors.
It also works for an unbalanced panel with several controls.
Start with a common sample of complete observations and include a column of ones for the intercept.
For example, with arrays `x`, `control`, `y`, `firm` and `period`, use the following Python code.

```python
import numpy as np
from fm_cl2 import fm_cl2

X = np.column_stack([np.ones(len(y)), x, control])
b_x, se_x = fm_cl2(y, X, firm, period, target=1)
```

To estimate another coefficient, change the target column.
Each run allows the other coefficients to vary by period and uses its own weights.
These separate standard errors do not supply a joint covariance matrix.
Run `python fm_cl2.py` to compare all three coefficients with the averages from separate cross-sections and to check their variances against WLS with explicit period interactions.

## Monthly applications

The four application tables use aggregate results in five CSV files.
Run `python bem_tables.py` from the repository root to recreate the tables from those CSV files.
Run `python bem_simulation.py` to regenerate `bem_simulation.csv` using only `bem_monthly.csv` and the packages in `requirements.txt`.
The five calibrations each use 10,000 independent panels of 500 firms in 50 equally sized industries over 600 periods.
They share innovations across calibrations.
Only the persistence parameters come from the data.
The industry variance share of 25% and zero serial correlation for industry errors are illustrative assumptions.

### Rebuilding the empirical inputs

Rebuilding `bem_monthly.csv`, `bem_joint.csv`, `bem_placebo.csv` and `bem_joint_placebo.csv` requires access to the underlying data.
Follow the [reader's companion setup instructions](https://github.com/iangow/eap_py#render) to install the local `eap_pl` package and set `DATA_DIR` for the legacy CRSP and Compustat files.
The analysis used the companion checkout at revision `61a465b481d9689c9f4c71330db18b8934beec53` and the June 2014 vintage of the French factors.
The companion's [`monthly_panel()`](https://iangow.github.io/eap_py/eap_pl/reference/monthly_panel.html) joins beta and size to next month's excess return.
For book-to-market, [`build_bm()`](https://iangow.github.io/eap_py/eap_pl/reference/build_bm.html) uses Chapter 10's link dates, link types and CUSIP rule for the single-regressor specification and Chapter 12's defaults for the joint specification.
The two specifications also differ in the observations required to have complete data.
Winsorization by formation month precedes the complete-case filter.

If `eap_py` and `fm-panel` are sibling directories, run the following command from the root of `eap_py` using the companion's environment.

```sh
uv run --no-sync python ../fm-panel/bem_application.py
```

The script writes the four aggregate files alongside itself.
After rebuilding them, run `python bem_simulation.py` again in `fm-panel` to update the calibration.
The files use formation dates from June 1963 through November 2012 for returns from July 1963 through December 2012.
The first four stock-level autocorrelations in the note pool pairs of observations from consecutive months on the same stock.
The CSV fields `rho_x`, `rho_y`, `rho_e`, `rho_q` and `rho_b` refer to the monthly demeaned characteristic, excess return, residual, contribution to the slope and monthly slope, respectively.
The joint regression uses the regressor after removing the other four characteristics and an intercept for the contribution calculation.
The field `rho_partial` gives the correlation of that residualized regressor.

### The conditional null

The placebo files contain results for 1-, 6-, 12-, 24- and 36-month blocks.
We subtract the target characteristic times its mean slope from excess returns, then multiply that characteristic by an independent random sign per block.
All stocks share the sign and the block origin is randomized on every draw.
The sample and all controls are fixed.
The entries in `sd` give the standard deviation of the average slope across 10,000 randomizations.
The field `exact_sd` gives its conditional counterpart computed from the original centered slopes and block length.
The probability of sharing a block gives the Bartlett weights in this calculation.
The two-sided tests of zero use the same draws for every method.
The Student cutoffs have 593 degrees of freedom.
The script compares estimates and standard errors with StatsPAI and refits selected cases directly.
The standalone checker also tests the randomization calculations on an artificial unbalanced sample.

## Render the print edition

The HTML needs only Quarto (tested with 1.11.9).
To reproduce the supplied PDF layout on macOS, use the following additional commands with Pandoc on the path and the standard Georgia and Arial font families installed.

```sh
uv pip install -r requirements-print.txt
python print_note.py
```

The print script creates `output/pdf/firm-note.pdf`.
For a portable alternative layout, use `quarto render firm-note.qmd --to typst`.
