
# Machine Learning versus GLMs on Aggregated Insurer-Level Motor Data, Kenya 2022 to 2025

Code for the MSc Data Science dissertation (UEL-DS-7010) by Atetwe Jeniffer Nasike: "Machine Learning versus Generalised Linear Models on Aggregated Insurer-Level Data: Modelling Motor Claim Frequency and Average Claim Amount in Kenya, 2022 to 2025".

## Data

The analysis uses the Insurance Regulatory Authority (IRA) annual insurance industry statistics for 2022 to 2025, available from https://ira.go.ke/annual-reports/. The workbooks are not included in this repository. Download them and save them in a folder called `raw` with these names:

| Year | File name |
|---|---|
| 2022 | raw/a2022.xlsm |
| 2023 | raw/a2023.xlsx |
| 2024 | raw/a2024.xlsx |
| 2025 | raw/a2025.xlsx |

## Setup

Python 3.13 was used.

```
pip install -r requirements.txt
```

## Running the analysis

Run the scripts in this order from the repository folder. Outputs are written to `data/` and `figs/`.

| Step | Script | Purpose |
|---|---|---|
| 1 | extract.py | Locates the motor claim, claim-amount and revenue-account tables by title, standardises insurer names and converts amount units |
| 2 | classify.py | Applies the screening rules to every insurer-year |
| 3 | build_data.py | Builds the modelling datasets for each data version and detects repeated returns |
| 4 | unitcheck.py | Checks the units of the claim-amount tables |
| 5 | test_models.py | Numerical checks of the XGBoost exposure margin and the random forest Poisson criterion |
| 6 | evaluate.py | Runs the temporal holdout and insurer-grouped cross-validation with nested model selection (uses models.py). Run as `python evaluate.py base extended corrected noyear nosi no2022 noequal` |
| 7 | sens.py | Scores the models and summarises the sensitivity analyses (uses metrics.py) |
| 8 | analysis.py | Overdispersion tests, GLM fits, SHAP, isolation forest, stability and loss ratios |
| 9 | figures.py, fig1.py | Figures |

All random processes use the fixed seed 20261221.
