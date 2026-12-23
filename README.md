# Kenya Motor Claims: GLM versus Machine Learning

**Machine Learning versus Generalised Linear Models on Aggregated Insurer-Level Data: Modelling Motor Claim Frequency and Average Claim Amount in Kenya, 2022 to 2025**

Author: Atetwe Jeniffer Nasike
MSc Data Science dissertation (UEL-DS-7010), University of East London in partnership with Unicaf

![Run analysis](https://github.com/Jeniffer0/kenya-motor-claims-glm-vs-ml/actions/workflows/run-analysis.yml/badge.svg)

## Repository structure

```
kenya-motor-claims-glm-vs-ml/
├── .github/workflows/run-analysis.yml   runs the analysis on GitHub Actions
├── data/
│   ├── IRA_Kenya_Annual_Statistics_2022.xlsm
│   ├── IRA_Kenya_Annual_Statistics_2023.xlsx
│   ├── IRA_Kenya_Annual_Statistics_2024.xlsx
│   └── IRA_Kenya_Annual_Statistics_2025.xlsx
├── run_all.py                           runs every step below in order
├── extract.py                           step 1: extract the motor tables
├── classify.py                          step 2: screening rules (Table A1)
├── build_data.py                        step 3: modelling datasets and data versions
├── unitcheck.py                         step 4: claim-amount unit and basis checks (Tables D1, D9)
├── test_models.py                       step 5: checks of the exposure treatment
├── models.py                            model definitions
├── evaluate.py                          step 6: validation with nested model selection
├── metrics.py                           scoring and hypothesis tests
├── sens.py                              step 7: scores and sensitivity summary (Table 11)
├── analysis.py                          step 8: overdispersion, coefficients, SHAP, loss ratios
├── figures.py                           step 9: Figures 2 to 8 and D1
├── fig1.py                              step 10: Figure 1
├── requirements.txt
└── README.md
```

The folders `results/` and `figures/` are created when the code runs.

## Data source

Insurance Regulatory Authority (IRA) Kenya, annual insurance industry statistics for 2022 to 2025, available at https://ira.go.ke/annual-reports/. The workbooks in `data` are the published files, renamed by year of data.

| IRA table | 2022, 2023 | 2024, 2025 | Use |
|---|---|---|---|
| Motor claim numbers and vehicles insured | Appendix 45 | Appendix 51 | Claim counts; exposure |
| Motor claim amounts and sum insured | Appendix 46 | Appendix 52 | Average claim amount; sum insured per vehicle |
| Motor revenue accounts (private, commercial, PSV) | Appendices 29 to 31 | Appendices 31 to 33 | Loss ratios; insurer size; class mix; unit check |

## Data after screening

| Item | Value |
|---|---|
| Insurers listed per year | 36 to 39 |
| Base case | 102 insurer-years from 35 insurers |
| Frequency records (insurer, claim type, year) | 805 |
| Average-amount records | 657 |
| Reported claims | 594,357 |
| Vehicles insured | 4,293,570 |

## Key results

Difference in pooled deviance between the selected GLM and the selected ML model, as a percentage of the GLM's deviance. Negative values favour the GLM.

| Outcome | Design | GLM minus ML, % [95% CI] |
|---|---|---|
| Claim frequency | 2025 holdout | 1.2 [−10.3, 14.7] |
| Claim frequency | Unseen insurers | −11.3 [−20.5, −0.9] |
| Average amount | 2025 holdout | −3.3 [−24.1, 18.3] |
| Average amount | Unseen insurers | −3.9 [−14.3, 6.8] |

## How to run

### Option 1: run locally

Python 3.13 was used.

```
pip install -r requirements.txt
python run_all.py
```

The full run takes about 25 minutes on a two-core machine, most of it in step 6. All random processes use the fixed seed 20261221.

### Option 2: GitHub Actions

Every push to `main` runs the full analysis automatically. It can also be started by hand from the Actions tab with **Run workflow**. When the run finishes, the results and figures can be downloaded from the run page under **Artifacts** (results-and-figures).

## Figures produced

| File in figures/ | Dissertation figure |
|---|---|
| figure1_pipeline.png | Figure 1: Data and modelling pipeline |
| figure2_classification.png | Figure 2: Classification of insurer records by year |
| figure3_claims_per_vehicle.png | Figure 3: Reported claims per vehicle insured by claim type |
| figure4_loss_ratios.png | Figure 4: Motor loss ratios by class and year |
| figure5_relative_deviance.png | Figure 5: Pooled deviance of each model relative to the GLM |
| figure6_bootstrap.png | Figure 6: Bootstrap distributions of the GLM minus ML deviance difference |
| figure7_error_by_size.png | Figure 7: Scaled out-of-sample error by insurer size |
| figure8_importance.png | Figure 8: Share of importance by predictor group, GLM against SHAP |
| figureD1_residuals.png | Figure D1: GLM residual diagnostics |

## Citation

Atetwe, J.N. (2027) *Machine learning versus generalised linear models on aggregated insurer-level data: modelling motor claim frequency and average claim amount in Kenya, 2022 to 2025*. MSc Data Science dissertation. University of East London.
