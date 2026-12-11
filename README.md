# Kenya Motor Insurance Pricing Research Dashboard

**Research project**  
Enhancing Motor Insurance Pricing Using Machine Learning Techniques in Kenya

**Researcher**  
Valentino N. Achira · Actuarial Science · Jaramogi Oginga Odinga University of Science and Technology (JOOUST)

This Shiny for Python dashboard uses official Kenyan insurance statistics to examine premium and claims trends from 2019 to 2023. It focuses on private and commercial motor insurance and documents a proposed comparison of GLM, Random Forest, and Gradient Boosting.

[GitHub repository](https://github.com/valentino-scott/motor-insurance-pricing-ml-research) · [Official IRA report](https://ira.go.ke/assets/file/Insurance_Industry_Annual_Report_2023.pdf)

## Contents

- [Research objectives](#research-objectives)
- [Dashboard pages](#dashboard-pages)
- [Data and calculations](#data-and-calculations)
- [Proposed model comparison](#proposed-model-comparison)
- [Run locally](#run-locally)
- [Presentation walkthrough](#presentation-walkthrough)
- [Project files](#project-files)
- [Cloud deployment](#cloud-deployment)
- [Citation](#citation)

## Research objectives

1. Describe trends in premiums and claims and compare private and commercial motor insurance using official industry statistics.
2. Investigate factors associated with motor claim risk once verified policy-level records are available.
3. Develop and compare a Generalized Linear Model (GLM), Random Forest, and Gradient Boosting for predicting claim counts.
4. Assess whether the models can improve risk classification and support premium determination.

## Dashboard pages

| Page | What you can examine |
| --- | --- |
| Industry overview | Industry gross premiums, general insurance direct premiums, and the general insurance loss ratio |
| Motor insurance analysis | Private and commercial motor trends, the selected-year comparison, and a worked loss-ratio calculation |
| Premium trends | Gross direct premiums and net earned premiums over time, plus gross direct premiums by class |
| Claims analysis | General insurance incurred claims over time and incurred claims by class |
| Loss ratio analysis | The general insurance loss ratio over time and loss ratios by class |
| Data explorer | Selected-year figures by class, a measure selector, and CSV export |
| Uploaded data analysis | A separate workspace for summarizing a CSV or Excel file, plotting a column, and exporting the uploaded data |
| Data sources and methodology | Official source tables, calculations, and the proposed modelling approach |

Use **Reporting year** in the navbar to change the summary figures, class comparisons, tables, and official CSV export. Trend charts retain the full 2019–2023 series and mark the selected year with a dotted line.

## Data and calculations

The official analysis uses the Insurance Regulatory Authority of Kenya's *Insurance Industry Annual Report 2023*. The included CSVs contain published annual totals and class-level figures. The IRA marks 2023 figures as provisional. [Official report](https://ira.go.ke/assets/file/Insurance_Industry_Annual_Report_2023.pdf)

| IRA table | Report page | Figure |
| --- | --- | --- |
| 6 | 8 | Industry gross premiums |
| 22 | 33 | Gross direct premiums by class |
| 26 | 36 | Net earned premiums |
| 27 | 37 | Incurred claims |
| 28 | 38 | Published loss ratios for comparison |

| Measure | Calculation |
| --- | --- |
| Loss ratio (%) | 100 × incurred claims ÷ net earned premiums |
| Combined motor loss ratio (%) | 100 × combined private and commercial incurred claims ÷ combined private and commercial net earned premiums |
| Share of general direct premiums (%) | 100 × class gross direct premiums ÷ published general insurance direct premiums |
| KES billions | Published amount in KES thousands ÷ 1,000,000 |

The app calculates ratios before rounding for display. It uses the reported general insurance totals, including the 2023 gross direct premium total, which is KES 1,000 above the sum of the class figures. Industry gross premiums include inward reinsurance. General insurance direct premiums measure direct business within the general insurance classes.

### Optional uploads

Upload an anonymized `.csv` or `.xlsx` file up to 10 MB, with at most 100,000 rows and 200 columns. The page shows missing values, duplicate rows, a numeric summary, and a preview of the first 1,000 rows. Uploads feed only the upload workspace.

- `Kenyan_Motor_Insurance_2023_2024.csv` requires verification of its origin and authenticity before use in academic conclusions.
- `freMTPL2freq.csv` contains French motor insurance records and can be used to demonstrate modelling methods.

## Proposed model comparison

**First prediction target.** Estimate the expected number of claims during each policy's observed time on cover. Measure exposure in policy-years.

| Model | Proposed treatment of exposure |
| --- | --- |
| Generalized Linear Model (GLM) | Fit a Poisson GLM to claim counts using log exposure as an offset. This provides the actuarial baseline. |
| Random Forest | Fit trees to claim rates and weight each policy by exposure. The forest averages the trees' predictions. |
| Gradient Boosting | Fit trees in sequence to claim rates using Poisson loss and weight each policy by exposure. |

For the tree models, multiply the predicted annual rate by exposure to obtain expected claims over the policy's observed period. Compare the three models on the same held-out policies using Poisson deviance. Compare observed and predicted claim totals across risk groups to assess calibration. A later claim-amount comparison could use MAE or RMSE.

**Current research stage.** The dashboard reports descriptive results from the IRA aggregates. Model training and evaluation require verified policy-level records with exposure, claim counts, and relevant policy or vehicle characteristics. The aggregate comparisons describe differences between classes and cannot establish which individual factors caused them.

## Run locally

Use Python 3.12. From the directory containing `app.py`, create the environment and install the dependencies.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m shiny run --reload app.py
```

On Windows PowerShell, use `py -3.12 -m venv .venv` and activate it with `.\.venv\Scripts\Activate.ps1`. Then run the same installation and launch commands.

Open [http://127.0.0.1:8000](http://127.0.0.1:8000). Keep both IRA CSVs next to `app.py`. The app loads them at startup.

## Presentation walkthrough

1. **Motor insurance analysis.** Select 2023. Private motor had higher direct premiums than commercial motor (KES 30.39 billion versus KES 27.03 billion). Commercial motor had the higher loss ratio (74.6% versus 71.0%). Both figures are provisional.
2. **Data explorer.** Locate the commercial motor row and reproduce its loss ratio using the source values in KES thousands. Dividing 19,383,985 in incurred claims by 25,967,124 in net earned premiums and multiplying by 100 gives approximately 74.6%.
3. **Data sources and methodology.** Show IRA Tables 26–28, explain why the combined motor ratio uses summed claims and premiums, and describe how the proposed policy-level comparison accounts for different lengths of cover.

## Project files

| File | Purpose |
| --- | --- |
| [app.py](app.py) | Shiny interface, reactive calculations, charts, tables, and uploads |
| [ira_industry_totals.csv](ira_industry_totals.csv) | Published annual totals used in the industry overview and general insurance trends |
| [ira_general_classes.csv](ira_general_classes.csv) | Published figures by insurance class and year |
| [build_data.py](build_data.py) | Rebuilds both aggregate CSVs from the transcribed figures |
| [requirements.txt](requirements.txt) | Shiny, pandas, Matplotlib, and openpyxl dependencies |
| [.gitignore](.gitignore) | Excludes virtual environments, caches, local credentials, deployment records, and original research inputs from Git |

To rebuild the official CSVs, run `python build_data.py` from the app directory. This rewrites the two included CSV files. The standard startup uses the checked-in CSVs directly.

## Cloud deployment

For a new deployment, Posit recommends Connect Cloud. Connect your GitHub repository and select the app entry point, `app.py`. Keep `requirements.txt` and both official IRA CSVs in the app directory. [Shiny cloud hosting guide](https://shiny.posit.co/py/get-started/deploy-cloud.html)

### Existing shinyapps.io accounts

Install the deployment tool and configure your account using the token command from your [shinyapps.io](https://www.shinyapps.io/) account. Run that command locally.

```sh
python -m pip install rsconnect-python
rsconnect list
rsconnect deploy shiny . --name YOUR_CONFIGURED_ALIAS --title kenya-insurance-dashboard
```

Run deployment from the directory containing `app.py` and the two official CSVs. The deployment output provides the public URL after a successful upload.

## Citation

For the source statistics, cite **Insurance Regulatory Authority of Kenya. *Insurance Industry Annual Report 2023*. Tables 6, 22, and 26–28.** For a chart or calculated figure from this app, also cite Valentino N. Achira and the version of the dashboard you used. [IRA report](https://ira.go.ke/assets/file/Insurance_Industry_Annual_Report_2023.pdf) · [Project repository](https://github.com/valentino-scott/motor-insurance-pricing-ml-research)
