# Kenya Motor Insurance Pricing Research Dashboard

**Explore Kenya’s insurance market and test exposure-adjusted motor pricing models in one Shiny application.**

[![Open the live dashboard](https://img.shields.io/badge/Open_live_dashboard-155B4F?style=for-the-badge)](https://motor-insurance-pricing-ml-research-valentino-achira.shinyapps.io/kenya-insurance-dashboard/)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white)](.python-version)
[![Shiny for Python](https://img.shields.io/badge/Shiny_for_Python-1B629B?style=for-the-badge)](https://shiny.posit.co/py/)

*Enhancing Motor Insurance Pricing Using Machine Learning Techniques in Kenya*

Valentino N. Achira · Actuarial Science · Jaramogi Oginga Odinga University of Science and Technology (JOOUST)

[Dashboard guide](#dashboard-guide) · [Data and formulas](#data-and-formulas) · [Model methodology](#model-methodology) · [Run locally](#run-locally) · [Deploy](#deploy) · [Citation](#citation)

## What you can do

| Workflow | Input | Result |
| --- | --- | --- |
| Explore the Kenyan insurance market | Published IRA figures for 2019–2023 | Premium and claims trends, class comparisons, loss ratios, and downloadable charts |
| Clean a table | CSV, TSV, XLSX, JSON, or JSON Lines | Cleaned CSV, row and column audits, and a preview of the applied changes |
| Compare pricing models | Policy records with claim count, claim cost, exposure, and pre-pricing predictors | Development cross-validation, held-out loss estimates, and model diagnostics |
| Evaluate pricing scenarios | Fitted models, a policy profile, and expense, profit, and inflation assumptions | Risk bands, indicative annual premiums, and sensitivity estimates |

Open **Industry overview** to start with the bundled aggregates. Use **Download data** in the header to get both official IRA CSVs in a ZIP. Extract the archive and upload either CSV on **Data cleaning** to try the cleaning workflow with public data.

## Dashboard guide

| Area | Pages and controls |
| --- | --- |
| Market overview | **Industry overview** shows market premiums, portfolio composition and loss ratios. **Motor insurance analysis** compares private and commercial motor classes with its own class selector. |
| IRA market data | **Premium trends**, **Claims analysis**, **Loss ratio analysis**, and **Data explorer** cover annual trends and selected-year class figures. Use **Snapshot year**, **Trend start year**, and the measure selector where available. |
| Policy data | **Data management** handles uploads, mapping, data quality checks, summaries, and exports. **Data cleaning** applies table rules. **Exploratory data analysis**, **Statistical tests**, and **Frequency and severity** examine validated policy experience. |
| Model development | **GLM analysis**, **Random Forest**, **Gradient Boosting**, and **Model comparison** show model-specific diagnostics and results from a shared evaluation design. |
| Pricing and risk | **Risk classification** compares risk bands. **Premium simulator** evaluates a policy profile. **Sensitivity analysis** varies one input or assumption around that profile. |
| Research documentation | **Research findings** summarizes the active experiment. **Data sources and methodology** documents the source tables and modelling choices. |

Use Plotly hover labels to inspect charts. Chart cards provide PNG and plotted-data CSV exports. **Data explorer** exports class figures for the active snapshot and filter.

### Reproduce a published comparison

Select **2023 (provisional)** on **Motor insurance analysis**. Private motor reported **KES 30.39 billion** in direct premiums with a **71.0%** loss ratio. Commercial motor reported **KES 27.03 billion** in direct premiums with a **74.6%** loss ratio. In **Data explorer**, divide the commercial motor incurred claims of 19,383,985 by its net earned premiums of 25,967,124 and multiply by 100. Both inputs are in KES thousands. [IRA Insurance Industry Annual Report 2023](https://ira.go.ke/assets/file/Insurance_Industry_Annual_Report_2023.pdf)

## Data and formulas

The repository includes five annual industry totals and 65 class-year records transcribed from the *Insurance Industry Annual Report 2023*. The IRA marks 2023 figures as provisional. Industry gross premiums include inward reinsurance. General insurance direct premiums measure direct business in the general insurance classes. [IRA Insurance Industry Annual Report 2023](https://ira.go.ke/assets/file/Insurance_Industry_Annual_Report_2023.pdf)

| IRA table | Report page | Source measure |
| --- | --- | --- |
| 6 | 8 | Industry gross premiums |
| 22 | 33 | Gross direct premiums by class |
| 26 | 36 | Net earned premiums |
| 27 | 37 | Incurred claims |
| 28 | 38 | Published loss ratios for comparison |

| Dashboard measure | Calculation |
| --- | --- |
| Loss ratio (%) | 100 × incurred claims ÷ net earned premiums |
| Combined motor loss ratio (%) | 100 × sum of private and commercial incurred claims ÷ sum of their net earned premiums |
| Share of general direct premiums (%) | 100 × gross direct premiums in scope ÷ published general insurance direct premiums |
| KES billions | Published amount in KES thousands ÷ 1,000,000 |

The app computes ratios before display rounding and retains negative incurred-claims entries as reported. It uses the published general insurance totals. For 2023, the published general direct premium total differs from the class sum by KES 1,000.

### Upload and clean a table

| Accepted format | Import behavior |
| --- | --- |
| CSV and TSV | Header row supplies column names. CSV can detect comma, semicolon, tab, or pipe delimiters. |
| XLSX | Imports the first worksheet. |
| JSON | Accepts an array of flat records with scalar values. |
| JSON Lines (`.jsonl`, `.ndjson`) | Accepts one flat record per nonblank line. |

Each upload can contain up to **10 MB**, **100,000 rows**, and **200 columns**. Cleanup rules work with arbitrary column names.

1. Open **Policy data → Data cleaning** and upload a table in the sidebar.
2. Under **Standardize values**, choose text trimming, additional missing-value markers, or numeric conversion.
3. Under **Fill missing values**, select columns and provide a replacement. Under **Remove rows**, choose how to handle blanks, incomplete rows, or duplicates. Filling runs before row removal.
4. Review the audit and cleaned preview. Download the cleaned CSV or audit. Select **Use cleaned data in the analysis pages** to apply the cleaned copy to policy analysis.

### Map an actuarial dataset

| Field | Mapping |
| --- | --- |
| Claim count | Number of claims during the observation period |
| Total claim cost | Aggregate claim cost for the record, in KES |
| Exposure | Time at risk, specified in years, months, or days |
| Pre-pricing predictors | Rating characteristics available at the point of pricing |
| Earned premium | Optional amount in KES for adequacy comparisons |
| Policy or policyholder ID | Optional group identifier for repeated observations |
| Dataset provenance | Source, market, and observation period |

Upload anonymized records. The public aggregate CSVs support market analysis. The pricing experiment requires a separately mapped dataset with policy-level outcomes. The hosted app can preload the 2,000-record synthetic policy example published by francismbolu. The example is designed for modelling practice. [Motor Kenya Insurance on Kaggle](https://www.kaggle.com/datasets/francismbolu/motor-kenya-insurance) For local runs, the app checks for `Kenyan_Motor_Insurance_2023_2024.csv` in the parent directory first, then beside `app.py`. A session upload takes precedence.

## Model methodology

```mermaid
flowchart LR
    A["Policy records"] --> B["Clean and validate"]
    B --> C["Map outcomes, exposure and predictors"]
    C --> D["Development folds"]
    C --> E["Held-out records"]
    D --> F["Fit frequency and severity models"]
    F --> G["Predict annual pure premium"]
    G --> H["Scale to observed exposure and score"]
    E --> H
    G --> I["Risk bands and pricing scenarios"]
```

### Frequency and severity

Observed frequency is claim count divided by exposure years. Observed severity is total claim cost divided by claim count for records with claims. The prediction combines annual frequency and expected severity into **annual pure premium**. Multiplying by observed exposure years gives the expected total claim cost for each held-out record.

| Model | Frequency | Severity |
| --- | --- | --- |
| Generalized linear model (GLM) | Regularized Poisson regression with a log link | Regularized Gamma regression on positive costs, with a payment-probability adjustment when zero-cost claims occur |
| Random Forest | Exposure-weighted regression of annual claim rate | Claim-count-weighted regression on records with claims |
| Gradient Boosting | Exposure-weighted regression of annual claim rate | Claim-count-weighted regression on records with claims |

### Validation and interpretation

- **Comparable splits.** All models use the same holdout and development folds. Mapping an ID enables group-aware splitting and paired resampling.
- **Fold-local preprocessing.** Imputation, scaling, and categorical encoding are fitted within each training fold. The final fits use the full development sample.
- **Model selection.** The default pricing model is selected by mean development cross-validation RMSE. Held-out results report RMSE, MAE, R², actual-to-expected loss, and Tweedie, Poisson, and Gamma deviances where applicable. Paired bootstrap intervals compare the ensemble models with the GLM.
- **Separate GLM diagnostics.** The explanatory Poisson coefficient intervals and logistic claim-occurrence diagnostics come from separate fits. Binary diagnostic curves require both classes in the held-out sample.
- **Pricing scenarios.** Risk cutoffs come from development prediction quantiles. The simulator applies claim inflation, expense loading, and profit margin to an individual profile. Premiums are indicative research estimates.

Training requires at least **50 validated records**, at least one pre-pricing predictor, and at least five positive-cost and five zero-claim records in each training split. Grouped evaluation also requires at least ten distinct IDs. Record the data version, mappings, cleaning choices, holdout share, development folds, tree count, and seed when reproducing results.

## Run locally

Install Python 3.12 and clone the repository.

```bash
git clone https://github.com/valentino-scott/motor-insurance-pricing-ml-research.git
cd motor-insurance-pricing-ml-research
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m shiny run --reload app.py
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000). The app reads both aggregate CSVs from the same directory as `app.py`.

<details>
<summary>Windows PowerShell</summary>

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m shiny run --reload app.py
```

</details>

### Repository layout

| File | Responsibility |
| --- | --- |
| [app.py](app.py) | Shiny entry point, market views, upload routing, and aggregate downloads |
| [data_cleaning.py](data_cleaning.py) | Table parsing, cleaning rules, previews, and audits |
| [research_ui.py](research_ui.py) | Policy mapping, research pages, training controls, and pricing views |
| [pricing_models.py](pricing_models.py) | Policy validation, exposure-adjusted models, evaluation, and risk bands |
| [research_charts.py](research_charts.py) | Policy and model diagnostics |
| [statistical_charts.py](statistical_charts.py) | Interactive Plotly visuals and PNG and CSV exports |
| [ira_industry_totals.csv](ira_industry_totals.csv) · [ira_general_classes.csv](ira_general_classes.csv) | Bundled market and class-year aggregates |
| [build_data.py](build_data.py) | Rebuilds both CSVs from transcribed IRA values |
| [requirements.txt](requirements.txt) · [.python-version](.python-version) | Dependencies and Python version |

To regenerate the aggregates, run `python build_data.py` from the project directory. This rewrites both CSVs. Use `git diff -- ira_industry_totals.csv ira_general_classes.csv` to inspect the result.

## Deploy

The hosted app runs on shinyapps.io with Python 3.12. Activate a Python 3.12 environment, install `rsconnect-python`, and configure a nickname from your shinyapps.io account’s token settings. When updating an app, use its existing application ID. [Posit shinyapps.io deployment guide](https://docs.posit.co/shinyapps.io/guide/getting_started/)

The following Bash example copies the runtime files into a clean deployment directory. Replace the two placeholders with your configured nickname and existing app ID.

```bash
python -m pip install rsconnect-python
rsconnect list

bundle_dir=$(mktemp -d)
cp .python-version requirements.txt app.py data_cleaning.py pricing_models.py \
  research_ui.py research_charts.py statistical_charts.py \
  ira_general_classes.csv ira_industry_totals.csv "$bundle_dir/"

rsconnect deploy shiny "$bundle_dir" \
  --name YOUR_CONFIGURED_NICKNAME \
  --app-id YOUR_EXISTING_APP_ID \
  --title kenya-insurance-dashboard
```

The clean bundle contains the code and public IRA aggregates. To enable the default policy example, place a copy of the approved `Kenyan_Motor_Insurance_2023_2024.csv` beside `app.py` in that bundle. Keep credentials, virtual environments, and private policy files outside the bundle.

## Citation

- **Official data.** Insurance Regulatory Authority of Kenya. *Insurance Industry Annual Report 2023*. Tables 6, 22, and 26–28. [Annual report](https://ira.go.ke/assets/file/Insurance_Industry_Annual_Report_2023.pdf)
- **Software and figures.** Achira, Valentino N. *Kenya Motor Insurance Pricing Research Dashboard*. Include the Git commit used and the download date when citing an exported figure. [Project repository](https://github.com/valentino-scott/motor-insurance-pricing-ml-research)
