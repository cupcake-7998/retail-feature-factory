# Retail Feature Factory

Create derived retail predictors and evaluate a Random Forest regression baseline.

## Live Streamlit app

[Open Retail Feature Factory](https://retail-feature-factory-8ykjhlldsapwkkkzldrpyr.streamlit.app/)

## Overview

Derived features can represent useful relationships in the data. A train/test split and a preprocessing pipeline provide a baseline for evaluating the order-value prediction task.

## Features

- Upload a CSV with an OrderValue target or use the bundled sample.
- Create income-per-item, items-per-delivery-day, and discount-band features when their source columns are present.
- Impute, scale, and encode features in a pipeline.
- Review MAE, RMSE, R-squared, and example predictions.

## Method

Feature engineering with a train/test split and scikit-learn RandomForestRegressor pipeline.

## Flow diagram

```mermaid
flowchart TD
  A[Load CSV and check OrderValue] --> B[Create useful derived features]
  B --> C[Split training and test rows]
  C --> D[Impute, scale, and encode features]
  D --> E[Train Random Forest regressor]
  E --> F[Report MAE, RMSE, and R-squared]
```

**In simple English:** Follow the arrows from the CSV input through the analysis to the report or visualization.

## Concepts and tools in simple English

- **Feature engineering:** create useful model inputs from existing columns.
- **Pipeline:** run preparation steps in a consistent order.
- **Random Forest:** combine many decision trees to make a prediction.
- **MAE and RMSE:** average prediction-error measures; lower is generally better. **R-squared** summarizes how much variation the model explains.

- **Python:** the programming language used for the app and analysis.
- **Streamlit:** turns Python code into an interactive web page.
- **Pandas:** reads CSV files and works with rows and columns.
- **NumPy:** supports numeric calculations.
- **Matplotlib and Seaborn:** create charts where the project needs them.
- **scikit-learn:** provides the imputation, preprocessing, dimensionality-reduction, or modeling tools used here.

## Dataset and input requirements

`retail_customer_orders.csv` contains 1,200 **synthetic** retail-order records created for learning; it is not real customer data. The app loads the copy in this project folder when no upload is provided.

OrderValue and at least one predictor column are required, with at least five rows.

Sample columns: `CustomerAge`, `AnnualIncome`, `ItemsCount`, `DiscountRate`, `DeliveryDays`, `City`, `OrderChannel`, `ProductCategory`, `Membership`, and `OrderValue`.

## Technology

Python, Streamlit, Pandas, NumPy, Matplotlib, Seaborn, and scikit-learn

## Run locally

Python 3.10 or later is recommended.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
streamlit run app.py
```

On macOS or Linux, activate the environment with `source .venv/bin/activate` instead of the PowerShell activation command. Streamlit prints the local URL when the app starts.

Open `app.ipynb` in VS Code or Jupyter for the project guide, sample data, data preview, and code arranged in setup, input, and analysis cells. Use `app.py` as the runnable Streamlit entry point.

## Repository contents

```text
.
|-- app.py
|-- app.ipynb
|-- retail_customer_orders.csv
|-- requirements.txt
|-- README.md
`-- .gitignore
```

## Interpretation and limitations

Use only predictors available at prediction time. Target leakage can make evaluation results misleading. A single split is a baseline, not a full model validation.

This is an educational example. Review data quality and domain context before using results to make decisions.
