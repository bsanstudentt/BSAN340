# BSAN 340 Data Lab

A Streamlit toolbox for exploratory data analysis, text analysis, clustering, linear and logistic regression, and an optional AI assistant. The app was adapted from the public [BSAN340 GitHub repository](https://github.com/bsanstudentt/BSAN340).

## Run locally

Requires Python 3.10 or newer.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Open the local URL printed by Streamlit, usually http://localhost:8501. If PowerShell cannot find `python`, use the full path to your installed Python executable or start a new PowerShell window after adding Python to PATH.

The sidebar starts with the included retail customer sample. Keep `data/retail_customer_analytics.csv` in the GitHub repository next to the deployed app (the loader also checks the app folder and bundled project folder). Commit this CSV along with `app.py`; Streamlit Cloud cannot load a file that only exists on your computer. Upload CSV or Excel files to analyze your own data. The included `data/spotify_data_clean.csv` is another practice dataset.

## Optional AI assistant

Set `OPENAI_API_KEY` before starting the app. You can also set `OPENAI_MODEL`; the default is `gpt-4.1-mini`. Keep API keys out of source files. When enabled, the assistant sends the dataset schema, up to eight sample rows, and your question to the configured OpenAI model.

## Features

- CSV and Excel upload, selectable working columns, and configurable missing-value handling
- Section-specific Save and Reset controls for Overview, Explore, Visualize, Text analysis, Clustering, and Regression. Saves are scoped to the current browser session, kept independently per section, and outputs recalculate from saved selections when revisited.
- Create labeled categorical copies of 0/1 fields such as churned, converted_after_campaign, and recommended while preserving the numeric originals for logistic models
- Dataset dimensions, variable types, duplicate identifier checks, missingness, summary statistics, and plots
- Pearson and Spearman correlations, categorical crosstabs with chi-square tests, and numeric-by-category summaries with Kruskal–Wallis tests
- Explore distributions and numeric summaries together; categorical frequency tables include count and share percentage, with one-click suggestions for relevant comparisons
- Chart builder for distributions, grouped comparisons, scatter plots, category counts, and correlation heatmaps
- Automatically suggest a useful category split or scatter plot variable pair
- Visualization summary statistics follow the selected chart variables; redundant categorical summary tables are omitted
- VADER sentiment, rating/sentiment comparisons and disagreement examples, word counts, and phrase frequencies
- Standardized K-means clustering with elbow diagnostics, silhouette score, cluster profiles, and CSV export
- OLS coefficients, p-values, model fit statistics, diagnostics, holdout evaluation, and interactive predictions
- Separate OLS variable-selection mode using forward, backward, or stepwise AIC/BIC; standard linear regression keeps predictors user-selected and editable, with one-click predictor suggestions
- One-click suggestions for regression predictors and clustering variables, with the option to edit the selections
- Contextual interpretations of key patterns in data quality summaries, charts, statistical tests, text analyses, cluster profiles, and regression diagnostics
- P-values in analysis metrics and coefficient tables displayed to four significant figures
- Binary logistic regression with a holdout sample, configurable classification threshold, confusion matrix, classification rates, ROC/AUC, odds ratios, and separate false-positive/false-negative cost totals
- Optional OpenAI data-analysis assistant

## Project files

- `app.py` — Streamlit interface and analysis features
- `data/retail_customer_analytics.csv` — default example dataset
- `data/spotify_data_clean.csv` — additional text-analysis example dataset
- `.streamlit/config.toml` — light theme settings
- `requirements.txt` — Python dependencies

## Notebook feature coverage and current gaps

The app supports the main EDA and regression exercises across HW1, HW2, and HW4–HW6: data inspection and quality checks, distributions and group comparisons, associations, OLS model building and prediction, AIC/BIC variable selection, and logistic classification metrics including ROC/AUC.

The HW3 notebook's sentiment scoring, sentiment/rating disagreement review, phrase counts, and general K-means segmentation are also supported. The app does not currently reproduce every notebook workflow: it lacks product-to-product recommendations from review text, explicit regression interaction-term controls, and side-by-side logistic model comparison. These are useful follow-on additions if you want close parity with those particular assignments.

Regression results describe associations and model performance; they do not establish causation. Review data quality and model assumptions before using results for consequential decisions.
