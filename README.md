# Data Lab

A Streamlit starter toolbox for exploratory data analysis, text analysis, clustering, regression, and an optional AI assistant.

## Run locally

Requires Python 3.10 or newer.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Open http://localhost:8501 in your browser. Streamlit can also print a network URL for opening the app from another device on your network.

To enable the assistant locally, set `OPENAI_API_KEY` before starting Streamlit. Optionally set `OPENAI_MODEL` (defaults to `gpt-4.1-mini`). For a hosted deployment, add `OPENAI_API_KEY` and optionally `OPENAI_MODEL` to the host's Streamlit secrets settings. Keep the key out of source files. Dataset previews and a small sample are sent to the configured model with the user's question.

## Included starter features

- CSV and Excel upload; sample dataset available from the sidebar
- Includes `data/spotify_data_clean.csv` as the default example dataset
- The app theme is set to light mode, with the toolbar minimized to remove the theme switcher
- Select or clear active variables from the overview; all pages use the selected variables
- Missing-data options to drop rows with blanks or fill active numeric columns with the mean or median; the uploaded source remains available so choices can be changed
- Dataset overview, type counts, missingness, and summary statistics
- Numeric distributions and bivariate scatter plots with OLS trend line
- A chart builder that suggests charts from column types, with histograms, box plots, scatter plots, category summaries, and correlation heatmaps
- Numeric and categorical summary tables with missingness, spread, unique counts, and most common values
- VADER compound sentiment scoring and word/phrase frequency
- Standardized K-means with silhouette score and CSV export
- OLS coefficients, standard errors, p-values, R², adjusted R², AIC, BIC, RMSE, F-statistics, fitted-value diagnostics, and full statsmodels summary
- OLS predictor selection with forward, backward, or stepwise procedures, selectable AIC/BIC criteria, selection path, and full final-model summary
- Binary logistic regression with holdout accuracy, confusion matrix, coefficients, and odds ratios
- Optional OpenAI Responses API assistant

This is a starter app. Review data handling and model assumptions before using it for consequential decisions.

## Project files

- `app.py` — Streamlit interface and analysis features
- `data/spotify_data_clean.csv` — included example dataset loaded by default
- `.streamlit/config.toml` — light theme and minimal toolbar settings
- `requirements.txt` — Python packages needed to run the app
- `PROJECT_STATUS.md` — current project handoff and development notes
