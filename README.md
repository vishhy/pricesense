# PriceSense: AI price and demand forecasting for Indian MSMEs

PABF (Predictive Analytics for Business Forecasting) term project, IIM Shillong, PGP 2025-27.

PriceSense pulls **live** daily prices from Yahoo Finance and forecasts them. It covers USD/INR, crude oil,
natural gas, gold, copper, cotton, carbon allowances and more, or any NSE/BSE symbol, or your own sales CSV.
It then tells a buyer or seller whether to **buy now, wait or stagger** purchases, with a calibrated 80%
risk band and the rupee value at risk.

## What is inside

| Path | Purpose |
|---|---|
| `app.py` | Streamlit app with five tabs: Forecast & decision, Model lab, Data & diagnostics, Plans & pricing, How it works |
| `core/data.py` | Live data (yfinance, then the Yahoo chart API, then FRED/EIA mirrors), preprocessing, ₹ conversion, CSV upload |
| `core/models.py` | 13 models: Naive, Seasonal naive, Drift, Moving average, SES, damped Holt, Holt-Winters, auto ARIMA/SARIMA, Ridge AR, Random Forest, Gradient Boosting, MLP, LSTM (NumPy); quantile-GB risk band; conformal calibration |
| `core/engine.py` | Rolling-origin back-test, metrics (MAE, RMSE, MAPE, MASE, direction hit, skill vs naive), ensemble, decision layer |
| `tests/test_engine.py` | LSTM gradient check, seasonal sanity test, decision rules, CSV parsing |
| `notebooks/PriceSense_Experiments.ipynb` | Executed experiments used in the report; figures and CSVs in `notebooks/results/` |
| `data/monthly-car-sales.csv` | Sample demand dataset (Jason Brownlee datasets) for the own-data demo |

## Run locally

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py                                  # http://localhost:8501
python -m pytest -q tests                             # 4 passed
```

Python 3.11 or newer is required. The first forecast takes 15-30 s while 13 models are back-tested; results are
then cached.

## Deploy free on Streamlit Community Cloud (gives you the app link)

1. Create a **public** GitHub repository (e.g. `pricesense`) and upload the *contents* of this folder, so that
   `app.py` sits at the top level of the repo. Include the hidden `.streamlit/` folder.
2. Go to https://share.streamlit.io and sign in with GitHub.
3. Click **Create app** → *Deploy a public app from GitHub* → choose your repo, branch `main`, main file `app.py`.
4. Optional: under *Advanced settings* pick Python 3.12. Click **Deploy**.
5. After 3-5 minutes of installing, the app is live at `https://<your-name>-pricesense.streamlit.app`.
   That is the link to submit.

If Yahoo Finance rate-limits the shared cloud server, the app falls back automatically to the FRED/EIA
mirrors for USD/INR, Brent, WTI and natural gas, and tells you which source it used. For other assets, wait a
minute and press **Run forecast** again.

## Recording the demo video (about 5 minutes)

1. Open the app link; point out the live data source and fetch-time chips.
2. USD/INR, daily, 20 days: read the recommendation, the 80% range and the ₹ value at risk.
3. Model lab: 13 models compete; show ensemble weights, band calibration and the back-test chart.
4. Energy → Brent Crude Oil, weekly, ₹ on: show the driver importance and the decision.
5. Data & diagnostics: ADF test and ACF/PACF (why the models use differences).
6. Your own data (CSV): run the sample car-sales file; show the demand plan and SARIMA topping the leaderboard.
7. Plans & pricing: the business case.

Forecasts are probabilistic decision support, not investment advice.
