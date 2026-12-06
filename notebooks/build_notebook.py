"""Builds PriceSense_Experiments.ipynb (run: python notebooks/build_notebook.py)."""
import nbformat as nbf

nb = nbf.v4.new_notebook()
C = []


def md(s):
    C.append(nbf.v4.new_markdown_cell(s.strip()))


def code(s):
    C.append(nbf.v4.new_code_cell(s.strip()))


md("""
# PriceSense: forecasting experiments
**PABF term project, IIM Shillong (PGP 2025-27)**

This notebook runs the experiments behind the PriceSense app and the project report. It uses **the same
engine code** as the app (`core/`), so every number here can be reproduced in the app itself.

| # | Experiment | Business question |
|---|---|---|
| 1 | USD/INR, daily, 20-business-day horizon | Should an importer book forward cover this month? |
| 2 | Brent crude in ₹, weekly, 8-week horizon | Should a fleet operator pre-buy fuel? |
| 3 | Henry Hub natural gas, daily, 20-day horizon | How risky is gas cost for a ceramics unit? |
| 4 | Monthly car sales (demand), 6-month horizon | How much stock should a dealer plan for? |
| 5 | Ablation: ML with vs without market drivers | Does multivariate information help? |
| 6 | Risk-band calibration | Does the 80% band really cover 80%? |
| 7 | LSTM learning curve | Is the hand-written LSTM learning? |
""")

code("""
import sys, warnings, time
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
warnings.filterwarnings("ignore")
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT))
from core.data import load_ticker, preprocess, to_inr, parse_uploaded_csv
from core.engine import run_forecast, recommend
from core.models import NumpyLSTM
OUT = ROOT / "notebooks" / "results"; OUT.mkdir(exist_ok=True)
pd.set_option("display.width", 160); pd.set_option("display.precision", 3)
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False})
print("Run at", pd.Timestamp.now(tz="Asia/Kolkata").strftime("%d %b %Y %H:%M IST"))
""")

md("""
## Data acquisition
`load_ticker` tries Yahoo Finance first (the `yfinance` library, then the raw chart API). If Yahoo is
unreachable it falls back to FRED/EIA open-data mirrors. The `source` printed below records which feed
produced each series. This keeps the experiment auditable.
""")

code("""
YEARS = 5
raw = {}
for t in ["INR=X", "BZ=F", "NG=F", "DX-Y.NYB"]:
    r = load_ticker(t, YEARS)
    if r.ok:
        raw[t] = r.series
    print(f"{t:10s} ok={r.ok!s:5s} rows={0 if r.series is None else len(r.series):5d}  source={r.source}")
""")

md("""
**Interpretation.** Each series is a daily closing price. In the app the same call runs every 30 minutes,
so forecasts always start from the latest price.
""")


md("## Experiment 1: USD/INR (daily, h = 20 business days, Brent as a driver)")
code("""
usd, prep = preprocess(raw["INR=X"], "B")
drivers = pd.DataFrame({k: preprocess(raw[k], "B")[0] for k in ["BZ=F", "DX-Y.NYB"] if k in raw})
MODELS_DAILY = [m for m in __import__("core.models", fromlist=["MODELS"]).MODELS
                if m not in ("Seasonal naive", "Holt-Winters (seasonal)")]
t0 = time.time()
res1 = run_forecast(usd, h=20, rule="B", model_names=MODELS_DAILY, exog=drivers)
print(prep); print(f"runtime {time.time()-t0:.1f}s; ARIMA spec {res1['arima_spec']}")
lb1 = res1["leaderboard"]; lb1.to_csv(OUT / "exp1_usdinr_leaderboard.csv", index=False)
lb1[["Model","Family","MAE","RMSE","MAPE %","MASE","Direction hit %","Skill vs naive %"]]
""")

code("""
def plot_forecast(series, res, title, fname, span=260):
    fig, ax = plt.subplots(figsize=(10, 4))
    h = series.iloc[-span:]
    ax.plot(h.index, h.values, color="#5C6B73", lw=1.2, label="History")
    ax.fill_between(res["future_index"], res["lower"], res["upper"], color="#0F4C5C", alpha=0.15, label="80% band")
    ax.plot([h.index[-1], *res["future_index"]], [h.iloc[-1], *res["ensemble"]], color="#0F4C5C", lw=2.5, label="Ensemble forecast")
    for i, idx in enumerate(res["backtest_index"]):
        ax.plot(idx, res["ens_folds"][i], color="#E36414", lw=1.5, ls="--", label="Back-test forecasts" if i == 0 else None)
    ax.set_title(title); ax.legend(loc="upper left", fontsize=8); fig.tight_layout()
    fig.savefig(OUT / fname, dpi=150); plt.show()

plot_forecast(usd, res1, "USD/INR: 20-business-day forecast with back-test windows", "exp1_usdinr.png")
rec1 = recommend(usd.iloc[-1], res1["ensemble"], res1["lower"], res1["upper"], res1["p_up"], "buy")
print({k: rec1[k] for k in ("action", "exp_change", "p_adverse")}, "| weights:", {k: round(v, 2) for k, v in res1["weights"].items()})
""")

md("""
**Interpretation.** On a daily horizon the rupee behaves almost like a random walk, so simple
level-following models (naive, SES, ARIMA(0,1,0)) are hard to beat. This matches the efficient-markets
literature and the M4 finding that simple methods are strong on financial series. Most of the business
value therefore comes from the **risk band and decision layer**, not from a sharper point forecast. An
importer learns how wide the plausible range is, which tells them how much forward cover is worth.
""")

md("## Experiment 2: Brent crude in ₹ (weekly, h = 8 weeks)")
code("""
brent_inr = to_inr(raw["BZ=F"], raw["INR=X"])
brent_w, _ = preprocess(brent_inr, "W-FRI")
drivers_w = pd.DataFrame({k: preprocess(raw[k], "W-FRI")[0] for k in ["DX-Y.NYB", "NG=F"] if k in raw})
res2 = run_forecast(brent_w, h=8, rule="W-FRI", exog=drivers_w)
lb2 = res2["leaderboard"]; lb2.to_csv(OUT / "exp2_brent_leaderboard.csv", index=False)
plot_forecast(brent_w, res2, "Brent crude (₹/barrel, weekly): 8-week forecast", "exp2_brent.png", span=156)
lb2[["Model","Family","MAE","RMSE","MAPE %","MASE","Direction hit %","Skill vs naive %"]]
""")

md("## Experiment 3: Henry Hub natural gas (daily, h = 20)")
code("""
gas, _ = preprocess(raw["NG=F"], "B")
res3 = run_forecast(gas, h=20, rule="B", model_names=MODELS_DAILY,
                    exog=pd.DataFrame({k: preprocess(raw[k], "B")[0] for k in ["BZ=F"] if k in raw}))
lb3 = res3["leaderboard"]; lb3.to_csv(OUT / "exp3_gas_leaderboard.csv", index=False)
plot_forecast(gas, res3, "Natural gas (US$/MMBtu): 20-day forecast", "exp3_gas.png")
lb3[["Model","Family","MAE","RMSE","MAPE %","MASE","Direction hit %","Skill vs naive %"]]
""")

md("""
## Experiment 4: demand forecasting on seasonal data (monthly car sales)
This is the *Bring Your Own Data* use case. The dataset is from Jason Brownlee's public dataset collection
(a course reading): monthly car sales in Quebec, 1960-68.
""")
code("""
cars, msg = parse_uploaded_csv(ROOT / "data" / "monthly-car-sales.csv")
cars_m, _ = preprocess(cars, "ME", how="sum")
res4 = run_forecast(cars_m, h=6, rule="ME", n_folds=3)
lb4 = res4["leaderboard"]; lb4.to_csv(OUT / "exp4_cars_leaderboard.csv", index=False)
plot_forecast(cars_m, res4, "Monthly car sales: 6-month demand forecast", "exp4_cars.png", span=108)
print("ARIMA/SARIMA chosen:", res4["arima_spec"])
lb4[["Model","Family","MAE","RMSE","MAPE %","MASE","Direction hit %","Skill vs naive %"]]
""")

md("""
**Interpretation.** With strong seasonality the ranking flips: seasonal models (Holt-Winters, seasonal
naive, SARIMA) and the ML models that use the *same-month-last-year* lag clearly beat the naive benchmark.
This shows why PriceSense runs a back-test contest every time instead of hard-coding one model.
""")

md("## Experiment 5: ablation, ML models with vs without market drivers")
code("""
ml = ["Naive (random walk)", "Linear AR regression", "Random Forest", "Gradient Boosting", "MLP neural network"]
a_with = run_forecast(usd, 20, "B", ml, exog=drivers)["leaderboard"].set_index("Model")
a_wo = run_forecast(usd, 20, "B", ml, exog=None)["leaderboard"].set_index("Model")
abl = pd.DataFrame({"MASE univariate": a_wo["MASE"], "MASE with drivers": a_with["MASE"]}).drop(index="ENSEMBLE (top-3 weighted)")
abl["Change %"] = (abl["MASE with drivers"] / abl["MASE univariate"] - 1) * 100
abl.to_csv(OUT / "exp5_ablation.csv"); abl
""")

md("## Experiment 6: risk-band calibration (conformal)")
code("""
cal = pd.DataFrame([{ "Experiment": n, "Raw QR coverage %": r["coverage"]["raw"],
                      "Scale factor κ": r["coverage"]["kappa"], "Calibrated coverage %": r["coverage"]["calibrated"],
                      "P(rise)": r["p_up"] }
                    for n, r in [("USD/INR daily", res1), ("Brent ₹ weekly", res2), ("Nat gas daily", res3), ("Car sales monthly", res4)]])
cal.to_csv(OUT / "exp6_calibration.csv", index=False); cal
""")

md("""
**Interpretation.** On its own, quantile gradient boosting tends to produce bands that are too narrow
(under-coverage), because financial volatility clusters and shifts regime. The conformal scale factor κ,
learned from the back-test, widens the band until it covers about 80% of past outcomes. This makes
the "80% likely range" an honest number to show a paying customer.
""")

md("## Experiment 7: LSTM learning curve (NumPy implementation)")
code("""
d = np.diff(np.log(usd.values)); s = (d - d.mean()) / d.std(); W = 20
X = np.lib.stride_tricks.sliding_window_view(s[:-1], W)[..., None]; y = s[W:]
net = NumpyLSTM(1, 24, seed=42).fit(X, y, epochs=40)
fig, ax = plt.subplots(figsize=(6, 3)); ax.plot(net.history, marker="o")
ax.set_xlabel("epoch"); ax.set_ylabel("validation MSE (standardised)"); ax.set_title("LSTM validation loss")
fig.tight_layout(); fig.savefig(OUT / "exp7_lstm_curve.png", dpi=150); plt.show()
print("epochs run:", len(net.history), "best val MSE:", round(min(net.history), 4))
""")

md("""
**Interpretation.** Validation loss barely improves after the first epochs, and early stopping ends
training early. The loss sits above 1.0 because the validation window (the latest 15% of data) is more
volatile than the full-sample average used for standardisation. This is the expected result for an
efficient market: the network finds little exploitable structure in daily FX returns. That is why the
ensemble does not blindly trust deep learning; the LSTM earns weight only when the back-test supports it
(for example, it beats the naive benchmark on weekly Brent).
""")

md("## Summary table for the report")
code("""
rows = []
for n, r in [("USD/INR daily h=20", res1), ("Brent ₹ weekly h=8", res2), ("Nat gas daily h=20", res3), ("Car sales monthly h=6", res4)]:
    lb = r["leaderboard"]; best = lb.iloc[1]; ens = lb.iloc[0]
    naive = lb.set_index("Model").loc["Naive (random walk)"]
    rows.append({"Experiment": n, "Best single model": best["Model"], "Best MASE": best["MASE"],
                 "Ensemble MASE": ens["MASE"], "Naive MASE": naive["MASE"],
                 "Ensemble MAPE %": ens["MAPE %"], "Ensemble skill vs naive %": ens.get("Skill vs naive %"),
                 "Ensemble members": ", ".join(r["weights"])})
summary = pd.DataFrame(rows); summary.to_csv(OUT / "summary.csv", index=False); summary
""")

nb["cells"] = C
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, "notebooks/PriceSense_Experiments.ipynb")
print("written")
