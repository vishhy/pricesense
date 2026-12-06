"""
PriceSense - AI price forecasting for Indian MSME buyers, sellers and treasury teams.

Run locally:   streamlit run app.py
Course:        Predictive Analytics for Business Forecasting (PABF), IIM Shillong, PGP 2025-27
"""
from __future__ import annotations

import datetime as dt
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from core.data import (ASSETS, FREQ_LABEL, FREQ_RULES, SEASON_LENGTH, find_asset, infer_rule,
                       load_ticker, parse_uploaded_csv, preprocess, to_inr)
from core.engine import budget_impact, recommend, run_forecast
from core.models import MODELS

APP_DIR = Path(__file__).parent
BRAND = "#0F4C5C"
ACCENT = "#E36414"
HIST_C = "#5C6B73"
BAND_C = "rgba(15,76,92,0.15)"

st.set_page_config(page_title="PriceSense | AI price forecasting", page_icon="📈", layout="wide")

st.markdown(f"""
<style>
.block-container {{padding-top: 1.6rem; padding-bottom: 2rem;}}
.ps-hero {{background: linear-gradient(90deg, {BRAND} 0%, #1d6f84 100%); color: white;
          padding: 18px 24px; border-radius: 14px; margin-bottom: 14px;}}
.ps-hero h1 {{color: white; font-size: 1.9rem; margin: 0;}}
.ps-hero p {{color: #d9eef2; margin: 4px 0 0 0; font-size: 1rem;}}
.ps-chip {{display:inline-block; background:#eef5f7; color:{BRAND}; border:1px solid #cfe3e8;
          padding:2px 10px; border-radius:999px; font-size:0.8rem; margin-right:6px;}}
.ps-chip-warn {{background:#fff4e5; color:#8a4b00; border-color:#ffd8a8;}}
.ps-reco {{border-radius: 14px; padding: 16px 20px; color: white; margin: 6px 0 4px 0;}}
.ps-reco h3 {{color: white; margin: 0 0 4px 0; font-size: 1.35rem;}}
.ps-reco p {{margin: 0; font-size: 0.98rem;}}
.ps-card {{border:1px solid #e3e8ea; border-radius:14px; padding:18px; height:100%; background:#fff;}}
.ps-card h4 {{margin-top:0; color:{BRAND};}}
.ps-price {{font-size:1.7rem; font-weight:700; color:#1b1b1b;}}
.ps-small {{color:#5c6b73; font-size:0.85rem;}}
div[data-testid="stMetricValue"] {{font-size: 1.45rem;}}
</style>
""", unsafe_allow_html=True)


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
def money(x: float, ccy: str) -> str:
    if ccy == "INR":
        a = abs(x)
        if a >= 1e7:
            return f"₹{x / 1e7:,.2f} Cr"
        if a >= 1e5:
            return f"₹{x / 1e5:,.2f} L"
        return f"₹{x:,.0f}"
    if ccy == "USD":
        a = abs(x)
        if a >= 1e6:
            return f"US${x / 1e6:,.2f} M"
        return f"US${x:,.0f}"
    return f"{x:,.0f}"


def price_fmt(x: float) -> str:
    return f"{x:,.4f}" if abs(x) < 10 else f"{x:,.2f}"


@st.cache_data(ttl=1800, show_spinner=False)
def get_data(ticker: str, years: int):
    return load_ticker(ticker, years)


@st.cache_data(show_spinner=False, max_entries=24)
def get_forecast(series: pd.Series, h: int, rule: str, models: tuple, exog: pd.DataFrame | None,
                 lstm_epochs: int):
    return run_forecast(series, h, rule, list(models), exog=exog, lstm_epochs=lstm_epochs)


def horizon_bounds(rule: str):
    return {"B": (5, 60, 20), "D": (7, 90, 28), "W-FRI": (4, 26, 8), "ME": (3, 18, 6)}[rule]


# --------------------------------------------------------------------------
# Sidebar
# --------------------------------------------------------------------------
st.sidebar.markdown(f"<h2 style='color:{BRAND};margin-bottom:0'>📈 PriceSense</h2>"
                    "<div class='ps-small'>Know tomorrow's price today</div>", unsafe_allow_html=True)
mode = st.sidebar.radio("Data", ["Live market prices", "Your own data (CSV)"], horizontal=True)

with st.sidebar.form("controls"):
    if mode == "Live market prices":
        cat = st.selectbox("Category", list(ASSETS))
        asset_name = st.selectbox("Asset", list(ASSETS[cat]))
        custom = st.text_input("…or any Yahoo Finance symbol (optional)", placeholder="e.g. RELIANCE.NS, TATASTEEL.NS")
        years = st.select_slider("History used for training", options=[2, 5, 10], value=5,
                                 format_func=lambda y: f"{y} years")
        freq_label = st.selectbox("Forecast frequency", list(FREQ_RULES), index=0)
        rule = FREQ_RULES[freq_label]
        meta = find_asset(asset_name) if not custom.strip() else None
        show_inr = False
        if meta and meta["ccy"] == "USD":
            show_inr = st.toggle("Show prices in ₹ (live USD/INR conversion)", value=True)
        use_drivers = st.toggle("Use market drivers (multivariate ML)", value=True,
                                help="Adds lagged changes of related markets (e.g. Brent, US Dollar Index) "
                                     "as predictors for the machine-learning models.")
    else:
        up = st.file_uploader("Upload CSV (date column + value column)", type=["csv"])
        use_sample = st.checkbox("Use sample data: monthly car sales (Jason Brownlee datasets)", value=up is None)
        flow = st.radio("What is the value?", ["A flow (sales, demand, volume)", "A price / level"],
                        help="Flows are summed when converting to a lower frequency; prices take the last value.")
        freq_choice = st.selectbox("Frequency", ["Auto-detect"] + ["Daily", "Weekly", "Monthly"])
        use_drivers = False
        show_inr = False
    lo, hi, default_h = horizon_bounds(rule if mode == "Live market prices" else "ME")
    h_raw = st.slider("Forecast horizon (periods ahead)", 3, 90, default_h)
    if mode == "Live market prices":
        exposure_label = st.radio("Your exposure", ["I buy this (cost)", "I sell this (revenue)"])
        volume = st.number_input("Quantity over the horizon", min_value=0.0,
                                 value=float(meta.get("qty", 1000)) if meta else 1000.0, step=100.0,
                                 help="Barrels, troy oz, lb, US$ etc. Used for the budget-impact estimate.")
    else:
        exposure_label, volume = "I buy this (cost)", 0.0
    with st.expander("Advanced model settings"):
        chosen = st.multiselect("Models to compete", list(MODELS), default=list(MODELS))
        lstm_epochs = st.slider("LSTM training epochs", 10, 60, 30)
        threshold = st.slider("Action threshold (% move)", 0.25, 5.0, 1.0, 0.25,
                              help="Minimum expected move before the app recommends acting now or waiting.")
    st.form_submit_button("Run forecast", type="primary", width="stretch")

st.sidebar.caption("Prices refresh every 30 minutes from Yahoo Finance. Forecasts are decision support, "
                   "not investment advice.")

exposure = "buy" if exposure_label.startswith("I buy") else "sell"

# --------------------------------------------------------------------------
# Load + preprocess
# --------------------------------------------------------------------------
notes: list[str] = []
exog = None
if mode == "Live market prices":
    ticker = custom.strip().upper() if custom.strip() else meta["ticker"]
    title = custom.strip().upper() if custom.strip() else asset_name
    with st.spinner(f"Fetching live data for {title}…"):
        res = get_data(ticker, years)
    if not res.ok:
        st.error(f"Could not fetch data for **{ticker}** right now. Yahoo Finance may be rate-limiting; "
                 "please retry in a minute, or check the symbol on finance.yahoo.com.")
        st.caption(" · ".join(res.notes))
        st.stop()
    raw = res.series * (meta.get("scale", 1.0) if meta else 1.0)
    ccy = meta["ccy"] if meta else ""
    unit = meta["unit"] if meta else "price"
    source, fetched_at = res.source, res.fetched_at
    notes += res.notes
    if show_inr:
        fx = get_data("INR=X", years)
        if fx.ok:
            raw = to_inr(raw, fx.series)
            ccy = "INR"
            source += " · converted with live USD/INR"
        else:
            st.warning("USD/INR unavailable, so prices are shown in US$.")
    series, prep = preprocess(raw, rule)
    if use_drivers and meta:
        cols = {}
        for d_t in meta.get("drivers", []):
            d_res = get_data(d_t, years)
            if d_res.ok:
                d_s, _ = preprocess(d_res.series, rule)
                cols[d_t] = d_s
        exog = pd.DataFrame(cols) if cols else None
    who = meta["who"] if meta else "Any business exposed to this market"
else:
    if up is not None and not use_sample:
        s_raw, msg = parse_uploaded_csv(up)
        title = Path(up.name).stem
    else:
        s_raw, msg = parse_uploaded_csv(APP_DIR / "data" / "monthly-car-sales.csv")
        title = "Sample: monthly car sales"
    if s_raw is None:
        st.error(msg)
        st.stop()
    rule = {"Daily": "D", "Weekly": "W-FRI", "Monthly": "ME"}.get(freq_choice) or infer_rule(s_raw)
    how = "sum" if flow.startswith("A flow") else "last"
    series, prep = preprocess(s_raw, rule, how=how)
    ccy, unit, source = "", "units", "Uploaded file"
    fetched_at = dt.datetime.now(dt.timezone(dt.timedelta(hours=5, minutes=30))).strftime("%d %b %Y, %H:%M IST")
    who = "Your business"
    notes.append(msg)
is_flow = mode != "Live market prices" and how == "sum"

lo, hi, _ = horizon_bounds(rule)
h = int(np.clip(h_raw, lo, hi))
if h != h_raw:
    notes.append(f"Horizon adjusted to {h} (allowed {lo}-{hi} for this frequency).")
if len(series) < 60 + h:
    st.error(f"Only {len(series)} observations after preprocessing; at least {60 + h} are needed. "
             "Use a longer history or a higher frequency.")
    st.stop()
if not chosen:
    st.error("Select at least one model in Advanced model settings.")
    st.stop()
if mode == "Live market prices" and rule == "B":
    seasonal = [m_ for m_ in chosen if m_ in ("Seasonal naive", "Holt-Winters (seasonal)")]
    chosen = [m_ for m_ in chosen if m_ not in seasonal]
    if seasonal:
        notes.append("Seasonal models are skipped for daily prices (there is no meaningful weekday season); "
                     "switch to weekly or monthly frequency to include them.")
if "Naive (random walk)" not in chosen:
    chosen = ["Naive (random walk)"] + chosen  # benchmark is always kept

with st.spinner("Training and back-testing models (first run takes ~15-30 s; results are then cached)…"):
    fc = get_forecast(series, h, rule, tuple(chosen), exog, lstm_epochs)

current = float(series.iloc[-1])
ens, lower, upper = fc["ensemble"], fc["lower"], fc["upper"]
rec = recommend(current, ens, lower, upper, fc["p_up"], exposure, threshold)
period = FREQ_LABEL[rule]
cur_sym = {"INR": "₹", "USD": "US$"}.get(ccy, "")
unit_full = f"{cur_sym} {unit}".strip()

# --------------------------------------------------------------------------
# Header
# --------------------------------------------------------------------------
last_date = series.index[-1]
stale_days = (pd.Timestamp.today().normalize() - last_date).days
st.markdown(f"""
<div class="ps-hero"><h1>{title}</h1>
<p>{h}-{period} forecast · {unit_full} · built for: {who}</p></div>
""", unsafe_allow_html=True)
chips = (f"<span class='ps-chip'>Source: {source}</span>"
         f"<span class='ps-chip'>Fetched: {fetched_at}</span>"
         f"<span class='ps-chip'>Last data point: {last_date:%d %b %Y}</span>"
         f"<span class='ps-chip'>{len(series):,} {period}s of history</span>")
if mode == "Live market prices" and rule == "B" and stale_days > 5:
    chips += f"<span class='ps-chip ps-chip-warn'>Latest data is {stale_days} days old</span>"
st.markdown(chips, unsafe_allow_html=True)

tab_fc, tab_lab, tab_data, tab_plans, tab_how = st.tabs(
    ["📈 Forecast & decision", "🧪 Model lab", "🔍 Data & diagnostics", "💼 Plans & pricing", "ℹ️ How it works"])

# --------------------------------------------------------------------------
# Tab 1: forecast and decision
# --------------------------------------------------------------------------
with tab_fc:
    k1, k2, k3, k4 = st.columns(4)
    k1.metric(f"Latest ({last_date:%d %b %Y})", price_fmt(current))
    k2.metric(f"Forecast in {h} {period}s", price_fmt(ens[-1]), f"{rec['exp_change']:+.2f}%",
              delta_color="inverse" if exposure == "buy" else "normal")
    k3.metric("Chance of a rise" if not is_flow else "Chance demand is higher than now",
              f"{fc['p_up'] * 100:.0f}%")
    k4.metric("80% likely range", f"{price_fmt(lower[-1])} – {price_fmt(upper[-1])}")

    if is_flow:
        tot, tot_hi, tot_lo = float(np.sum(ens)), float(np.sum(upper)), float(np.sum(lower))
        st.markdown(f"""<div class="ps-reco" style="background:{BRAND}">
        <h3>Demand plan: about {tot:,.0f} units over the next {h} {period}s</h3>
        <p>80% of outcomes per period fall in the shaded band. Holding about {tot_hi - tot:,.0f} units of
        safety stock above the plan covers the high case (P90 in every period); planning to the low case
        ({tot_lo:,.0f}) would risk stock-outs.</p></div>""", unsafe_allow_html=True)
    else:
        st.markdown(f"""<div class="ps-reco" style="background:{rec['colour']}">
        <h3>Recommendation: {rec['action']}</h3><p>{rec['why']}</p></div>""", unsafe_allow_html=True)

    show_models = st.toggle("Overlay individual model forecasts", value=False)
    span = {"B": 260, "D": 365, "W-FRI": 156, "ME": 120}[rule]
    hist = series.iloc[-span:]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=hist.index, y=hist.values, name="History", line=dict(color=HIST_C, width=1.6)))
    fx_idx = fc["future_index"]
    fig.add_trace(go.Scatter(x=list(fx_idx) + list(fx_idx[::-1]), y=list(upper) + list(lower[::-1]),
                             fill="toself", fillcolor=BAND_C, line=dict(width=0), mode="lines", name="80% risk band",
                             hoverinfo="skip"))
    if show_models:
        for name, path in fc["forecasts"].items():
            fig.add_trace(go.Scatter(x=fx_idx, y=path, name=name, mode="lines", line=dict(width=1, dash="dot"),
                                     opacity=0.7))
    fig.add_trace(go.Scatter(x=[hist.index[-1]] + list(fx_idx), y=[current] + list(ens),
                             name="PriceSense forecast", mode="lines", line=dict(color=BRAND, width=3)))
    fig.update_layout(template="plotly_white", height=440, margin=dict(l=10, r=10, t=30, b=10),
                      legend=dict(orientation="h", y=1.08), yaxis_title=unit_full, hovermode="x unified")
    st.plotly_chart(fig, width="stretch")

    if is_flow:
        st.subheader("Demand planning summary")
        c = st.columns(4)
        c[0].metric("Expected total demand", f"{np.sum(ens):,.0f}")
        c[1].metric("High case (P90 path)", f"{np.sum(upper):,.0f}")
        c[2].metric("Low case (P10 path)", f"{np.sum(lower):,.0f}")
        c[3].metric("Suggested safety stock", f"{np.sum(upper) - np.sum(ens):,.0f}")
    else:
        st.subheader("Budget impact")
        bi = budget_impact(volume, current, ens, lower, upper, exposure)
        c = st.columns(5)
        for col, (k, v) in zip(c, bi.items()):
            col.metric(k, money(v, ccy) if ccy else f"{v:,.0f}")
        st.caption(f"For {volume:,.0f} {unit.replace('per ', '') if unit.startswith('per ') else 'units'} "
                   f"over the next {h} {period}s. 'Value at risk' is how much worse the bad case is than "
                   "today's price, i.e. what locking in or hedging now would protect.")

    with st.expander("Forecast table and download"):
        tbl = pd.DataFrame({"Date": fx_idx.date, "Forecast": ens, "Low (P10)": lower, "High (P90)": upper})
        for name, path in fc["forecasts"].items():
            tbl[name] = path
        st.dataframe(tbl.round(4), width="stretch", hide_index=True)
        st.download_button("Download forecast (CSV)", tbl.to_csv(index=False).encode(),
                           file_name=f"pricesense_{title.replace(' ', '_')}_{dt.date.today()}.csv",
                           mime="text/csv")

# --------------------------------------------------------------------------
# Tab 2: model lab
# --------------------------------------------------------------------------
with tab_lab:
    st.subheader("Model leaderboard (rolling-origin back-test)")
    st.caption(f"Each model was trained {fc['n_folds']} times, each time on data up to a cut-off, and asked to "
               f"forecast the next {h} {period}s, which it had not seen. Errors are pooled over all "
               f"{fc['n_folds'] * h} out-of-sample points. Ranked by MASE (lower is better; scale-free). "
               "'Skill vs naive' > 0 means the model beats the random-walk benchmark. Direction hit is "
               "blank for flat forecasts, which make no up/down call.")
    lb = fc["leaderboard"].copy()
    lb.insert(0, "Rank", ["★"] + [str(i) for i in range(1, len(lb))])
    show_cols = ["Rank", "Model", "Family", "Module", "MAE", "RMSE", "MAPE %", "MASE",
                 "Direction hit %", "Skill vs naive %"]
    st.dataframe(lb[[c for c in show_cols if c in lb.columns]].round(3), width="stretch",
                 hide_index=True)

    a, b = st.columns([1, 1])
    with a:
        st.markdown("**Ensemble weights** (inverse-MASE, best three models)")
        wdf = pd.DataFrame({"Model": list(fc["weights"]), "Weight": list(fc["weights"].values())})
        fw = go.Figure(go.Bar(x=wdf["Weight"], y=wdf["Model"], orientation="h", marker_color=BRAND,
                              text=[f"{w:.0%}" for w in wdf["Weight"]], textposition="auto"))
        fw.update_layout(template="plotly_white", height=220, margin=dict(l=10, r=10, t=10, b=10),
                         xaxis_tickformat=".0%")
        st.plotly_chart(fw, width="stretch")
        cov = fc["coverage"]
        if cov and cov.get("raw") is not None:
            st.markdown("**Risk-band calibration (conformal)**")
            st.write(f"Raw quantile-GB band covered **{cov['raw']:.0f}%** of back-test actuals "
                     f"(target 80%). PriceSense rescales the band by **×{cov['kappa']:.2f}**, after which "
                     f"coverage on the back-test is **{cov['calibrated']:.0f}%**.")
    with b:
        if fc["importance"] is not None:
            st.markdown("**What drives the price?** (Random Forest feature importance)")
            imp = fc["importance"].iloc[::-1]
            fi = go.Figure(go.Bar(x=imp.values, y=imp.index, orientation="h", marker_color=ACCENT))
            fi.update_layout(template="plotly_white", height=360, margin=dict(l=10, r=10, t=10, b=10))
            st.plotly_chart(fi, width="stretch")

    st.markdown("**Back-test view: how the models would have done**")
    pick = st.multiselect("Models to show", list(fc["fold_preds"]),
                          default=list(fc["weights"])[:2])
    first = fc["backtest_index"][0][0]
    ctx_hist = series[series.index >= first - (fc["backtest_index"][0][-1] - first)]
    fb = go.Figure(go.Scatter(x=ctx_hist.index, y=ctx_hist.values, name="Actual",
                              line=dict(color=HIST_C, width=1.6)))
    for i, idx in enumerate(fc["backtest_index"]):
        fb.add_trace(go.Scatter(x=idx, y=fc["ens_folds"][i], name="Ensemble" if i == 0 else None,
                                showlegend=i == 0, line=dict(color=BRAND, width=2.5)))
        for name in pick:
            fb.add_trace(go.Scatter(x=idx, y=fc["fold_preds"][name][i], name=name if i == 0 else None,
                                    showlegend=i == 0, line=dict(width=1.2, dash="dot")))
        fb.add_vline(x=idx[0], line_dash="dash", line_color="#aaa")
    fb.update_layout(template="plotly_white", height=380, margin=dict(l=10, r=10, t=10, b=10),
                     legend=dict(orientation="h", y=1.1), yaxis_title=unit_full)
    st.plotly_chart(fb, width="stretch")

    with st.expander("Technical details"):
        spec = fc["arima_spec"]
        if spec:
            order, sorder, trend = spec
            st.write(f"Auto ARIMA chose order {order}" + (f" × seasonal {sorder}" if sorder[3] else "") +
                     f" (trend='{trend}') by AIC.")
        st.write(f"Log transform: {'yes' if fc['log_transform'] else 'no'} · Seasonal period m = {fc['season']} · "
                 f"Lags used by ML models: {fc['lags']} · Drivers: {', '.join(fc['exog_names']) or 'none'} · "
                 f"Total compute: {fc['runtime']:.1f}s")
        st.dataframe(pd.DataFrame({"Model": list(fc["timings"]),
                                   "Back-test time (s)": np.round(list(fc["timings"].values()), 2)}),
                     hide_index=True, width="stretch")
        if fc["failures"]:
            st.warning("Skipped models: " + "; ".join(f"{k}: {v}" for k, v in fc["failures"].items()))

# --------------------------------------------------------------------------
# Tab 3: data & diagnostics
# --------------------------------------------------------------------------
with tab_data:
    c1, c2 = st.columns([1, 2])
    with c1:
        st.markdown("**Preprocessing log**")
        st.dataframe(pd.DataFrame({"Step": list(prep), "Value": [str(v) for v in prep.values()]}),
                     hide_index=True, width="stretch")
        if notes:
            st.caption(" · ".join(n for n in notes if n))
    with c2:
        y = series
        r = np.log(y).diff() if (y > 0).all() else y.diff()
        ann = {"B": 252, "D": 365, "W-FRI": 52, "ME": 12}[rule]
        vol = r.rolling({"B": 20, "D": 30, "W-FRI": 8, "ME": 6}[rule]).std() * np.sqrt(ann) * 100
        fd = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.06,
                           subplot_titles=("Level", "Rolling annualised volatility (%)"))
        fd.add_trace(go.Scatter(x=y.index, y=y.values, line=dict(color=BRAND), name="Level"), 1, 1)
        fd.add_trace(go.Scatter(x=vol.index, y=vol.values, line=dict(color=ACCENT), name="Volatility"), 2, 1)
        fd.update_layout(template="plotly_white", height=420, showlegend=False,
                         margin=dict(l=10, r=10, t=30, b=10))
        st.plotly_chart(fd, width="stretch")

    from statsmodels.tsa.stattools import acf, adfuller, pacf

    st.markdown("**Stationarity check (Augmented Dickey-Fuller)**")
    rows = []
    for lab, s_ in (("Level", y), ("First difference / return", r.dropna())):
        try:
            stat, p, *_ = adfuller(s_.values, autolag="AIC")
            rows.append({"Series": lab, "ADF statistic": round(stat, 3), "p-value": round(p, 4),
                         "Verdict": "Stationary" if p < 0.05 else "Non-stationary (has a unit root)"})
        except Exception:
            pass
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.caption("Prices are usually non-stationary in level but stationary in returns. This is why the ARIMA "
               "models difference the data (d = 1) and the ML models learn period-on-period changes.")

    m = SEASON_LENGTH[rule]
    rr = r.dropna().values
    nl = min(40, len(rr) // 4)
    ac, pc = acf(rr, nlags=nl), pacf(rr, nlags=nl)
    conf = 1.96 / np.sqrt(len(rr))
    fa = make_subplots(rows=1, cols=2, subplot_titles=("ACF of changes", "PACF of changes"))
    for j, vals in enumerate((ac, pc), start=1):
        fa.add_trace(go.Bar(x=list(range(1, nl + 1)), y=vals[1:], marker_color=BRAND), 1, j)
        for sgn in (1, -1):
            fa.add_hline(y=sgn * conf, line_dash="dash", line_color=ACCENT, row=1, col=j)
    fa.update_layout(template="plotly_white", height=300, showlegend=False, margin=dict(l=10, r=10, t=30, b=10))
    st.plotly_chart(fa, width="stretch")

    if m > 1 and len(y) >= 2 * m + 10:
        from statsmodels.tsa.seasonal import STL

        st.markdown(f"**STL decomposition** (seasonal period = {m} {period}s)")
        stl = STL(np.log(y) if (y > 0).all() else y, period=m, robust=True).fit()
        fs = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.05,
                           subplot_titles=("Trend", "Seasonal", "Remainder"))
        for i, comp in enumerate((stl.trend, stl.seasonal, stl.resid), start=1):
            fs.add_trace(go.Scatter(x=y.index, y=comp, line=dict(color=BRAND, width=1.2)), i, 1)
        fs.update_layout(template="plotly_white", height=460, showlegend=False,
                         margin=dict(l=10, r=10, t=30, b=10))
        st.plotly_chart(fs, width="stretch")
        strength = max(0.0, 1 - np.var(stl.resid) / np.var(stl.seasonal + stl.resid))
        st.caption(f"Seasonal strength F_s = {strength:.2f} (0 = none, 1 = very strong). "
                   "Financial prices typically show weak seasonality, while sales data shows strong seasonality.")

    st.download_button("Download cleaned data (CSV)", series.rename("value").to_csv().encode(),
                       file_name="pricesense_clean_data.csv", mime="text/csv")

# --------------------------------------------------------------------------
# Tab 4: plans & pricing
# --------------------------------------------------------------------------
with tab_plans:
    st.subheader("Plans for every size of business")
    plans = [
        ("Starter", "₹0", "forever", ["3 assets, weekly forecasts", "Buy / wait signal", "Community support"]),
        ("Pro", "₹1,499", "per month", ["All 16 markets + any NSE/BSE stock", "Daily forecasts and risk bands",
                                        "Budget-impact calculator", "Upload your own sales data",
                                        "Email & WhatsApp price alerts (coming soon)"]),
        ("Business", "₹7,999", "per month", ["Everything in Pro, 10 users", "API access & ERP/Tally export (coming soon)",
                                             "Custom drivers and models", "Monthly procurement review call"]),
    ]
    cols = st.columns(3)
    for col, (name, price, per, feats) in zip(cols, plans):
        items = "".join(f"<li>{f}</li>" for f in feats)
        border = f"border:2px solid {BRAND};" if name == "Pro" else ""
        col.markdown(f"""<div class="ps-card" style="{border}"><h4>{name}</h4>
        <div class="ps-price">{price}</div><div class="ps-small">{per}</div><ul>{items}</ul></div>""",
                     unsafe_allow_html=True)
    st.markdown("&nbsp;")
    st.subheader("Why customers pay: a worked ROI example")
    st.markdown("""
A Ludhiana auto-component maker buys **₹6 Cr of aluminium a year**. Buying in tranches when PriceSense
signals *wait*, and locking in when it signals *buy now*, needs to save just **0.5% (₹3 L)** to repay the
Pro plan (₹18,000 a year) **16 times over**. The same logic works for:

* **Importers and exporters** timing USD/INR conversions and forward covers
* **Textile MSMEs** (cotton), **food processors** (sugar, edible oil), **jewellers** (gold, silver)
* **Exporters facing the EU CBAM**, who track carbon-allowance prices
* **Retailers and D2C brands**, who upload their own sales history for demand forecasts
""")
    st.info("Go-to-market: free plan for MSME clusters through industry associations (FISME, CII MSME), "
            "with partner distribution through CA firms and banks' trade-finance desks.")

# --------------------------------------------------------------------------
# Tab 5: how it works
# --------------------------------------------------------------------------
with tab_how:
    st.subheader("How PriceSense forecasts")
    st.markdown(f"""
**1. Live data.** Daily closing prices come from Yahoo Finance via `yfinance`, with a direct-API backup
and FRED/EIA open-data mirrors as fallback. Data is cached for 30 minutes.

**2. Preprocessing.** Bad ticks are repaired with a robust (median/MAD) spike filter, the series is
regularised to business-day, weekly or monthly frequency, holiday gaps are forward-filled, and prices
are optionally converted to ₹ with the same day's USD/INR rate.

**3. Thirteen competing models** across all four course modules:

| Module | Models |
|---|---|
| Statistical & state-space | Naive, Seasonal naive, Drift, Moving average, SES, Holt (damped), Holt-Winters, auto ARIMA / SARIMA |
| Machine learning | Ridge AR regression, Random Forest, Gradient Boosting (multivariate, using driver lags) |
| Deep learning | MLP neural network, LSTM (hand-written in NumPy) |

**4. Honest evaluation.** A rolling-origin back-test with {fc['n_folds']} out-of-sample windows. Models
are scored on MAE, RMSE, MAPE, MASE, direction hit-rate and skill versus the naive benchmark.

**5. Ensemble.** The three best models are combined with inverse-MASE weights. This follows the M4/M5
competition finding that combinations beat single models.

**6. Risk band.** Quantile Gradient Boosting (pinball loss) predicts the 10th to 90th percentile of the
k-step change directly. It is then *conformally calibrated* on the back-test so that the 80% band really
covers about 80% of outcomes. The same quantiles give the *probability of a rise*.

**7. Decision layer.** The expected move, the adverse-move probability and your exposure (buyer or
seller) are turned into **Buy now / Wait / Stagger**, with a ₹ budget-impact estimate.
""")
    st.caption("PriceSense is a course project for Predictive Analytics for Business Forecasting (PABF), "
               "IIM Shillong. Forecasts are probabilistic decision support, not financial advice.")
