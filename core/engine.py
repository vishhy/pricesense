"""
PriceSense - forecasting engine: backtesting, model selection, ensemble,
risk band and the buy / wait decision layer.
"""
from __future__ import annotations

import time
import warnings

import numpy as np
import pandas as pd

from .data import SEASON_LENGTH
from .models import MODELS, conformal_scale, fit_ml, make_transform, quantile_band


# --------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------
def metrics(actual: np.ndarray, pred: np.ndarray, last_obs: np.ndarray, scale: float) -> dict:
    """Accuracy metrics pooled over all backtest points.

    last_obs: the last training value for each point (for direction hit-rate).
    scale   : in-sample MAE of the one-step naive forecast (for MASE).
    """
    err = actual - pred
    with np.errstate(divide="ignore", invalid="ignore"):
        ape = np.abs(err) / np.abs(actual)
    ape = ape[np.isfinite(ape)]
    tol = 1e-9 * np.abs(last_obs)
    da, dp = actual - last_obs, pred - last_obs
    move_a = np.where(np.abs(da) <= tol, 0, np.sign(da))
    move_p = np.where(np.abs(dp) <= tol, 0, np.sign(dp))
    mask = (move_a != 0) & (move_p != 0)  # flat forecasts make no directional call
    return {
        "MAE": float(np.mean(np.abs(err))),
        "RMSE": float(np.sqrt(np.mean(err ** 2))),
        "MAPE %": float(np.mean(ape) * 100) if len(ape) else np.nan,
        "MASE": float(np.mean(np.abs(err)) / scale) if scale > 0 else np.nan,
        "Direction hit %": float(np.mean(move_a[mask] == move_p[mask]) * 100) if mask.any() else np.nan,
    }


# --------------------------------------------------------------------------
# Engine
# --------------------------------------------------------------------------
def _exog_matrix(series: pd.Series, exog: pd.DataFrame | None):
    if exog is None or exog.empty:
        return None, []
    ex = exog.reindex(series.index.union(exog.index)).sort_index().ffill().reindex(series.index).bfill()
    ex = ex.dropna(axis=1, how="any")
    if ex.empty:
        return None, []
    cols = []
    for c in ex.columns:
        v = ex[c].values.astype(float)
        cols.append(np.diff(np.log(v), prepend=np.log(v[0])) if np.all(v > 0)
                    else np.diff(v, prepend=v[0]))
    return np.column_stack(cols), list(ex.columns)


def run_forecast(*args, **kwargs) -> dict:
    """Public entry point; silences optimiser warnings from statsmodels/sklearn."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return _run_forecast(*args, **kwargs)


def _run_forecast(series: pd.Series, h: int, rule: str, model_names: list[str] | None = None,
                  exog: pd.DataFrame | None = None, n_folds: int = 3, seed: int = 42,
                  lstm_epochs: int = 30) -> dict:
    """Backtest every model with rolling-origin evaluation, build an
    inverse-MASE weighted ensemble of the best three, and forecast h periods."""
    t0 = time.time()
    model_names = model_names or list(MODELS)
    y = series.values.astype(float)
    n = len(y)
    tr = make_transform(y)
    z = tr.fwd(y)
    m = SEASON_LENGTH.get(rule, 1)
    exog_d, exog_names = _exog_matrix(series, exog)
    L = {"B": 10, "D": 14, "W-FRI": 8, "ME": 6}.get(rule, 8)
    base_ctx = dict(m=m, L=L, seed=seed, ma_window={"B": 20, "D": 28, "W-FRI": 8, "ME": 6}.get(rule, 8),
                    lstm_epochs=lstm_epochs, exog_names=exog_names)

    # Rolling-origin backtest windows (non-overlapping, each h long)
    min_train = max(3 * m if m < 30 else 2 * m, 60)
    while n_folds > 1 and n - n_folds * h < min_train:
        n_folds -= 1
    if n - n_folds * h < min_train:
        raise ValueError(f"Need at least {min_train + h} observations; got {n}.")
    origins = [n - (n_folds - i) * h for i in range(n_folds)]

    # Naive in-sample scale for MASE (on the first training window)
    scale = float(np.mean(np.abs(np.diff(y[:origins[0]]))))

    fold_preds: dict[str, list[np.ndarray]] = {}
    failures: dict[str, str] = {}
    timings: dict[str, float] = {}
    arima_spec = None
    for name in model_names:
        fn = MODELS[name]["fn"]
        ctx = dict(base_ctx)
        preds = []
        ts = time.time()
        try:
            for o in origins:
                ctx["exog_d"] = None if exog_d is None else exog_d[:o]
                f = fn(z[:o], h, ctx)
                if not np.all(np.isfinite(f)):
                    raise ValueError("non-finite forecast")
                preds.append(tr.inv(f))
            fold_preds[name] = preds
            if name.startswith("Auto ARIMA"):
                arima_spec = ctx.get("arima_spec")
        except Exception as e:
            failures[name] = f"{type(e).__name__}: {e}"[:120]
        timings[name] = time.time() - ts

    actual = np.concatenate([y[o:o + h] for o in origins])
    last_obs = np.concatenate([np.repeat(y[o - 1], h) for o in origins])
    rows = []
    for name, preds in fold_preds.items():
        met = metrics(actual, np.concatenate(preds), last_obs, scale)
        met.update(Model=name, Family=MODELS[name]["family"], Module=MODELS[name]["module"])
        rows.append(met)
    lb = pd.DataFrame(rows)
    naive_rmse = lb.loc[lb["Model"] == "Naive (random walk)", "RMSE"]
    if len(naive_rmse):
        lb["Skill vs naive %"] = (1 - lb["RMSE"] / float(naive_rmse.iloc[0])) * 100
    lb = lb.sort_values(["MASE", "RMSE"]).reset_index(drop=True)

    # Ensemble: top-3 by MASE, weights proportional to 1 / MASE
    top = lb.head(3)
    w = 1.0 / top["MASE"].clip(lower=1e-6).values
    w = w / w.sum()
    weights = dict(zip(top["Model"], w))
    ens_folds = [sum(weights[k] * fold_preds[k][i] for k in weights) for i in range(len(origins))]
    met = metrics(actual, np.concatenate(ens_folds), last_obs, scale)
    met.update(Model="ENSEMBLE (top-3 weighted)", Family="Ensemble", Module="Novel")
    if len(naive_rmse):
        met["Skill vs naive %"] = (1 - met["RMSE"] / float(naive_rmse.iloc[0])) * 100
    lb = pd.concat([pd.DataFrame([met]), lb], ignore_index=True)

    # Final fit on all data
    ctx = dict(base_ctx, exog_d=exog_d, arima_spec=arima_spec)
    future: dict[str, np.ndarray] = {}
    for name in fold_preds:
        try:
            future[name] = tr.inv(MODELS[name]["fn"](z, h, dict(ctx)))
        except Exception as e:
            failures[name] = f"final fit failed: {type(e).__name__}"
    weights = {k: v for k, v in weights.items() if k in future}
    tot = sum(weights.values())
    weights = {k: v / tot for k, v in weights.items()}
    ens = sum(weights[k] * future[k] for k in weights)

    # Risk band: quantile gradient boosting, calibrated on the backtest folds
    ctx_q = dict(ctx)
    raw_cov, centres, los, ups, acts = [], [], [], [], []
    for i, o in enumerate(origins):
        try:
            cctx = dict(ctx, exog_d=None if exog_d is None else exog_d[:o])
            lo_o, up_o, _ = quantile_band(z[:o], h, cctx)
            c = tr.fwd(ens_folds[i])
            a = z[o:o + h]
            centres.append(c); los.append(lo_o); ups.append(up_o); acts.append(a)
            raw_cov.append(np.mean((a >= c + lo_o) & (a <= c + up_o)))
        except Exception:
            pass
    kappa = conformal_scale(centres, los, ups, acts) if centres else 1.0
    cal_cov = (float(np.mean(np.concatenate([(a >= c + kappa * lo) & (a <= c + kappa * up)
                                              for c, lo, up, a in zip(centres, los, ups, acts)]))) * 100
               if centres else None)
    ens_z = tr.fwd(ens)
    lo_off, up_off, hq = quantile_band(z, h, ctx_q)
    lower, upper = tr.inv(ens_z + kappa * lo_off), tr.inv(ens_z + kappa * up_off)
    centre_move = ens_z[-1] - z[-1]
    qs = np.array(sorted(hq))
    offs = np.array([hq[q] for q in qs]) * kappa + centre_move
    p_down = float(np.interp(0.0, offs, qs, left=0.02, right=0.98))
    p_up = float(np.clip(1 - p_down, 0.02, 0.98))
    coverage = {"raw": float(np.mean(raw_cov) * 100) if raw_cov else None,
                "calibrated": cal_cov, "kappa": kappa}

    # Driver importance from a Random Forest fitted on all data
    importance = None
    try:
        rf, cols = fit_ml("Random Forest", z, ctx)
        importance = (pd.Series(rf.feature_importances_, index=[_pretty(c) for c in cols])
                      .sort_values(ascending=False).head(12))
    except Exception:
        pass

    freq = {"B": "B", "D": "D", "W-FRI": "W-FRI", "ME": "ME"}[rule]
    fut_idx = pd.date_range(series.index[-1], periods=h + 1, freq=freq)[1:]
    return dict(
        history=series, future_index=fut_idx, forecasts=future, ensemble=ens,
        lower=lower, upper=upper, p_up=p_up, horizon_quantiles=hq, leaderboard=lb,
        weights=weights, origins=[series.index[o] for o in origins],
        fold_preds={k: v for k, v in fold_preds.items()}, ens_folds=ens_folds,
        backtest_index=[series.index[o:o + h] for o in origins],
        failures=failures, timings=timings, coverage=coverage, importance=importance,
        arima_spec=arima_spec, log_transform=tr.use_log, n_folds=len(origins),
        season=m, lags=L, exog_names=exog_names, runtime=time.time() - t0,
    )


def _pretty(col: str) -> str:
    if col.startswith("lag"):
        k = int(col[3:])
        return "Latest change" if k == 1 else f"Change {k - 1} period(s) earlier"
    if col.startswith("slag"):
        return "Same period last season"
    if "|lag" in col:
        name, k = col.split("|lag")
        return f"Driver {name}: change, lag {k}"
    return {"rm5": "5-period avg change (momentum)", "rm20": "20-period avg change (trend)",
            "rs20": "20-period volatility", "dev20": "Gap from 20-period mean (mean reversion)"}.get(col, col)


# --------------------------------------------------------------------------
# Decision layer
# --------------------------------------------------------------------------
def recommend(current: float, ens: np.ndarray, lower: np.ndarray, upper: np.ndarray,
              p_up: float, exposure: str = "buy", threshold_pct: float = 1.0) -> dict:
    """Turn the forecast into an action for a buyer (cost exposure) or a
    seller (revenue exposure)."""
    exp_chg = (ens[-1] / current - 1) * 100
    buyer = exposure == "buy"
    p_adverse = p_up if buyer else 1 - p_up
    adverse_move = exp_chg if buyer else -exp_chg
    if p_adverse >= 0.6 and adverse_move >= threshold_pct:
        action, colour = ("BUY / LOCK IN NOW", "#c0392b") if buyer else ("SELL / HEDGE NOW", "#c0392b")
        why = (f"The model expects about {abs(exp_chg):.1f}% {'rise' if buyer else 'fall'} and gives a "
               f"{p_adverse * 100:.0f}% chance of an adverse move. Acting now locks in today's level.")
    elif p_adverse <= 0.4 and -adverse_move >= threshold_pct:
        action, colour = ("WAIT / BUY LATER", "#1e8449") if buyer else ("HOLD / SELL LATER", "#1e8449")
        why = (f"Prices are expected to move {abs(exp_chg):.1f}% in your favour, with only a "
               f"{p_adverse * 100:.0f}% chance of an adverse move. Deferring is likely to pay off.")
    else:
        action, colour = "STAGGER (SPLIT ORDERS)", "#b9770e"
        why = (f"The expected move ({exp_chg:+.1f}%) is small or uncertain (adverse-move chance "
               f"{p_adverse * 100:.0f}%). Split the requirement into equal tranches across the horizon "
               "to average out price risk.")
    return dict(action=action, colour=colour, why=why, exp_change=exp_chg, p_adverse=p_adverse)


def budget_impact(volume: float, current: float, ens: np.ndarray, lower: np.ndarray,
                  upper: np.ndarray, exposure: str = "buy") -> dict:
    """Rupee/dollar impact of the forecast on a stated volume."""
    now = volume * current
    exp_ = volume * ens[-1]
    hi, lo = volume * upper[-1], volume * lower[-1]
    if exposure == "buy":
        return {"Value at today's price": now, "Expected value at horizon": exp_,
                "Bad case (P90 price)": hi, "Good case (P10 price)": lo,
                "Value at risk vs today": hi - now}
    return {"Value at today's price": now, "Expected value at horizon": exp_,
            "Bad case (P10 price)": lo, "Good case (P90 price)": hi,
            "Value at risk vs today": now - lo}
