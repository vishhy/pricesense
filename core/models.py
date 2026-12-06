"""
PriceSense - forecasting model zoo.

All models work on a transformed series z (natural log when every value is
positive, otherwise the raw values) and return h-step-ahead forecasts of z.

Families (mapped to the PABF course modules)
-------------------------------------------
Module 2 - statistical / state-space : Naive, Seasonal naive, Drift, Moving
           average, SES, Holt (damped), Holt-Winters, auto ARIMA / SARIMA
Module 3 - machine learning           : Linear AR regression (Ridge), Random
           Forest, Gradient Boosting - recursive, multivariate (exogenous
           driver lags), trained on period-on-period changes
Module 4 - deep learning              : MLP neural network, LSTM (written from
           scratch in NumPy so the app deploys without PyTorch/TensorFlow)
Novel    - inverse-error weighted ensemble + Quantile Gradient Boosting risk
           bands (inspired by quantile-regression neural networks)
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import (GradientBoostingRegressor, HistGradientBoostingRegressor,
                              RandomForestRegressor)
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")


# --------------------------------------------------------------------------
# Transform
# --------------------------------------------------------------------------
@dataclass
class Transform:
    use_log: bool

    def fwd(self, y):
        return np.log(y) if self.use_log else np.asarray(y, dtype=float)

    def inv(self, z):
        return np.exp(z) if self.use_log else np.asarray(z, dtype=float)


def make_transform(y: np.ndarray) -> Transform:
    return Transform(bool(np.all(np.asarray(y) > 0)))


# --------------------------------------------------------------------------
# Module 2: statistical models
# --------------------------------------------------------------------------
def naive(z, h, ctx):
    return np.repeat(z[-1], h)


def seasonal_naive(z, h, ctx):
    m = ctx["m"]
    if m < 2 or len(z) < m:
        return naive(z, h, ctx)
    n = len(z)
    return np.array([z[n - m + (i % m)] for i in range(h)])


def drift(z, h, ctx):
    slope = (z[-1] - z[0]) / max(len(z) - 1, 1)
    return z[-1] + slope * np.arange(1, h + 1)


def moving_average(z, h, ctx):
    k = ctx.get("ma_window", 20)
    return np.repeat(np.mean(z[-k:]), h)


def ses(z, h, ctx):
    from statsmodels.tsa.holtwinters import SimpleExpSmoothing

    fit = SimpleExpSmoothing(z, initialization_method="estimated").fit()
    return np.asarray(fit.forecast(h))


def holt_damped(z, h, ctx):
    from statsmodels.tsa.holtwinters import ExponentialSmoothing

    fit = ExponentialSmoothing(z, trend="add", damped_trend=True,
                               initialization_method="estimated").fit()
    return np.asarray(fit.forecast(h))


def holt_winters(z, h, ctx):
    from statsmodels.tsa.holtwinters import ExponentialSmoothing

    m = ctx["m"]
    if m < 2 or len(z) < 2 * m + 10:
        raise ValueError("not enough history for seasonal model")
    fit = ExponentialSmoothing(z, trend="add", damped_trend=True, seasonal="add",
                               seasonal_periods=m, initialization_method="estimated").fit()
    return np.asarray(fit.forecast(h))


def _arima_candidates(m, n):
    cands = [((p, 1, q), (0, 0, 0, 0), "n") for p, q in
             [(0, 0), (1, 0), (0, 1), (1, 1), (2, 1), (1, 2), (2, 2)]]
    cands.append(((1, 1, 1), (0, 0, 0, 0), "t"))
    if m in (4, 7, 12) and n >= 3 * m + 10:  # seasonal "airline" model for BYOD data
        cands.append(((0, 1, 1), (0, 1, 1, m), "n"))
    return cands


def auto_arima(z, h, ctx):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # optimiser convergence chatter
        return _auto_arima(z, h, ctx)


def _auto_arima(z, h, ctx):
    from statsmodels.tsa.statespace.sarimax import SARIMAX

    spec = ctx.get("arima_spec")
    if spec is None:  # choose once (on the first training window) by AIC
        best, best_aic = None, np.inf
        for order, sorder, trend in _arima_candidates(ctx["m"], len(z)):
            try:
                res = SARIMAX(z, order=order, seasonal_order=sorder, trend=trend).fit(disp=False)
                if res.aic < best_aic:
                    best, best_aic = (order, sorder, trend), res.aic
            except Exception:
                continue
        if best is None:
            raise ValueError("no ARIMA candidate converged")
        spec = best
        ctx["arima_spec"] = spec
    order, sorder, trend = spec
    res = SARIMAX(z, order=order, seasonal_order=sorder, trend=trend).fit(disp=False)
    return np.asarray(res.forecast(h))


# --------------------------------------------------------------------------
# Module 3: machine learning on changes, with exogenous drivers
# --------------------------------------------------------------------------
def feature_frame(z: np.ndarray, exog_d: np.ndarray | None, L: int, m: int,
                  exog_names: list[str] | None = None):
    """Build the supervised-learning table.

    Row t holds information available at time t; target is the change
    z[t+1] - z[t]. Returns (X, target, cumulative-level helper series).
    """
    d = np.diff(z)
    df = pd.DataFrame({"d": d})
    for k in range(L):
        df[f"lag{k + 1}"] = df["d"].shift(k)
    if m > L:
        df[f"slag{m}"] = df["d"].shift(m - 1)  # same period last season
    df["rm5"] = df["d"].rolling(5).mean()
    df["rm20"] = df["d"].rolling(20).mean()
    df["rs20"] = df["d"].rolling(20).std()
    lvl = pd.Series(z[1:])
    df["dev20"] = lvl - lvl.rolling(20).mean()  # distance from 20-period mean
    if exog_d is not None and exog_d.shape[1]:
        names = exog_names or [f"x{j}" for j in range(exog_d.shape[1])]
        for j in range(exog_d.shape[1]):
            col = pd.Series(exog_d[1:, j])
            for k in range(3):
                df[f"{names[j]}|lag{k + 1}"] = col.shift(k)
    df["target"] = df["d"].shift(-1)
    X = df.drop(columns=["d", "target"])
    return X, df["target"], lvl


def _lookback(L, m):
    return max(L, m, 20) + 30


def _make_ml(name: str, seed: int):
    if name == "Linear AR regression":
        return make_pipeline(StandardScaler(), Ridge(alpha=1.0))
    if name == "Random Forest":
        return RandomForestRegressor(n_estimators=150, min_samples_leaf=5, max_features=0.5,
                                     n_jobs=-1, random_state=seed)
    if name == "Gradient Boosting":
        return GradientBoostingRegressor(n_estimators=200, max_depth=3, learning_rate=0.05,
                                         subsample=0.8, random_state=seed)
    if name == "MLP neural network":
        mlp = MLPRegressor(hidden_layer_sizes=(32, 16), alpha=1e-3, learning_rate_init=1e-3,
                           max_iter=500, early_stopping=True, n_iter_no_change=20,
                           random_state=seed)
        return TransformedTargetRegressor(regressor=make_pipeline(StandardScaler(), mlp),
                                          transformer=StandardScaler())
    raise KeyError(name)


def fit_ml(name, z, ctx):
    X, y, _ = feature_frame(z, ctx.get("exog_d"), ctx["L"], ctx["m"], ctx.get("exog_names"))
    ok = X.notna().all(axis=1) & y.notna()
    model = _make_ml(name, ctx.get("seed", 42))
    model.fit(X[ok].values, y[ok].values)
    if hasattr(model, "n_jobs"):
        model.n_jobs = 1  # parallel predict on single rows is slower than serial
    return model, list(X.columns)


def recursive_forecast(model, z, h, ctx):
    """Roll the one-step model forward; future driver changes are set to 0
    (random-walk assumption for the drivers)."""
    L, m = ctx["L"], ctx["m"]
    lb = _lookback(L, m)
    zs = list(z[-lb:])
    ex = ctx.get("exog_d")
    ex_tail = None if ex is None else [row for row in ex[-lb:]]
    out = []
    for _ in range(h):
        arr = np.array(zs)
        exa = None if ex_tail is None else np.array(ex_tail)
        X, _, _ = feature_frame(arr, exa, L, m, ctx.get("exog_names"))
        step = float(model.predict(X.values[-1:])[0])
        zs.append(zs[-1] + step)
        out.append(zs[-1])
        if ex_tail is not None:
            ex_tail.append(np.zeros(ex.shape[1]))
    return np.array(out)


def _ml_wrapper(name):
    def fn(z, h, ctx):
        model, _ = fit_ml(name, z, ctx)
        return recursive_forecast(model, z, h, ctx)
    fn.__name__ = name
    return fn


# --------------------------------------------------------------------------
# Module 4: LSTM written from scratch in NumPy
# --------------------------------------------------------------------------
def _sig(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))


class NumpyLSTM:
    """Single-layer many-to-one LSTM + linear head, trained with Adam on MSE.

    Gates are stacked as [input, forget, output, candidate]. Backpropagation
    through time is implemented by hand (see tests/test_engine.py for the
    numerical gradient check).
    """

    def __init__(self, n_in: int = 1, n_hidden: int = 24, seed: int = 42):
        rng = np.random.default_rng(seed)
        k = 1.0 / np.sqrt(n_hidden)
        self.n_in, self.H = n_in, n_hidden
        self.params = {
            "W": rng.uniform(-k, k, (n_in + n_hidden, 4 * n_hidden)),
            "b": np.zeros(4 * n_hidden),
            "Wy": rng.uniform(-k, k, (n_hidden, 1)),
            "by": np.zeros(1),
        }
        self.params["b"][n_hidden:2 * n_hidden] = 1.0  # forget-gate bias trick

    def forward(self, X):
        P, H = self.params, self.H
        B, T, _ = X.shape
        h, c = np.zeros((B, H)), np.zeros((B, H))
        cache = []
        for t in range(T):
            zt = np.concatenate([X[:, t, :], h], axis=1)
            a = zt @ P["W"] + P["b"]
            i, f, o = _sig(a[:, :H]), _sig(a[:, H:2 * H]), _sig(a[:, 2 * H:3 * H])
            g = np.tanh(a[:, 3 * H:])
            c_new = f * c + i * g
            h = o * np.tanh(c_new)
            cache.append((zt, i, f, o, g, c, c_new))
            c = c_new
        yhat = (h @ P["Wy"] + P["by"])[:, 0]
        return yhat, (cache, h)

    def backward(self, dy, state):
        P, H, n_in = self.params, self.H, self.n_in
        cache, hT = state
        grads = {k: np.zeros_like(v) for k, v in P.items()}
        grads["Wy"] = hT.T @ dy[:, None]
        grads["by"] = np.array([dy.sum()])
        dh = dy[:, None] @ P["Wy"].T
        dc = np.zeros_like(dh)
        for zt, i, f, o, g, c_prev, c in reversed(cache):
            tc = np.tanh(c)
            do = dh * tc
            dc = dc + dh * o * (1 - tc ** 2)
            di, dg, df = dc * g, dc * i, dc * c_prev
            da = np.concatenate([di * i * (1 - i), df * f * (1 - f),
                                 do * o * (1 - o), dg * (1 - g ** 2)], axis=1)
            grads["W"] += zt.T @ da
            grads["b"] += da.sum(axis=0)
            dz = da @ P["W"].T
            dh = dz[:, n_in:]
            dc = dc * f
        return grads

    def fit(self, X, y, epochs=40, batch=64, lr=5e-3, val_frac=0.15, patience=6, seed=42):
        rng = np.random.default_rng(seed)
        n_val = max(int(len(X) * val_frac), 1)
        Xtr, ytr, Xva, yva = X[:-n_val], y[:-n_val], X[-n_val:], y[-n_val:]
        m = {k: np.zeros_like(v) for k, v in self.params.items()}
        v = {k: np.zeros_like(v) for k, v in self.params.items()}
        best, best_params, wait, step = np.inf, None, 0, 0
        self.history = []
        for _ in range(epochs):
            idx = rng.permutation(len(Xtr))
            for s in range(0, len(idx), batch):
                bi = idx[s:s + batch]
                yhat, st = self.forward(Xtr[bi])
                grads = self.backward(2 * (yhat - ytr[bi]) / len(bi), st)
                norm = np.sqrt(sum((g ** 2).sum() for g in grads.values()))
                scale = min(1.0, 5.0 / (norm + 1e-12))  # gradient clipping
                step += 1
                for k in self.params:
                    g = grads[k] * scale
                    m[k] = 0.9 * m[k] + 0.1 * g
                    v[k] = 0.999 * v[k] + 0.001 * g ** 2
                    mh, vh = m[k] / (1 - 0.9 ** step), v[k] / (1 - 0.999 ** step)
                    self.params[k] -= lr * mh / (np.sqrt(vh) + 1e-8)
            val = float(np.mean((self.forward(Xva)[0] - yva) ** 2))
            self.history.append(val)
            if val < best - 1e-6:
                best, wait = val, 0
                best_params = {k: p.copy() for k, p in self.params.items()}
            else:
                wait += 1
                if wait >= patience:
                    break
        if best_params is not None:
            self.params = best_params
        return self

    def predict(self, X):
        return self.forward(X)[0]


def lstm_forecast(z, h, ctx):
    W = ctx.get("lstm_window", 20)
    d = np.diff(z)
    if len(d) < W + 50:
        raise ValueError("not enough history for LSTM")
    d = d[-1500:]  # cap training length for app responsiveness
    mu, sd = d.mean(), d.std() or 1.0
    s = (d - mu) / sd
    Xs = np.lib.stride_tricks.sliding_window_view(s[:-1], W)[..., None]
    ys = s[W:]
    net = NumpyLSTM(1, ctx.get("lstm_hidden", 24), seed=ctx.get("seed", 42))
    net.fit(Xs, ys, epochs=ctx.get("lstm_epochs", 30), seed=ctx.get("seed", 42))
    window = list(s[-W:])
    level, out = z[-1], []
    for _ in range(h):
        nxt = float(net.predict(np.array(window)[None, :, None])[0])
        window = window[1:] + [nxt]
        level = level + (nxt * sd + mu)
        out.append(level)
    return np.array(out)


# --------------------------------------------------------------------------
# Novel: quantile gradient boosting risk band
# --------------------------------------------------------------------------
BAND_Q = (0.1, 0.5, 0.9)
HORIZON_Q = (0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95)


def quantile_band(z, h, ctx, center=None):
    """Direct multi-horizon quantile regression for the k-step change.

    Fits histogram Gradient Boosting with pinball (quantile) loss at the
    half-horizon and full horizon, then interpolates in square-root-of-time
    space (zero width today, monotonically widening). The band is re-centred
    on the ensemble path so the point forecast and the risk band agree.
    Returns (lower_offset, upper_offset, horizon_quantiles) in z-space, where
    offsets are relative to the centre path (lower <= 0 <= upper).
    """
    X, _, lvl = feature_frame(z, ctx.get("exog_d"), ctx["L"], ctx["m"], ctx.get("exog_names"))
    ok_x = X.notna().all(axis=1)
    x_now = X.values[-1:]
    cps = sorted({max(1, h // 2), h})
    lo, hi, horizon_q = [], [], None
    for k in cps:
        target = lvl.shift(-k) - lvl
        ok = ok_x & target.notna()
        levels = HORIZON_Q if k == h else BAND_Q
        preds = {}
        for q in levels:
            gb = HistGradientBoostingRegressor(loss="quantile", quantile=q, max_iter=150,
                                               max_depth=3, learning_rate=0.05,
                                               min_samples_leaf=20, random_state=ctx.get("seed", 42))
            gb.fit(X[ok].values, target[ok].values)
            preds[q] = float(gb.predict(x_now)[0])
        vals = np.sort([preds[q] for q in levels])  # enforce non-crossing quantiles
        preds = dict(zip(levels, vals))
        lo.append(min(preds[0.1] - preds[0.5], 0.0))
        hi.append(max(preds[0.9] - preds[0.5], 0.0))
        if k == h:
            horizon_q = {q: preds[q] - preds[0.5] for q in levels}
    # Interpolate in square-root-of-time (diffusion) space from zero width today,
    # and force the band to widen monotonically with the horizon.
    steps = np.sqrt(np.arange(1, h + 1))
    knots = np.sqrt([0] + cps)
    lo_i = np.minimum.accumulate(np.interp(steps, knots, [0.0] + lo))
    hi_i = np.maximum.accumulate(np.interp(steps, knots, [0.0] + hi))
    return lo_i, hi_i, horizon_q


def conformal_scale(centres, lowers, uppers, actuals, target=0.8):
    """Conformalised quantile regression (CQR-style) calibration.

    For every backtest point, compute the factor by which the band would need
    to be stretched (or shrunk) to just cover the actual value; the `target`
    quantile of those factors becomes the calibration multiplier.
    All inputs are in z-space; lowers/uppers are offsets around the centres.
    """
    s = []
    for c, lo, up, a in zip(centres, lowers, uppers, actuals):
        dev = a - c
        width = np.where(dev >= 0, np.maximum(up, 1e-9), np.maximum(-lo, 1e-9))
        s.append(np.abs(dev) / width)
    s = np.concatenate(s)
    return float(np.clip(np.quantile(s, target), 0.5, 6.0))


# --------------------------------------------------------------------------
# Registry
# --------------------------------------------------------------------------
MODELS = {
    "Naive (random walk)": dict(fn=naive, family="Baseline", module="M2"),
    "Seasonal naive": dict(fn=seasonal_naive, family="Baseline", module="M2"),
    "Drift": dict(fn=drift, family="Baseline", module="M2"),
    "Moving average": dict(fn=moving_average, family="Statistical", module="M2"),
    "Simple exp. smoothing": dict(fn=ses, family="Statistical", module="M2"),
    "Holt (damped trend)": dict(fn=holt_damped, family="Statistical", module="M2"),
    "Holt-Winters (seasonal)": dict(fn=holt_winters, family="Statistical", module="M2"),
    "Auto ARIMA / SARIMA": dict(fn=auto_arima, family="Statistical", module="M2"),
    "Linear AR regression": dict(fn=_ml_wrapper("Linear AR regression"), family="Machine learning", module="M3"),
    "Random Forest": dict(fn=_ml_wrapper("Random Forest"), family="Machine learning", module="M3"),
    "Gradient Boosting": dict(fn=_ml_wrapper("Gradient Boosting"), family="Machine learning", module="M3"),
    "MLP neural network": dict(fn=_ml_wrapper("MLP neural network"), family="Deep learning", module="M4"),
    "LSTM (NumPy)": dict(fn=lstm_forecast, family="Deep learning", module="M4"),
}
DEFAULT_MODELS = list(MODELS)
