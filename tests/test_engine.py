"""Offline tests for the PriceSense engine (run: python -m pytest -q)."""
import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core.data import parse_uploaded_csv, preprocess  # noqa: E402
from core.engine import budget_impact, recommend, run_forecast  # noqa: E402
from core.models import NumpyLSTM  # noqa: E402


def _seasonal_series(n=96, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    y = 1000 + 5 * t + 120 * np.sin(2 * np.pi * t / 12) + rng.normal(0, 15, n)
    return pd.Series(y, index=pd.date_range("2018-01-31", periods=n, freq="ME"))


def test_lstm_gradients_match_numerical():
    rng = np.random.default_rng(1)
    net = NumpyLSTM(n_in=2, n_hidden=4, seed=3)
    X, y = rng.normal(size=(5, 6, 2)), rng.normal(size=5)
    yhat, st = net.forward(X)
    grads = net.backward(2 * (yhat - y) / len(y), st)
    eps = 1e-6
    for key in ("W", "b", "Wy", "by"):
        p = net.params[key]
        for idx in [tuple(rng.integers(0, s) for s in p.shape) for _ in range(5)]:
            old = p[idx]
            p[idx] = old + eps
            lp = np.mean((net.forward(X)[0] - y) ** 2)
            p[idx] = old - eps
            lm = np.mean((net.forward(X)[0] - y) ** 2)
            p[idx] = old
            num = (lp - lm) / (2 * eps)
            assert abs(num - grads[key][idx]) < 1e-5 * max(1, abs(num)), key


def test_seasonal_models_beat_naive_on_seasonal_data():
    s = _seasonal_series()
    res = run_forecast(s, h=12, rule="ME", model_names=[
        "Naive (random walk)", "Seasonal naive", "Holt-Winters (seasonal)", "Auto ARIMA / SARIMA",
        "Random Forest"], n_folds=2)
    lb = res["leaderboard"].set_index("Model")
    assert lb.loc["Holt-Winters (seasonal)", "MASE"] < lb.loc["Naive (random walk)", "MASE"]
    assert len(res["ensemble"]) == 12 and np.all(np.isfinite(res["ensemble"]))
    assert np.all(res["lower"] <= res["ensemble"] + 1e-9) and np.all(res["upper"] >= res["ensemble"] - 1e-9)
    assert 0 < res["p_up"] < 1


def test_decision_layer():
    ens = np.array([101, 103, 105.0])
    rec = recommend(100, ens, ens - 2, ens + 2, p_up=0.8, exposure="buy")
    assert rec["action"].startswith("BUY")
    rec = recommend(100, ens, ens - 2, ens + 2, p_up=0.8, exposure="sell")
    assert rec["action"].startswith("HOLD")
    b = budget_impact(10, 100, ens, ens - 2, ens + 2)
    assert b["Value at today's price"] == 1000


def test_csv_upload_and_preprocess():
    csv = "date,sales\n" + "\n".join(f"2024-01-{d:02d},{100 + d}" for d in range(1, 29))
    s, msg = parse_uploaded_csv(io.StringIO(csv))
    assert s is not None and len(s) == 28, msg
    out, rep = preprocess(s, "W-FRI", how="sum")
    assert out.sum() == s.sum()
    assert rep["Bad ticks repaired"] == 0
