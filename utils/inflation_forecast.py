"""Inflation forecasting for Zambia.

Core model (ARX): monthly headline inflation (m/m %) on its own lags, current and
lagged pump-price changes, and month dummies. USD/ZMW is deliberately left out of
the forecasting equation: its coefficients are unstable across the 2015-16 and
2020-21 kwacha crises and degrade out-of-sample accuracy (see backtest). FX effects
in scenarios come from the local projections in utils.transmission instead. Iterated forecasts are
converted to annual inflation, anchored on the latest official annual rate, and
residual-bootstrap simulation gives fan-chart bands.

Challengers: random walk, seasonal AR (no fuel/FX), and direct ML models from
utils.models.get_model_registry(). All are compared in a rolling-origin backtest.
"""
import numpy as np
import pandas as pd

from utils.evaluation import evaluate
from utils.models import get_model_registry

TARGET = "MoM_Headline"
EXOG = ("dl_Fuel",)
EXOG_FX = ("dl_Fuel", "dl_USD_ZMW")
AR_LAGS = 2
EXOG_LAGS = 2
BACKTEST_HORIZONS = (1, 3, 6, 12)


def _to_log(pct):
    return 100 * np.log1p(np.asarray(pct, dtype=float) / 100)


def _from_log(lp):
    return 100 * np.expm1(np.asarray(lp, dtype=float) / 100)


class ARX:
    """OLS ARX for m/m inflation with month dummies."""

    def __init__(self, exog=EXOG, ar_lags=AR_LAGS, exog_lags=EXOG_LAGS):
        self.exog = list(exog)
        self.ar_lags = ar_lags
        self.exog_lags = exog_lags

    def _design(self, y: pd.Series, X: pd.DataFrame) -> pd.DataFrame:
        D = pd.DataFrame({"const": 1.0}, index=y.index)
        for i in range(1, self.ar_lags + 1):
            D[f"y_L{i}"] = y.shift(i)
        for c in self.exog:
            for L in range(self.exog_lags + 1):
                D[f"{c}_L{L}"] = X[c].shift(L)
        for m in range(2, 13):
            D[f"m{m}"] = (y.index.month == m).astype(float)
        return D

    def fit(self, p: pd.DataFrame):
        y = p[TARGET]
        D = self._design(y, p)
        d = pd.concat([y.rename("y"), D], axis=1).dropna()
        Xm, ym = d.drop(columns="y").to_numpy(), d["y"].to_numpy()
        self.cols = list(D.columns)
        self.coef, *_ = np.linalg.lstsq(Xm, ym, rcond=None)
        self.resid = ym - Xm @ self.coef
        self.hist = p[[TARGET] + self.exog].copy()
        self.nobs = len(d)
        return self

    def params(self) -> pd.Series:
        return pd.Series(self.coef, index=self.cols)

    def exog_long_run(self) -> dict:
        """Long-run effect on monthly inflation-level path per 1% change (sum of lags / (1 - AR))."""
        prm = self.params()
        rho = sum(prm[f"y_L{i}"] for i in range(1, self.ar_lags + 1))
        return {c: sum(prm[f"{c}_L{L}"] for L in range(self.exog_lags + 1)) / (1 - rho)
                for c in self.exog}

    def implied_annual_mean(self) -> float:
        """Long-run annual inflation the fitted model reverts to (no fuel/FX changes)."""
        prm = self.params()
        rho = sum(prm[f"y_L{i}"] for i in range(1, self.ar_lags + 1))
        seas = sum(prm[f"m{m}"] for m in range(2, 13)) / 12
        mom = (prm["const"] + seas) / (1 - rho)
        return float(_from_log(12 * _to_log(mom)))

    def anchor(self, annual_pct: float):
        """Re-centre the intercept so the model reverts to `annual_pct` annual inflation."""
        prm = self.params()
        rho = sum(prm[f"y_L{i}"] for i in range(1, self.ar_lags + 1))
        seas = sum(prm[f"m{m}"] for m in range(2, 13)) / 12
        mom = float(_from_log(_to_log(annual_pct) / 12))
        self.coef[self.cols.index("const")] = mom * (1 - rho) - seas
        return self

    def forecast(self, h: int, exog_future: dict = None, n_sims: int = 0, seed: int = 0):
        """Iterated m/m forecast. exog_future: {col: array of length h} (default 0 = no change).

        Returns (mean_path, sims) where sims is (n_sims, h) or None.
        """
        last = self.hist.index[-1]
        fut_idx = pd.date_range(last + pd.offsets.MonthBegin(1), periods=h, freq="MS")
        ext = pd.concat([self.hist, pd.DataFrame(index=fut_idx, columns=self.hist.columns, dtype=float)])
        for c in self.exog:
            path = np.zeros(h) if exog_future is None or c not in exog_future else np.asarray(exog_future[c], float)
            ext.loc[fut_idx, c] = path
        ext[self.exog] = ext[self.exog].fillna(0.0)
        n_paths = 1 + max(n_sims, 0)
        rng = np.random.default_rng(seed)
        y_paths = np.tile(ext[TARGET].to_numpy(dtype=float), (n_paths, 1))
        start = len(self.hist)
        prm = self.params()
        for k in range(h):
            t = start + k
            date = ext.index[t]
            base = prm["const"] + (prm[f"m{date.month}"] if date.month > 1 else 0.0)
            for c in self.exog:
                for L in range(self.exog_lags + 1):
                    base += prm[f"{c}_L{L}"] * ext[c].iloc[t - L]
            val = np.full(n_paths, base)
            for i in range(1, self.ar_lags + 1):
                val += prm[f"y_L{i}"] * y_paths[:, t - i]
            if n_sims:
                val[1:] += rng.choice(self.resid, size=n_sims)
            y_paths[:, t] = val
        out = y_paths[:, start:]
        return pd.Series(out[0], index=fut_idx), (out[1:] if n_sims else None)


def mom_to_yoy(p: pd.DataFrame, mom_future: np.ndarray, origin_yoy: float) -> np.ndarray:
    """Annual inflation path from forecast m/m rates, anchored on official annual inflation.

    ln(1+π_{t+k}) = ln(1+π_t) + Σ_{j<=k} [ln(1+m̂_{t+j}) − ln(1+m_{t+j−12})]
    """
    mom_future = np.atleast_2d(mom_future)
    h = mom_future.shape[1]
    hist = p[TARGET].dropna().to_numpy()
    full = np.concatenate([np.tile(hist, (mom_future.shape[0], 1)), mom_future], axis=1)
    n = len(hist)
    out = np.empty_like(mom_future)
    L = _to_log(origin_yoy)
    acc = np.full(mom_future.shape[0], float(L))
    for k in range(h):
        acc = acc + _to_log(full[:, n + k]) - _to_log(full[:, n + k - 12])
        out[:, k] = _from_log(acc)
    return out


def baseline_forecast(p: pd.DataFrame, h: int = 12, fuel_path=None, anchor: float = None,
                      n_sims: int = 1000, seed: int = 0) -> pd.DataFrame:
    """Headline inflation forecast (ARX) with simulation bands.

    fuel_path: monthly % changes assumed for pump prices (default: no further change).
    anchor   : optional long-run annual inflation (e.g. 7 = BoZ 6-8% band midpoint) the
               forecast reverts to; default is the model's historical mean. Returns date-indexed frame with m/m and annual
    inflation (median and 10/90, 5/95 bands).
    """
    data = p.dropna(subset=[TARGET, "Inflation"])
    model = ARX().fit(data)
    if anchor is not None:
        model.anchor(anchor)
    ex = {}
    if fuel_path is not None:
        ex["dl_Fuel"] = _to_log(fuel_path)
    mean, sims = model.forecast(h, ex or None, n_sims=n_sims, seed=seed)
    origin_yoy = float(data["Inflation"].iloc[-1])
    yoy_mean = mom_to_yoy(data, mean.to_numpy(), origin_yoy)[0]
    out = pd.DataFrame({"mom": mean, "yoy": yoy_mean}, index=mean.index)
    if sims is not None:
        yoy_sims = mom_to_yoy(data, sims, origin_yoy)
        for q, name in [(5, "p05"), (10, "p10"), (50, "p50"), (90, "p90"), (95, "p95")]:
            out[f"yoy_{name}"] = np.percentile(yoy_sims, q, axis=0)
    out.attrs["model"] = model
    out.attrs["origin"] = data.index[-1]
    return out


# ── ML challengers (direct multi-step) ──────────────────────────────────────
def ml_features(p: pd.DataFrame) -> pd.DataFrame:
    f = pd.DataFrame(index=p.index)
    f["yoy"] = p["Inflation"]
    f["yoy_L1"] = p["Inflation"].shift(1)
    f["yoy_L3"] = p["Inflation"].shift(3)
    f["food_yoy"] = p["Inflation_Food"]
    f["mom_3m"] = p[TARGET].rolling(3).mean()
    f["fuel_3m"] = p["dl_Fuel"].rolling(3).sum()
    f["fuel_12m"] = p["dl_Fuel"].rolling(12).sum()
    f["fx_3m"] = p["dl_USD_ZMW"].rolling(3).sum()
    f["fx_12m"] = p["dl_USD_ZMW"].rolling(12).sum()
    f["maize_12m"] = p["dl_Maize_World"].rolling(12).sum()
    f["interbank"] = p["Interbank_Rate"]
    return f


def _ml_forecast(model, feats: pd.DataFrame, yoy: pd.Series, origin_pos: int, h: int):
    target = yoy.shift(-h)
    train = pd.concat([feats, target.rename("y")], axis=1).iloc[: origin_pos - h + 1].dropna()
    x_now = feats.iloc[[origin_pos]]
    if len(train) < 36 or x_now.isna().any(axis=1).iloc[0]:
        return np.nan
    model.fit(train.drop(columns="y"), train["y"])
    return float(model.predict(x_now)[0])


# ── Rolling-origin backtest ─────────────────────────────────────────────────
def backtest(p: pd.DataFrame, start: str = "2019-01-01", step: int = 3,
             horizons=BACKTEST_HORIZONS, ml_models=("Ridge Regression", "Gradient Boosting")):
    """Expanding-window backtest of annual-inflation forecasts.

    Returns (leaderboard, forecasts) where leaderboard has RMSE/MAE per model and horizon.
    'actual fuel' variants are conditional on the realised pump-price path - they
    measure how much accuracy improves when the fuel outlook is known.
    """
    data = p.dropna(subset=[TARGET, "Inflation"]).copy()
    data[list(EXOG_FX)] = data[list(EXOG_FX)].fillna(0.0)
    yoy = data["Inflation"]
    feats = ml_features(data)
    registry = get_model_registry()
    H = max(horizons)
    origins = [i for i in range(len(data)) if data.index[i] >= pd.Timestamp(start) and i + H < len(data)][::step]

    records = []
    for i in origins:
        hist = data.iloc[: i + 1]
        actual_future = data.iloc[i + 1: i + 1 + H]
        origin_yoy = float(yoy.iloc[i])
        preds = {"Random walk": np.full(H, origin_yoy)}

        ar = ARX(exog=()).fit(hist)
        preds["Seasonal AR (no fuel/FX)"] = mom_to_yoy(hist, ar.forecast(H)[0].to_numpy(), origin_yoy)[0]
        arx = ARX().fit(hist)
        preds["ARX fuel (no further change)"] = mom_to_yoy(hist, arx.forecast(H)[0].to_numpy(), origin_yoy)[0]
        ex = {c: actual_future[c].to_numpy() for c in EXOG_FX}
        preds["ARX fuel (actual fuel path)"] = mom_to_yoy(hist, arx.forecast(H, ex)[0].to_numpy(), origin_yoy)[0]
        arx_fx = ARX(exog=EXOG_FX).fit(hist)
        preds["ARX fuel + FX (actual paths)"] = mom_to_yoy(hist, arx_fx.forecast(H, ex)[0].to_numpy(), origin_yoy)[0]

        for name in ml_models:
            if name in registry:
                preds[name] = np.full(H, np.nan)
                for h in horizons:
                    preds[name][h - 1] = _ml_forecast(registry[name], feats, yoy, i, h)

        for h in horizons:
            for name, path in preds.items():
                records.append({"origin": data.index[i], "h": h, "model": name,
                                "forecast": path[h - 1], "actual": float(yoy.iloc[i + h])})

    fc = pd.DataFrame(records).dropna()
    rows = []
    for (model, h), g in fc.groupby(["model", "h"]):
        m = evaluate(g["actual"], g["forecast"])
        rows.append({"Model": model, "Horizon (months)": h, "RMSE": m["RMSE"], "MAE": m["MAE"], "N": len(g)})
    board = pd.DataFrame(rows).sort_values(["Horizon (months)", "RMSE"]).reset_index(drop=True)
    return board, fc
