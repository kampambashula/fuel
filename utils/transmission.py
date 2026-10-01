"""Fuel-shock identification and transmission estimates.

* decompose_fuel       - split pump-price changes into a cost-driven part (oil, FX)
                         and a domestic shock (taxes, subsidies, margins, ERB timing)
* local_projection     - Jorda (2005) local projections: cumulative response of an
                         outcome h months after a fuel shock, net of oil, FX, world
                         maize and seasonality, with Newey-West standard errors
* estimate_responses   - runs the projections for every outcome (fuel + direct FX)
* run_var              - recursive VAR cross-check with IRFs and variance decomposition
* pass_through_summary - impact / peak / cumulative / timing table

Responses are in % (log-points x 100) per 1% pump-price increase, i.e. elasticities.

Two readings of the same estimates:
  'typical'   - reduced form: what follows a 1% ERB hike, including the partial
                reversal of pump prices that historically follows a hike
  'sustained' - the typical response divided by the pump price's own response path
                (an LP-IV ratio), i.e. the effect of a 1% hike that is never reversed
Zambian hikes and cuts do not pass through symmetrically, so increases and
decreases are estimated separately (direction='up' / 'down').
"""
import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.tsa.api import VAR

from utils.macro_data import HOUSEHOLD_LABELS

Z68, Z90 = 0.994, 1.645

FUEL_SHOCKS = {"Both": "dl_Fuel", "Petrol": "dl_Petrol", "Diesel": "dl_Diesel"}
LEVEL_OF = {"dl_Fuel": "Fuel", "dl_Petrol": "Petrol", "dl_Diesel": "Diesel", "dl_USD_ZMW": "USD_ZMW"}

# key -> (panel column, kind, label)
OUTCOMES = {
    "headline": ("CPI_Headline", "log", "Headline CPI"),
    "food": ("CPI_Food", "log", "Food CPI"),
    "nonfood": ("CPI_NonFood", "log", "Non-food CPI"),
    "transport": ("CPI_Transport", "log", "Transport CPI"),
    "housing_fuels": ("CPI_Housing_Fuels", "log", "Housing, energy & other fuels CPI"),
    "restaurants": ("CPI_Restaurants", "log", "Restaurants & hotels CPI"),
    "activity": ("Activity_Index", "level", "Activity index (s.d.)"),
    "consumer_imports": ("Imports_Consumer", "log3", "Consumer-goods imports (consumption proxy)"),
    "production_imports": ("Imports_Production", "log3", "Capital + intermediate imports (production proxy)"),
}
# Air fare and charcoal give implausible, unstable estimates; paraffin is too short.
HOUSEHOLD_OUTCOMES = {c: (c, "log", lbl) for c, lbl in HOUSEHOLD_LABELS.items()
                      if c not in ("Price_Air_Fare", "Price_Charcoal_50kg", "Price_Paraffin_1L")}
CPI_KEYS = ["headline", "food", "nonfood", "transport", "housing_fuels", "restaurants"]

DEFAULT_CONTROLS = ("dl_USD_ZMW", "dl_Brent", "dl_Maize_World")
LONG_SAMPLE = 150  # obs; shorter series use 1 lag to save degrees of freedom


def _prep_outcome(p: pd.DataFrame, col: str, kind: str) -> pd.Series:
    if col == "Imports_Production":
        s = p["Imports_Capital"] + p["Imports_Intermediate"]
    else:
        s = p[col]
    if kind == "level":
        return s
    if kind == "log3":
        s = s.rolling(3).mean()
    # bridge short gaps in survey price series before taking logs
    s = s.interpolate(limit=2, limit_area="inside")
    return np.log(s.where(s > 0)) * 100


# ── Shock identification ────────────────────────────────────────────────────
def decompose_fuel(p: pd.DataFrame, fuel: str = "Both", nlags: int = 6) -> dict:
    """Regress Δln(pump) on current + lagged Δln(Brent) and Δln(USD/ZMW).

    Fitted values  = cost-driven pump-price change (import-parity formula).
    Residuals      = domestic fuel shock (policy/tax/subsidy/margin decisions).
    Long-run pass-through = sum of lag coefficients.
    """
    y = p[FUEL_SHOCKS[fuel]]
    X = pd.DataFrame(index=p.index)
    for v in ("dl_Brent", "dl_USD_ZMW"):
        for L in range(nlags + 1):
            X[f"{v}_L{L}"] = p[v].shift(L)
    d = pd.concat([y.rename("y"), X], axis=1).dropna()
    res = sm.OLS(d["y"], sm.add_constant(d.drop(columns="y"))).fit(
        cov_type="HAC", cov_kwds={"maxlags": 3})
    out = pd.DataFrame({"actual": d["y"], "cost_driven": res.fittedvalues, "domestic": res.resid})
    lr = {}
    for v, name in (("dl_Brent", "oil"), ("dl_USD_ZMW", "fx")):
        cols = [f"{v}_L{L}" for L in range(nlags + 1)]
        R = np.isin(res.params.index, cols).astype(float)
        lr[name] = (float(R @ res.params), float(np.sqrt(R @ res.cov_params().values @ R)))
    return {
        "components": out,
        "lr_oil": lr["oil"][0], "lr_oil_se": lr["oil"][1],
        "lr_fx": lr["fx"][0], "lr_fx_se": lr["fx"][1],
        "r2": float(res.rsquared),
        "share_domestic_var": float(res.resid.var() / d["y"].var()),
        "nobs": int(res.nobs),
    }


def add_domestic_shock(p: pd.DataFrame, fuel: str = "Both") -> pd.DataFrame:
    p = p.copy()
    dec = decompose_fuel(p, fuel)
    p[f"shock_domestic_{fuel}"] = dec["components"]["domestic"].reindex(p.index)
    return p


# ── Local projections ───────────────────────────────────────────────────────
def _iv_hac(y: np.ndarray, X: np.ndarray, Z: np.ndarray, maxlags: int):
    """Just-identified IV (OLS when Z is X) with Newey-West covariance."""
    ZX_inv = np.linalg.pinv(Z.T @ X)
    beta = ZX_inv @ (Z.T @ y)
    u = y - X @ beta
    g = Z * u[:, None]
    S = g.T @ g
    for L in range(1, maxlags + 1):
        w = 1 - L / (maxlags + 1)
        G = g[L:].T @ g[:-L]
        S += w * (G + G.T)
    n, k = X.shape
    V = ZX_inv @ S @ ZX_inv.T * n / (n - k)
    return beta, np.sqrt(np.clip(np.diag(V), 0, None))


def local_projection(p: pd.DataFrame, outcome_col: str, shock_col: str, kind: str = "log",
                     horizons: int = 18, nlags: int = None, controls=DEFAULT_CONTROLS,
                     asymmetric: bool = False, direction: str = None, iv: bool = False,
                     iv_level: str = None, seasonal: bool = True, min_obs: int = 40) -> pd.DataFrame:
    """Cumulative response y_{t+h} - y_{t-1} to a shock at t.

    Regressors: shock_t, shock lags, outcome-change lags, month dummies and each
    control (contemporaneous + lags), so the fuel effect is net of oil, FX,
    world-maize moves and seasonality.

    nlags=None   : 3 lags for long series (>= LONG_SAMPLE obs), 1 lag otherwise.
    direction    : 'up' / 'down' uses only increases / decreases as the shock
                   (the other sign enters as a control).
    asymmetric   : report increases and decreases side by side (beta_pos / beta_neg).
    iv           : LP-IV - the shock instruments the cumulative change in `iv_level`.
    Returns one row per horizon (beta, se, 68%/90% bands, nobs).
    """
    y = _prep_outcome(p, outcome_col, kind)
    dy = y.diff()
    s = p[shock_col]
    controls = [c for c in controls if c != shock_col and c in p.columns]
    if nlags is None:
        nlags = 3 if pd.concat([dy, s], axis=1).dropna().shape[0] >= LONG_SAMPLE else 1
    own = LEVEL_OF.get(shock_col) == outcome_col  # outcome is the shocked price itself

    W = pd.DataFrame(index=p.index)
    if direction == "up":
        W["other_sign"] = s.clip(upper=0)
        s_used = s.clip(lower=0)
    elif direction == "down":
        W["other_sign"] = s.clip(lower=0)
        s_used = s.clip(upper=0)
    else:
        s_used = s
    for L in range(1, nlags + 1):
        W[f"shock_L{L}"] = s.shift(L)
        if not own:
            W[f"dy_L{L}"] = dy.shift(L)
    for c in controls:
        for L in range(nlags + 1):
            W[f"{c}_L{L}"] = p[c].shift(L)
    if seasonal:
        for m in range(2, 13):
            W[f"m{m}"] = (p.index.month == m).astype(float)
    W.insert(0, "const", 1.0)

    if asymmetric:
        terms = {"shock_pos": s.clip(lower=0), "shock_neg": s.clip(upper=0)}
        iv = False
    else:
        terms = {"shock": s_used}
    if iv:
        lvl = np.log(p[iv_level or LEVEL_OF[shock_col]]) * 100

    rows = []
    for h in range(horizons + 1):
        dep = (y.shift(-h) - y.shift(1)).rename("dep")
        parts = [dep, W] + [v.rename(k) for k, v in terms.items()]
        if iv:
            parts.append((lvl.shift(-h) - lvl.shift(1)).rename("endog"))
        d = pd.concat(parts, axis=1).dropna()
        if len(d) < min_obs:
            break
        Wm = d[W.columns].to_numpy()
        Z = np.column_stack([d[list(terms)].to_numpy(), Wm])
        X = np.column_stack([d[["endog"]].to_numpy(), Wm]) if iv else Z
        beta, se = _iv_hac(d["dep"].to_numpy(), X, Z, h + 1)
        row = {"h": h, "nobs": len(d)}
        for i, t in enumerate(terms):
            b, e = beta[i], se[i]
            sfx = "" if t == "shock" else "_" + t.split("_")[1]
            row.update({f"beta{sfx}": b, f"se{sfx}": e,
                        f"lo68{sfx}": b - Z68 * e, f"hi68{sfx}": b + Z68 * e,
                        f"lo90{sfx}": b - Z90 * e, f"hi90{sfx}": b + Z90 * e})
        rows.append(row)
    return pd.DataFrame(rows)


def _to_sustained(lp: pd.DataFrame, own: pd.DataFrame) -> pd.DataFrame:
    """Divide a typical-hike response by the pump price's own response path."""
    out = lp.copy()
    phi = own.set_index("h")["beta"].reindex(out["h"]).to_numpy()
    phi = np.clip(phi, 0.2, None)  # guard against division by a near-zero path
    for c in [c for c in out.columns if c.startswith(("beta", "se", "lo", "hi"))]:
        out[c] = out[c].to_numpy() / phi
    return out


def estimate_responses(p: pd.DataFrame, fuel: str = "Both", shock_type: str = "total",
                       direction: str = "up", horizons: int = 18,
                       include_household: bool = True) -> dict:
    """Local projections for every outcome.

    shock_type: 'total'    - observed Δln pump price, controlling for oil & FX
                'domestic' - residual from decompose_fuel (policy-driven part only)
    direction : 'up' (hikes), 'down' (cuts) or None (symmetric)

    Returns 'typical' and 'sustained' response sets, the pump price's own path,
    and the direct (non-fuel) FX responses used by the scenario engine.
    """
    if shock_type == "domestic":
        p = add_domestic_shock(p, fuel)
        shock_col = f"shock_domestic_{fuel}"
    else:
        shock_col = FUEL_SHOCKS[fuel]
    fuel_level = LEVEL_OF[FUEL_SHOCKS[fuel]]

    # pump price's own response path (~1 on impact, then partial reversal)
    own = local_projection(p, fuel_level, shock_col, "log", horizons, nlags=3, direction=direction)

    outcomes = dict(OUTCOMES)
    if include_household:
        outcomes.update(HOUSEHOLD_OUTCOMES)

    typical, sustained, fx, labels = {}, {}, {}, {}
    fx_controls = (FUEL_SHOCKS[fuel], "dl_Brent", "dl_Maize_World")
    fx_own = local_projection(p, "USD_ZMW", "dl_USD_ZMW", "log", horizons, nlags=3,
                              controls=fx_controls)
    for key, (col, kind, label) in outcomes.items():
        if col not in p.columns and col != "Imports_Production":
            continue
        lp = local_projection(p, col, shock_col, kind, horizons, direction=direction)
        if lp.empty:
            continue
        typical[key] = lp
        sustained[key] = _to_sustained(lp, own)
        labels[key] = label
        f = local_projection(p, col, "dl_USD_ZMW", kind, horizons, controls=fx_controls)
        if not f.empty:
            fx[key] = {"typical": f, "sustained": _to_sustained(f, fx_own)}
    return {"typical": typical, "sustained": sustained, "own": own, "fx": fx, "fx_own": fx_own,
            "labels": labels, "shock_col": shock_col, "fuel_type": fuel,
            "shock_type": shock_type, "direction": direction}


def asymmetry_test(p: pd.DataFrame, fuel: str = "Both", outcome: str = "headline",
                   horizons: int = 12) -> pd.DataFrame:
    col, kind, _ = OUTCOMES[outcome]
    return local_projection(p, col, FUEL_SHOCKS[fuel], kind, horizons, asymmetric=True)


def yoy_effect(level: np.ndarray) -> np.ndarray:
    """Annual-inflation effect (pp) implied by a cumulative price-level response."""
    level = np.asarray(level, dtype=float)
    lagged = np.concatenate([np.zeros(12), level])[: len(level)]
    return level - lagged


def pass_through_summary(responses: dict, mode: str = "typical", keys=None,
                         horizon: int = 12) -> pd.DataFrame:
    """Per 1% fuel increase: impact, peak, cumulative at `horizon`, timing."""
    rows = []
    for key, lp in responses[mode].items():
        if keys is not None and key not in keys:
            continue
        b = lp.set_index("h")["beta"]
        upto = b.loc[: min(horizon, b.index.max())]
        peak_h = int(upto.abs().idxmax())
        cum = float(upto.iloc[-1])
        half = upto[upto.abs() >= 0.5 * abs(cum)]
        se = lp.set_index("h")["se"].loc[upto.index[-1]]
        rows.append({
            "Outcome": responses["labels"][key],
            "Impact (h=0)": b.iloc[0],
            f"Cumulative at {upto.index[-1]}m": cum,
            "Peak": float(upto.loc[peak_h]),
            "Peak month": peak_h,
            "Months to half effect": int(half.index[0]) if len(half) else np.nan,
            "Significant (90%)": bool(abs(cum) > Z90 * se),
            "Obs": int(lp["nobs"].iloc[0]),
        })
    return pd.DataFrame(rows)


# ── VAR cross-check ─────────────────────────────────────────────────────────
VAR_ORDER = [
    ("dl_Brent", "Oil (Brent)"),
    ("dl_USD_ZMW", "Exchange rate"),
    ("FUEL", "Pump price"),
    ("dl_CPI_Transport", "Transport CPI"),
    ("dl_CPI_Food", "Food CPI"),
    ("dl_CPI_Headline", "Headline CPI"),
    ("Activity_Index", "Activity"),
]


def _var_bootstrap_bands(res, d: pd.DataFrame, k: int, j: int, horizon: int,
                         repl: int = 200, signif: float = 0.1, seed: int = 1):
    """Residual-bootstrap 90% bands for cumulative IRFs scaled to a 1% pump-price impact.

    (statsmodels' cum_errband_mc returns identical lower/upper bands in 0.14.x.)
    """
    rng = np.random.default_rng(seed)
    Y = d.to_numpy()
    n, m = Y.shape
    resid = res.resid.to_numpy() if hasattr(res.resid, "to_numpy") else res.resid
    resid = resid - resid.mean(axis=0)
    draws = []
    for _ in range(repl):
        sim = np.empty_like(Y)
        sim[:k] = Y[:k]
        e = resid[rng.integers(0, len(resid), n - k)]
        for t in range(k, n):
            val = res.intercept.copy()
            for L in range(1, k + 1):
                val = val + res.coefs[L - 1] @ sim[t - L]
            sim[t] = val + e[t - k]
        try:
            r = VAR(pd.DataFrame(sim, columns=d.columns)).fit(k)
            irf = r.irf(horizon)
            scale = irf.orth_irfs[0, j, j]
            if abs(scale) > 1e-8:
                draws.append(irf.orth_cum_effects[:, :, j] / scale)
        except Exception:
            continue
    draws = np.array(draws)
    return (np.percentile(draws, 100 * signif / 2, axis=0),
            np.percentile(draws, 100 * (1 - signif / 2), axis=0))


def run_var(p: pd.DataFrame, fuel: str = "Both", include_activity: bool = True,
            maxlags: int = 4, horizon: int = 18, bands: bool = True) -> dict:
    """Recursive (Cholesky) VAR: oil -> FX -> fuel -> transport -> food -> headline -> activity.

    IRFs are cumulated and scaled to a 1% pump-price impact. FEVD shows the share
    of each variable's forecast-error variance explained by each shock.
    """
    d = pd.DataFrame(index=p.index)
    names = []
    for col, label in VAR_ORDER:
        if col == "Activity_Index" and not include_activity:
            continue
        if col == "FUEL":
            d[label] = p[FUEL_SHOCKS[fuel]]
        elif col.startswith("dl_CPI_"):
            d[label] = np.log(p[col[3:]]).diff() * 100
        else:
            d[label] = p[col]
        names.append(label)
    d = d.dropna()
    model = VAR(d)
    k = max(1, int(model.select_order(maxlags=maxlags).aic))
    res = model.fit(k)
    irf = res.irf(horizon)
    j = names.index("Pump price")
    scale = irf.orth_irfs[0, j, j]
    out = {"names": names, "lags": k, "nobs": int(res.nobs),
           "start": d.index[0], "end": d.index[-1],
           "cum_irf": pd.DataFrame(irf.orth_cum_effects[:, :, j] / scale, columns=names)}
    if bands:
        lo, hi = _var_bootstrap_bands(res, d, k, j, horizon)
        out["cum_lo"] = pd.DataFrame(lo, columns=names)
        out["cum_hi"] = pd.DataFrame(hi, columns=names)
    fevd = res.fevd(horizon)
    out["fevd"] = {n: pd.DataFrame(fevd.decomp[i], columns=names) for i, n in enumerate(names)}
    return out
