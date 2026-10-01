"""Fuel Shock -> Inflation & Economy scenario engine.

Turns a pump-price adjustment (optionally with oil / exchange-rate moves) into
monthly impact paths using the estimated responses from utils.transmission:

  pump change  = discretionary hike + oil pass-through x oil move + FX pass-through x FX move
  level effect = Σ_j pump_impulse_j x beta_{h-j}  (+ direct FX effect)
  annual-inflation effect (pp) = level_h - level_{h-12}

Persistence options:
  'typical'   - hike followed by the partial reversal seen historically (reduced form)
  'permanent' - hike never reversed (sustained / LP-IV responses)
  k months    - hike fully reversed after k months (sustained responses, convolved)
"""
import numpy as np
import pandas as pd

from utils.transmission import Z90, yoy_effect, HOUSEHOLD_OUTCOMES

HEADLINE_KEYS = ["headline", "food", "nonfood", "transport", "housing_fuels",
                 "activity", "consumer_imports", "production_imports"]
VAR_MAP = {"headline": "Headline CPI", "food": "Food CPI", "transport": "Transport CPI",
           "activity": "Activity"}


def _logpts(pct: float) -> float:
    return 100 * np.log1p(pct / 100)


def pump_change(shock_pct: float, oil_pct: float = 0.0, fx_pct: float = 0.0,
                decomposition: dict = None) -> float:
    """Total pump-price change (log-points) including oil/FX pass-through to pump prices."""
    total = _logpts(shock_pct)
    if decomposition is not None:
        total += decomposition["lr_oil"] * _logpts(oil_pct) + decomposition["lr_fx"] * _logpts(fx_pct)
    return total


def _impulses(size: float, persistence, horizon: int) -> np.ndarray:
    u = np.zeros(horizon + 1)
    u[0] = size
    if isinstance(persistence, (int, np.integer)) and 0 < persistence <= horizon:
        u[persistence] -= size
    return u


def _convolve(beta: np.ndarray, u: np.ndarray, horizon: int) -> np.ndarray:
    beta = np.concatenate([beta, np.full(max(0, horizon + 1 - len(beta)), beta[-1])])
    return np.array([sum(u[j] * beta[h - j] for j in range(h + 1)) for h in range(horizon + 1)])


def _path(lp: pd.DataFrame, u: np.ndarray, horizon: int):
    b = lp.sort_values("h")
    level = _convolve(b["beta"].to_numpy(), u, horizon)
    # conservative band: responses at different horizons treated as fully correlated
    se = _convolve(b["se"].to_numpy(), np.abs(u), horizon)
    return level, se


def run_scenario(responses: dict, panel: pd.DataFrame, shock_pct: float, persistence="typical",
                 fx_pct: float = 0.0, oil_pct: float = 0.0, decomposition: dict = None,
                 method: str = "LP", var: dict = None, horizon: int = 12,
                 baseline: pd.DataFrame = None) -> dict:
    """Impact paths of a fuel-price scenario relative to baseline.

    Returns dict with:
      'paths'    : {key: DataFrame[h, date, level, lo, hi, yoy_pp]}
      'summary'  : DataFrame of headline numbers per outcome
      'household': DataFrame of ZMW price impacts on staples at 12 months
      'headline_vs_baseline': DataFrame (if baseline given)
      'pump'     : dict of pump-price change and new pump prices
    """
    mode = "typical" if persistence == "typical" else "sustained"
    size = pump_change(shock_pct, oil_pct, fx_pct, decomposition)
    u = _impulses(size, persistence, horizon)
    fx_size = _logpts(fx_pct)
    origin = panel.index[-1]
    dates = pd.date_range(origin + pd.offsets.MonthBegin(1), periods=horizon + 1, freq="MS")

    paths = {}
    keys = list(responses[mode].keys())
    for key in keys:
        if method == "VAR" and var is not None and key in VAR_MAP:
            col = VAR_MAP[key]
            beta = var["cum_irf"][col].to_numpy()
            level = _convolve(beta, u, horizon)
            if "cum_lo" in var:
                half = (var["cum_hi"][col] - var["cum_lo"][col]).to_numpy() / 2
                se = _convolve(half / Z90, np.abs(u), horizon)
            else:
                se = np.zeros_like(level)
        else:
            level, se = _path(responses[mode][key], u, horizon)
        if fx_size and key in responses["fx"]:
            fl, fse = _path(responses["fx"][key][mode], _impulses(fx_size, None, horizon), horizon)
            level = level + fl
            se = np.sqrt(se ** 2 + fse ** 2)
        paths[key] = pd.DataFrame({
            "h": np.arange(horizon + 1), "date": dates, "level": level,
            "lo": level - Z90 * se, "hi": level + Z90 * se,
            "yoy_pp": yoy_effect(level) if key != "activity" else level,
        })

    rows = []
    for key, d in paths.items():
        if key not in HEADLINE_KEYS:
            continue
        pk = int(d["yoy_pp"].abs().idxmax())
        rows.append({
            "key": key, "Outcome": responses["labels"][key],
            "Peak effect": d["yoy_pp"].iloc[pk], "Peak month": int(d["h"].iloc[pk]),
            "Effect at 12m": d["level"].iloc[-1],
            "90% low": d["lo"].iloc[-1], "90% high": d["hi"].iloc[-1],
        })
    summary = pd.DataFrame(rows)

    hh = []
    for key in HOUSEHOLD_OUTCOMES:
        if key not in paths:
            continue
        last = panel[key].dropna()
        if last.empty:
            continue
        price, pct = float(last.iloc[-1]), float(np.expm1(paths[key]["level"].iloc[-1] / 100) * 100)
        hh.append({"Item": responses["labels"][key], "Latest price (ZMW)": price,
                   "Change at 12m (%)": pct, "Change (ZMW)": price * pct / 100,
                   "90% range (%)": f"{paths[key]['lo'].iloc[-1]:+.1f} to {paths[key]['hi'].iloc[-1]:+.1f}",
                   "As of": last.index[-1].strftime("%b %Y")})
    household = pd.DataFrame(hh)

    out = {"paths": paths, "summary": summary, "household": household, "mode": mode,
           "pump": {"change_pct": float(np.expm1(size / 100) * 100),
                    "petrol_now": float(panel["Petrol"].iloc[-1]),
                    "diesel_now": float(panel["Diesel"].iloc[-1]),
                    "petrol_new": float(panel["Petrol"].iloc[-1] * np.exp(size / 100)),
                    "diesel_new": float(panel["Diesel"].iloc[-1] * np.exp(size / 100))}}

    if baseline is not None and "headline" in paths:
        hl = paths["headline"].set_index("date")
        b = baseline.reindex(hl.index)
        out["headline_vs_baseline"] = pd.DataFrame({
            "baseline": b["yoy"], "scenario": b["yoy"] + hl["yoy_pp"],
            "scenario_lo": b["yoy"] + yoy_effect(hl["lo"].to_numpy()),
            "scenario_hi": b["yoy"] + yoy_effect(hl["hi"].to_numpy()),
        }, index=hl.index).dropna()
    return out


def preset_table(responses: dict, panel: pd.DataFrame, shocks=(5, 10, 20), persistence="typical",
                 **kwargs) -> pd.DataFrame:
    """Side-by-side impacts for standard hike sizes."""
    rows = []
    for s in shocks:
        r = run_scenario(responses, panel, s, persistence, **kwargs)
        p = r["paths"]
        row = {"Fuel hike": f"+{s}%"}
        if "headline" in p:
            hl = p["headline"]
            pk = int(hl["yoy_pp"].idxmax())
            row["Peak Δ headline inflation (pp)"] = hl["yoy_pp"].iloc[pk]
            row["Peak month"] = int(hl["h"].iloc[pk])
            row["CPI level at 12m (%)"] = hl["level"].iloc[-1]
        for key, name in [("food", "Food CPI at 12m (%)"), ("transport", "Transport CPI at 12m (%)"),
                          ("activity", "Activity at 12m (s.d.)")]:
            if key in p:
                row[name] = p[key]["level"].iloc[-1]
        if not r["household"].empty:
            mm = r["household"][r["household"]["Item"].str.startswith("Roller")]
            if not mm.empty:
                row["Mealie meal 25kg (ZMW)"] = mm["Change (ZMW)"].iloc[0]
        rows.append(row)
    return pd.DataFrame(rows)


def scenario_narrative(result: dict, shock_pct: float, persistence, baseline_now: float = None) -> str:
    """Plain-language summary of a scenario for policy readers."""
    s = result["summary"].set_index("key")
    pump = result["pump"]
    pers = {"typical": "with the partial reversal typically seen after ERB hikes",
            "permanent": "held permanently"}.get(persistence, f"reversed after {persistence} months")
    lines = [f"**A {shock_pct:+.0f}% fuel-price adjustment** ({pers}) moves pump prices by "
             f"**{pump['change_pct']:+.1f}%** in total: petrol from ZMW {pump['petrol_now']:.2f} to "
             f"{pump['petrol_new']:.2f}/L and diesel from ZMW {pump['diesel_now']:.2f} to {pump['diesel_new']:.2f}/L."]
    if "headline" in s.index:
        h = s.loc["headline"]
        lines.append(f"- **Inflation:** annual headline inflation is **{h['Peak effect']:+.2f} pp** higher at the peak "
                     f"(month {int(h['Peak month'])}); the price level is {h['Effect at 12m']:+.2f}% higher after a year "
                     f"(90% range {h['90% low']:+.2f} to {h['90% high']:+.2f}).")
    parts = []
    for key, name in [("food", "food"), ("transport", "transport"), ("nonfood", "non-food")]:
        if key in s.index:
            parts.append(f"{name} prices {s.loc[key, 'Effect at 12m']:+.2f}%")
    if parts:
        lines.append("- **Channels after 12 months:** " + ", ".join(parts) + ".")
    if "transport" in s.index:
        lines.append(f"- **Transport** reacts fastest (peak in month {int(s.loc['transport', 'Peak month'])}); "
                     "food follows over 4-6 months as haulage and milling costs feed through.")
    if "activity" in s.index:
        a = s.loc["activity"]
        lines.append(f"- **Economic activity proxy:** peak change of {a['Peak effect']:+.2f} s.d. "
                     f"(month {int(a['Peak month'])}), reflecting weaker imports of inputs and consumer goods.")
    hh = result["household"]
    mm = hh[hh["Item"].str.startswith("Roller")] if not hh.empty else hh
    if not mm.empty:
        r = mm.iloc[0]
        lines.append(f"- **Households:** a 25 kg bag of roller mealie meal (ZMW {r['Latest price (ZMW)']:.0f}) "
                     f"is estimated ZMW {r['Change (ZMW)']:+.0f} dearer after a year (range {r['90% range (%)']}%).")
    return "\n".join(lines)
