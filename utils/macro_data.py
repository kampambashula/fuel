"""Unified monthly macro panel for the Fuel Shock -> Inflation & Economy model.

Combines three sources into one month-start indexed DataFrame:
  * data/fuel.csv           - pump prices (Petrol, Diesel), Brent, Dubai, USD/ZMW
  * data/zambia_raw.csv     - BoZ/ZamStats inflation, copper, maize, interest rates, FX
  * data/zamstats_clean.csv - CPI by division, national average prices, trade

Core functions are pure (no Streamlit) so they can be tested and reused.
"""
import numpy as np
import pandas as pd

FUEL_PATH = "data/fuel.csv"
RAW_PATH = "data/zambia_raw.csv"
ZAMSTATS_PATH = "data/zamstats_clean.csv"

START = "2011-01-01"

# CPI divisions most relevant to fuel transmission (ZamStats, 2009=100)
CPI_DIVISIONS = {
    "All Items": "CPI_Div_All",
    "Transport": "CPI_Transport",
    "Food & Non-Alcoholic Beverages": "CPI_Food_NAB",
    "Housing, Water, Electricity, Gas & Other Fuels": "CPI_Housing_Fuels",
    "Restaurants & Hotels": "CPI_Restaurants",
}

# National average retail prices (ZMW) -> (column name, unit to keep)
HOUSEHOLD_ITEMS = {
    "Roller Mealie Meal": ("Price_Roller_Mealie_25kg", "25 kg"),
    "Breakfast Mealie Meal": ("Price_Breakfast_Mealie_25kg", "25 kg"),
    "Maize Grain": ("Price_Maize_Grain_20L", "20 L"),
    "Tomatoes": ("Price_Tomatoes_1kg", "1 kg"),
    "Charcoal": ("Price_Charcoal_50kg", "50 kg"),
    "Bread": ("Price_Bread", "each"),
    "Paraffin": ("Price_Paraffin_1L", "1 L"),
    "Air Fare Domestic": ("Price_Air_Fare", "each"),
}

HOUSEHOLD_LABELS = {
    "Price_Roller_Mealie_25kg": "Roller mealie meal (25 kg)",
    "Price_Breakfast_Mealie_25kg": "Breakfast mealie meal (25 kg)",
    "Price_Maize_Grain_20L": "Maize grain (20 L tin)",
    "Price_Tomatoes_1kg": "Tomatoes (1 kg)",
    "Price_Charcoal_50kg": "Charcoal (50 kg bag)",
    "Price_Bread": "Bread (loaf)",
    "Price_Paraffin_1L": "Paraffin (1 L)",
    "Price_Air_Fare": "Domestic air fare",
}


def _month_index(dates: pd.Series) -> pd.DatetimeIndex:
    """Normalise any day-of-month to month start (fixes zambia_raw date drift)."""
    return pd.DatetimeIndex(dates.dt.to_period("M").dt.to_timestamp())


def load_fuel(path: str = FUEL_PATH) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["Date"] = pd.to_datetime(df["Date"], format="%d-%b-%y")
    df.index = _month_index(df["Date"])
    df = df.drop(columns="Date").rename(columns={
        "Dollar": "USD_ZMW",
        "Crude_oil_Brent": "Brent",
        "Crude_oil_Dubai": "Dubai",
        "Inflation": "Inflation_fuelcsv",
    })
    return df.sort_index()


def load_zambia_raw(path: str = RAW_PATH) -> pd.DataFrame:
    df = pd.read_csv(path)
    dates = pd.to_datetime(df["Date"], format="%m/%d/%Y")
    df = df.drop(columns="Date").apply(pd.to_numeric, errors="coerce")
    df.index = _month_index(dates)
    df = df[~df.index.duplicated(keep="last")].sort_index()
    keep = {
        "Inflation_total": "Infl_Headline_raw",
        "Food_Inflation": "Infl_Food_raw",
        "Non-Food_Inflation": "Infl_NonFood_raw",
        "Monthly_Inflation": "MoM_Headline_raw",
        "Food_Monthly_Inflation": "MoM_Food_raw",
        "Non_Food_Monthly_Inflation": "MoM_NonFood_raw",
        "Copper": "Copper",
        "Cobalt": "Cobalt",
        "Maize": "Maize_World",
        "Average Lending Rate": "Lending_Rate",
        "Weighted Interbank Rate": "Interbank_Rate",
        "USD": "USD_ZMW_raw",
        "ZAR": "ZAR_ZMW",
        "91 days": "TBill_91d",
    }
    return df[list(keep)].rename(columns=keep)


def load_zamstats(path: str = ZAMSTATS_PATH) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["period"])
    # Keep the newest bulletin when the same observation was published more than once
    return df.sort_values("source_bulletin")


def zamstats_wide(zs: pd.DataFrame, dataset: str, categories=None, unit=None,
                  measure=None, indicator=None) -> pd.DataFrame:
    s = zs[zs["dataset"] == dataset]
    if categories is not None:
        s = s[s["category"].isin(categories)]
    if unit is not None:
        s = s[s["unit"] == unit]
    if measure is not None:
        s = s[s["measure"] == measure]
    if indicator is not None:
        s = s[s["indicator"] == indicator]
    s = s.drop_duplicates(["category", "period"], keep="last")
    wide = s.pivot(index="period", columns="category", values="value")
    wide.index = _month_index(wide.index.to_series())
    return wide.sort_index()


def _chain_index(level: pd.Series, mom_pct: pd.Series) -> pd.Series:
    """Extend an index level series backwards/forwards using m/m % changes."""
    idx = level.index.union(mom_pct.index)
    level = level.reindex(idx)
    mom = mom_pct.reindex(idx)
    out = level.copy()
    first = level.first_valid_index()
    if first is None:
        return out
    # backwards: L_{t-1} = L_t / (1 + m_t)
    pos = idx.get_loc(first)
    for i in range(pos - 1, -1, -1):
        m = mom.iloc[i + 1]
        if pd.isna(m) or pd.isna(out.iloc[i + 1]):
            break
        out.iloc[i] = out.iloc[i + 1] / (1 + m / 100)
    # forwards fill of interior/trailing gaps
    for i in range(pos + 1, len(idx)):
        if pd.isna(out.iloc[i]) and not pd.isna(out.iloc[i - 1]) and not pd.isna(mom.iloc[i]):
            out.iloc[i] = out.iloc[i - 1] * (1 + mom.iloc[i] / 100)
    return out


def build_panel(fuel_path=FUEL_PATH, raw_path=RAW_PATH, zamstats_path=ZAMSTATS_PATH) -> pd.DataFrame:
    fuel = load_fuel(fuel_path)
    raw = load_zambia_raw(raw_path)
    zs = load_zamstats(zamstats_path)

    end = max(fuel.index.max(), raw.index.max())
    idx = pd.date_range(START, end, freq="MS")
    p = pd.DataFrame(index=idx)
    p.index.name = "Date"

    p = p.join(fuel).join(raw)
    p["USD_ZMW"] = p["USD_ZMW"].fillna(p["USD_ZMW_raw"])

    # ── Inflation (official) ────────────────────────────────────────────────
    ann = zamstats_wide(zs, "inflation_annual", ["All Items", "Food", "Non-Food"])
    cpi_ann = zamstats_wide(zs, "cpi_annual")
    mom = zamstats_wide(zs, "inflation_monthly", ["All Items", "Food", "Non-Food"])
    nat = zamstats_wide(zs, "cpi_national", ["All Items", "Food", "Non-Food"])

    headline = p["Infl_Headline_raw"].copy()
    for extra in (ann.get("All Items"), cpi_ann.get("Annual inflation rate"),
                  cpi_ann.get("All Items")):
        if extra is not None:
            headline = headline.fillna(extra.reindex(idx))
    p["Inflation"] = headline.fillna(p["Inflation_fuelcsv"])
    p["Inflation_Food"] = p["Infl_Food_raw"].fillna(ann.get("Food", pd.Series(dtype=float)).reindex(idx))
    p["Inflation_NonFood"] = p["Infl_NonFood_raw"].fillna(
        ann.get("Non-Food", pd.Series(dtype=float)).reindex(idx))

    for key, col in [("All Items", "Headline"), ("Food", "Food"), ("Non-Food", "NonFood")]:
        m = p[f"MoM_{col}_raw"].fillna(mom.get(key, pd.Series(dtype=float)).reindex(idx))
        lvl = nat.get(key, pd.Series(dtype=float)).reindex(idx)
        m = m.fillna((np.log(lvl).diff() * 100))
        p[f"MoM_{col}"] = m
        p[f"CPI_{col}"] = _chain_index(lvl, m).reindex(idx)

    # ── CPI divisions ───────────────────────────────────────────────────────
    div = zamstats_wide(zs, "cpi_division", list(CPI_DIVISIONS))
    p = p.join(div.rename(columns=CPI_DIVISIONS).reindex(idx))
    contrib = zamstats_wide(zs, "inflation_contribution",
                            ["Transport", "Food & Non-Alcoholic Beverages",
                             "Housing, Water, Electricity, Gas & Other Fuels"])
    p["Contrib_Transport"] = contrib.get("Transport", pd.Series(dtype=float)).reindex(idx)
    p["Contrib_Food"] = contrib.get("Food & Non-Alcoholic Beverages", pd.Series(dtype=float)).reindex(idx)
    p["Contrib_Housing_Fuels"] = contrib.get(
        "Housing, Water, Electricity, Gas & Other Fuels", pd.Series(dtype=float)).reindex(idx)

    # ── Household prices ────────────────────────────────────────────────────
    for item, (col, unit) in HOUSEHOLD_ITEMS.items():
        w = zamstats_wide(zs, "national_avg_prices", [item], measure=unit)
        p[col] = w.get(item, pd.Series(dtype=float)).reindex(idx)

    # ── Trade (USD million; ZMW history converted at the monthly USD/ZMW rate) ─
    def trade_usd(dataset: str) -> pd.DataFrame:
        zmw = zamstats_wide(zs, dataset, unit="ZMW million").reindex(idx)
        usd = zamstats_wide(zs, dataset, unit="USD million").reindex(idx)
        return zmw.div(p["USD_ZMW"], axis=0).combine_first(usd)

    imp = trade_usd("imports_by_category")
    for cat in ["Capital Goods", "Consumer Goods", "Intermediate Goods", "Raw Materials", "Total"]:
        p[f"Imports_{cat.split()[0]}"] = imp.get(cat, pd.Series(np.nan, index=idx))
    tb = trade_usd("trade_balance_monthly")
    p["Exports"] = tb.get("Exports", pd.Series(np.nan, index=idx))
    p["Trade_Balance"] = tb.get("Trade Balance", pd.Series(np.nan, index=idx))

    p = p.drop(columns=[c for c in p.columns if c.endswith("_raw")])
    p = add_derived(p)
    p["Activity_Index"] = activity_index(p)
    return p


def dlog(s: pd.Series) -> pd.Series:
    return np.log(s.where(s > 0)).diff() * 100


def add_derived(p: pd.DataFrame) -> pd.DataFrame:
    p = p.copy()
    p["Fuel"] = p[["Petrol", "Diesel"]].mean(axis=1)
    p["Brent_ZMW"] = p["Brent"] * p["USD_ZMW"]
    for c in ["Petrol", "Diesel", "Fuel", "Brent", "USD_ZMW", "Brent_ZMW", "Maize_World", "Copper"]:
        p[f"dl_{c}"] = dlog(p[c])
    p["Real_Lending_Rate"] = p["Lending_Rate"] - p["Inflation"]
    return p


def activity_index(p: pd.DataFrame, min_obs: int = 36) -> pd.Series:
    """Composite activity proxy (no monthly GDP for Zambia in the data).

    First principal component of standardised:
      * 12m log growth of capital + intermediate goods imports (investment/production)
      * 12m log growth of consumer goods imports (household demand)
      * 12m log growth of copper price (export earnings / mining)
      * negative real lending rate (financing conditions)
    Imports are 3-month averaged to remove lumpiness. Scaled to mean 0, sd 1,
    signed so that higher = stronger activity.
    """
    prod = (p["Imports_Capital"] + p["Imports_Intermediate"]).rolling(3).mean()
    cons = p["Imports_Consumer"].rolling(3).mean()
    comps = pd.DataFrame({
        "prod_imports": np.log(prod).diff(12),
        "cons_imports": np.log(cons).diff(12),
        "copper": np.log(p["Copper"]).diff(12),
        "neg_real_rate": -p["Real_Lending_Rate"],
    }, index=p.index)
    valid = comps.dropna()
    if len(valid) < min_obs:
        return pd.Series(np.nan, index=p.index)
    z = (valid - valid.mean()) / valid.std()
    _, _, vt = np.linalg.svd(z.values, full_matrices=False)
    w = vt[0]
    if w[0] < 0:  # orient so import growth loads positively
        w = -w
    pc = z.values @ w
    pc = (pc - pc.mean()) / pc.std(ddof=1)
    return pd.Series(pc, index=valid.index).reindex(p.index)


def activity_loadings(p: pd.DataFrame) -> pd.Series:
    """Correlation of each component with the activity index (for display)."""
    prod = (p["Imports_Capital"] + p["Imports_Intermediate"]).rolling(3).mean()
    cons = p["Imports_Consumer"].rolling(3).mean()
    comps = pd.DataFrame({
        "Capital+intermediate imports (12m growth)": np.log(prod).diff(12),
        "Consumer imports (12m growth)": np.log(cons).diff(12),
        "Copper price (12m growth)": np.log(p["Copper"]).diff(12),
        "Real lending rate (inverted)": -p["Real_Lending_Rate"],
    })
    return comps.corrwith(p["Activity_Index"]).round(2)
