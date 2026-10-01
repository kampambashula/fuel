import os
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

from utils.macro_data import build_panel, load_fuel  # noqa: E402
from utils import transmission as T  # noqa: E402
from utils import inflation_forecast as F  # noqa: E402
from utils import fuel_scenarios as S  # noqa: E402


@pytest.fixture(scope="module")
def panel():
    return build_panel()


@pytest.fixture(scope="module")
def responses(panel):
    return T.estimate_responses(panel, include_household=True)


def test_panel_monthly_and_aligned(panel):
    assert panel.index.is_unique and panel.index.is_monotonic_increasing
    assert (panel.index.day == 1).all()
    assert len(panel) >= 180
    # zambia_raw date drift fixed: post-2019 rows line up with fuel.csv
    raw_post = panel.loc["2019":, "Copper"].notna().sum()
    assert raw_post >= 85
    fuel = load_fuel()
    assert np.allclose(panel.loc[fuel.index, "Petrol"], fuel["Petrol"])


def test_official_inflation_replaces_interpolated(panel):
    assert panel["Inflation"].notna().all()
    assert panel.loc["2011-01-01", "Inflation"] == pytest.approx(6.3)


def test_activity_index_standardised(panel):
    a = panel["Activity_Index"].dropna()
    assert len(a) > 90
    assert abs(a.mean()) < 1e-6 and a.std() == pytest.approx(1, abs=1e-6)


def test_decomposition_adds_up(panel):
    dec = T.decompose_fuel(panel)
    c = dec["components"]
    assert np.allclose(c["cost_driven"] + c["domestic"], c["actual"])
    assert 0 < dec["r2"] < 1


def test_local_projection_shape(panel):
    lp = T.local_projection(panel, "CPI_Headline", "dl_Fuel", "log", 12)
    assert list(lp["h"]) == list(range(13))
    assert np.isfinite(lp[["beta", "se", "lo90", "hi90"]].to_numpy()).all()
    assert (lp["lo90"] <= lp["beta"]).all() and (lp["beta"] <= lp["hi90"]).all()


def test_headline_pass_through_plausible(responses):
    hl = responses["typical"]["headline"].set_index("h")["beta"]
    # small and positive: 0-0.2% CPI per 1% pump-price hike within a year
    assert 0 < hl.loc[:12].max() < 0.2
    tr = responses["typical"]["transport"].set_index("h")["beta"]
    assert tr.loc[:3].max() > hl.loc[:3].max()  # transport reacts faster than headline


def test_scenario_monotonic_and_zero(panel, responses):
    peaks = []
    for s in (5, 10, 20):
        r = S.run_scenario(responses, panel, s, "typical")
        peaks.append(r["paths"]["headline"]["level"].abs().max())
    assert peaks[0] < peaks[1] < peaks[2]
    z = S.run_scenario(responses, panel, 0, "typical")
    assert max(d["level"].abs().max() for d in z["paths"].values()) == 0


def test_scenario_reversal_and_baseline(panel, responses):
    base = F.baseline_forecast(panel, h=13, n_sims=50)
    r = S.run_scenario(responses, panel, 10, 6, baseline=base)
    hv = r["headline_vs_baseline"]
    assert len(hv) == 13 and hv.notna().all().all()
    assert r["mode"] == "sustained"


def test_baseline_forecast_and_anchor(panel):
    fc = F.baseline_forecast(panel, h=12, n_sims=200)
    assert len(fc) == 12 and (fc["yoy_p10"] <= fc["yoy_p90"]).all()
    anchored = F.baseline_forecast(panel, h=12, anchor=7, n_sims=0)
    model = F.ARX().fit(panel.dropna(subset=["MoM_Headline"])).anchor(7)
    assert model.implied_annual_mean() == pytest.approx(7, abs=1e-6)
    assert abs(anchored["yoy"].iloc[-1] - 7) < abs(fc["yoy"].iloc[-1] - 7) + 1e-9


def test_var_runs(panel):
    v = T.run_var(panel, bands=False)
    assert v["cum_irf"]["Pump price"].iloc[0] == pytest.approx(1)
    fevd = v["fevd"]["Headline CPI"]
    assert np.allclose(fevd.sum(axis=1), 1)


PAGES = sorted(f for f in os.listdir(os.path.join(ROOT, "pages")) if f.endswith(".py"))


@pytest.mark.parametrize("page", ["app.py"] + [os.path.join("pages", p) for p in PAGES])
def test_streamlit_pages_render(page):
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(os.path.join(ROOT, page), default_timeout=600)
    at.run()
    assert not at.exception, [e.message for e in at.exception]
