import numpy as np
import pandas as pd

def _classify(score: float) -> str:
    if score < 34:
        return "🟢 Low"
    elif score < 67:
        return "🟡 Medium"
    return "🔴 High"


def compute_risk_scores(df: pd.DataFrame) -> dict:
    recent = df.tail(6)

    # Currency Risk: based on Dollar trend
    dollar_trend = (recent["Dollar"].iloc[-1] - recent["Dollar"].iloc[0]) / recent["Dollar"].iloc[0] * 100
    currency_score = min(100, max(0, 50 + dollar_trend * 3))

    # Inflation Risk
    avg_inflation = recent["Inflation"].mean()
    inflation_score = min(100, max(0, avg_inflation * 3.5))

    # Oil Supply Risk: Brent volatility
    brent_vol = recent["Crude_oil_Brent"].std() / recent["Crude_oil_Brent"].mean() * 100
    brent_trend = (recent["Crude_oil_Brent"].iloc[-1] - recent["Crude_oil_Brent"].iloc[0]) / recent["Crude_oil_Brent"].iloc[0] * 100
    oil_supply_score = min(100, max(0, 30 + brent_vol * 2 + brent_trend))

    # Geopolitical Risk: combined Brent spike + Dollar weakening
    geopolitical_score = min(100, max(0, (brent_trend * 1.5 + dollar_trend * 1.5 + 30)))

    # Volatility Risk: Petrol price volatility
    petrol_vol = recent["Petrol"].std() / recent["Petrol"].mean() * 100
    volatility_score = min(100, max(0, petrol_vol * 5 + 20))

    scores = {
        "Currency": round(currency_score, 1),
        "Inflation": round(inflation_score, 1),
        "Oil Supply": round(oil_supply_score, 1),
        "Geopolitical": round(geopolitical_score, 1),
        "Volatility": round(volatility_score, 1),
    }

    classifications = {k: _classify(v) for k, v in scores.items()}

    return {"scores": scores, "classifications": classifications}


def generate_narrative(df: pd.DataFrame, risk_result: dict, shocks: dict = None) -> str: # type: ignore
    recent = df.tail(3)
    dollar_now = recent["Dollar"].iloc[-1]
    brent_now = recent["Crude_oil_Brent"].iloc[-1]
    petrol_now = recent["Petrol"].iloc[-1]
    diesel_now = recent["Diesel"].iloc[-1]
    infl_now = recent["Inflation"].iloc[-1]

    if shocks:
        dollar_now *= (1 + shocks.get("dollar_pct", 0) / 100)
        brent_now *= (1 + shocks.get("brent_pct", 0) / 100)

    dollar_trend_word = "weakening" if df["Dollar"].pct_change().tail(3).mean() > 0.01 else "stable"
    brent_trend_word = "rising" if df["Crude_oil_Brent"].pct_change().tail(3).mean() > 0.01 else "easing"

    scores = risk_result["scores"]
    dominant_risk = max(scores, key=scores.get)
    dominant_score = scores[dominant_risk]

    lines = [
        f"**Market Conditions as of {df['Date'].iloc[-1].strftime('%B %Y')}**",
        "",
        f"The Zambian Kwacha is currently {dollar_trend_word} against the US Dollar "
        f"(USD/ZMW ≈ {dollar_now:.2f}), while Brent crude is {brent_trend_word} "
        f"at approximately ${brent_now:.1f}/barrel.",
        "",
        f"Fuel retail prices stand at **ZMW {petrol_now:,.0f}/litre** (Petrol) and "
        f"**ZMW {diesel_now:,.0f}/litre** (Diesel). Inflation is at **{infl_now:.1f}%**.",
        "",
        f"The dominant market risk is **{dominant_risk} Risk** "
        f"(score: {dominant_score:.0f}/100).",
    ]

    if scores["Currency"] > 60:
        lines.append(
            "\n⚠️ **Currency pressure** is significant. Rising USD/ZMW exchange rates "
            "directly increase import costs for fuel, amplifying consumer price pressures."
        )
    if scores["Inflation"] > 60:
        lines.append(
            "\n⚠️ **High inflation** is reducing household purchasing power, making fuel "
            "price increases especially burdensome for low-income consumers."
        )
    if scores["Oil Supply"] > 60:
        lines.append(
            "\n⚠️ **Oil supply uncertainty** is elevated. Brent crude volatility suggests "
            "potential for further price spikes, particularly for import-dependent economies like Zambia."
        )
    if scores["Geopolitical"] > 60:
        lines.append(
            "\n⚠️ **Geopolitical tensions** are contributing to market uncertainty, "
            "with potential disruptions to global oil supply chains."
        )

    return "\n".join(lines)


def policy_implications(risk_result: dict) -> list:
    scores = risk_result["scores"]
    implications = []

    if scores["Currency"] > 50:
        implications.append({
            "category": "Exchange Rate Policy",
            "finding": "Elevated currency risk",
            "action": "Consider forex stabilisation interventions or hedging mechanisms to reduce import cost volatility.",
            "urgency": "High" if scores["Currency"] > 67 else "Medium"
        })

    if scores["Inflation"] > 50:
        implications.append({
            "category": "Subsidy Policy",
            "finding": "High inflation environment",
            "action": "Review fuel subsidy structures. Targeted subsidies for vulnerable populations may be warranted.",
            "urgency": "High" if scores["Inflation"] > 67 else "Medium"
        })

    if scores["Oil Supply"] > 50:
        implications.append({
            "category": "Energy Security",
            "finding": "Oil supply risk elevated",
            "action": "Increase strategic fuel reserves. Explore diversification of crude oil suppliers.",
            "urgency": "High" if scores["Oil Supply"] > 67 else "Medium"
        })

    if scores["Volatility"] > 50:
        implications.append({
            "category": "Price Stabilisation",
            "finding": "High fuel price volatility",
            "action": "Implement price smoothing mechanisms or fuel price stabilisation fund.",
            "urgency": "Medium"
        })

    implications.append({
        "category": "Import Dependency",
        "finding": "Zambia remains heavily import-dependent for refined fuel",
        "action": "Invest in domestic refining capacity or regional supply agreements to reduce external price exposure.",
        "urgency": "Long-term"
    })

    return implications


def investor_insights(df: pd.DataFrame, risk_result: dict) -> list:
    scores = risk_result["scores"]
    petrol_trend = df["Petrol"].pct_change().tail(6).mean() * 100
    dollar_corr = df["Dollar"].corr(df["Petrol"])

    insights = [
        {
            "sector": "Logistics & Transport",
            "assessment": "High exposure" if scores["Volatility"] > 60 else "Moderate exposure",
            "detail": f"Fuel cost volatility ({scores['Volatility']:.0f}/100) creates significant operating cost uncertainty for transport-intensive businesses.",
            "recommendation": "Hedge fuel costs or build price contingency buffers into contracts."
        },
        {
            "sector": "Energy Retail",
            "assessment": "Margin pressure" if scores["Currency"] > 55 else "Stable margins",
            "detail": f"USD/ZMW correlation with Petrol prices is {dollar_corr:.2f}. Currency depreciation directly compresses local margins.",
            "recommendation": "USD revenue streams or foreign currency borrowing can provide natural hedges."
        },
        {
            "sector": "Consumer Goods / FMCG",
            "assessment": "Inflationary pass-through risk",
            "detail": f"With inflation at elevated levels, rising fuel prices will cascade into distribution and input costs.",
            "recommendation": "Build supply chain resilience and consider local sourcing to reduce transport dependency."
        },
        {
            "sector": "Agricultural Sector",
            "assessment": "High vulnerability",
            "detail": "Diesel is critical for farming machinery, irrigation, and rural transport. Diesel price trends are a key risk.",
            "recommendation": "Government and investors should consider diesel subsidy ring-fencing for agricultural use."
        },
    ]
    return insights