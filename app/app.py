"""Interactive Streamlit demo.

Tabs:
  1. Fleet overview      — KPI cards, cost exposure, regional risk heatmap
  2. Durability forecast — live VIN simulator -> remaining-life prediction
  3. Complaint triage    — paste a complaint; model returns ranked components
  4. Survival curves     — per-component S(t) and 90/180/365-day hazard
  5. ROI                 — proactive vs reactive maintenance economics

The app loads trained artifacts from ./models. If they are missing it offers a
single-click button to train them on the fly using a smaller synthetic batch.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.complaints import ComplaintClassifier
from src.config import COMPONENT_COST, COMPONENTS, CONFIG, DOWNTIME_COST_PER_DAY, MODELS_DIR, RAW_DIR
from src.data_generator import build_all
from src.durability import DurabilityForecaster, build_durability_features
from src.survival import SurvivalAnalyzer


# ---------------------------------------------------------------------------
# Streamlit configuration
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Vehicle Durability & Predictive Maintenance",
    page_icon="⚙",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ---------------------------------------------------------------------------
# Caching layer — artifacts are heavy; loaders are I/O bound. `cache_resource`
# pins them in the Streamlit server's memory across reruns.
# ---------------------------------------------------------------------------

@st.cache_resource(show_spinner=False)
def load_artifacts():
    """Load models + raw data; returns None for any artifact still missing."""
    paths = {
        "durability": MODELS_DIR / "durability.joblib",
        "complaints": MODELS_DIR / "complaints.joblib",
        "survival":   MODELS_DIR / "survival.joblib",
    }
    state = {
        "durability": DurabilityForecaster.load() if paths["durability"].exists() else None,
        "complaints": ComplaintClassifier.load() if paths["complaints"].exists() else None,
        "survival":   SurvivalAnalyzer.load() if paths["survival"].exists() else None,
        "raw":        None,
    }
    raw_ok = all((RAW_DIR / f"{n}.csv").exists() for n in ["vehicles", "telemetry", "failures", "complaints"])
    if raw_ok:
        state["raw"] = {
            "vehicles":   pd.read_csv(RAW_DIR / "vehicles.csv"),
            "telemetry":  pd.read_csv(RAW_DIR / "telemetry.csv"),
            "failures":   pd.read_csv(RAW_DIR / "failures.csv"),
            "complaints": pd.read_csv(RAW_DIR / "complaints.csv"),
        }
    return state


def quick_train():
    """Train every model on a compact dataset suitable for the demo.

    Designed to finish in under ~60 seconds on a laptop CPU. Tuned-down
    hyperparameters keep the artifacts small enough to ship.
    """
    CONFIG.data.n_vehicles = 3000
    CONFIG.data.telemetry_days = 90
    CONFIG.data.complaint_samples_per_class = 300

    with st.status("Generating synthetic dataset...", expanded=False) as status:
        raw = build_all(write=True)
        status.update(label=f"Data ready: {len(raw['vehicles']):,} vehicles", state="running")

        status.update(label="Training durability forecaster...", state="running")
        X, y = build_durability_features(raw["failures"], raw["vehicles"], raw["telemetry"])
        dur = DurabilityForecaster()
        dur.fit(X, y)
        dur.save()

        status.update(label="Training complaint classifier...", state="running")
        clf = ComplaintClassifier()
        clf.fit(raw["complaints"])
        clf.save()

        status.update(label="Fitting survival models...", state="running")
        surv = SurvivalAnalyzer()
        surv.fit(raw["failures"])
        surv.save()

        status.update(label="All models trained.", state="complete")

    load_artifacts.clear()


# ---------------------------------------------------------------------------
# Sidebar — global controls
# ---------------------------------------------------------------------------

st.sidebar.title("Predictive Maintenance")
st.sidebar.caption("Vehicle durability forecasting demo")
artifacts = load_artifacts()

missing = [k for k in ["durability", "complaints", "survival"] if artifacts[k] is None]
if missing:
    st.sidebar.warning(f"Missing models: {', '.join(missing)}")
    if st.sidebar.button("Train models now", type="primary"):
        quick_train()
        st.rerun()
else:
    st.sidebar.success("All models loaded.")

st.sidebar.divider()
view = st.sidebar.radio(
    "View",
    ["Fleet overview", "Durability forecast", "Complaint triage", "Survival curves", "ROI"],
    index=0,
)
st.sidebar.divider()
st.sidebar.caption(f"Models dir: `{MODELS_DIR.relative_to(ROOT)}`")
st.sidebar.caption(f"Data dir:   `{RAW_DIR.relative_to(ROOT)}`")


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def _kpi_card(col, label: str, value: str, delta: str | None = None):
    with col:
        st.metric(label=label, value=value, delta=delta)


def _formatted_usd(x: float) -> str:
    if x >= 1e9:
        return f"${x / 1e9:.2f}B"
    if x >= 1e6:
        return f"${x / 1e6:.1f}M"
    if x >= 1e3:
        return f"${x / 1e3:.0f}K"
    return f"${x:,.0f}"


def _compute_fleet_kpis(failures: pd.DataFrame) -> pd.DataFrame:
    f = failures.copy()
    f["unit_cost"] = f["component"].map(COMPONENT_COST)
    out = (
        f.groupby("component", as_index=False)
        .agg(
            at_risk=("vin", "count"),
            failures=("event_observed", "sum"),
            unit_cost=("unit_cost", "first"),
        )
    )
    out["reactive_cost"] = out["failures"] * out["unit_cost"]
    out["proactive_cost"] = out["reactive_cost"] * 0.55
    out["forecast_savings"] = out["reactive_cost"] - out["proactive_cost"]
    return out.sort_values("forecast_savings", ascending=False)


# ---------------------------------------------------------------------------
# View 1: Fleet overview
# ---------------------------------------------------------------------------

def view_overview():
    st.title("Fleet overview")
    if artifacts["raw"] is None:
        st.info("Generate data first using the **Train models now** button in the sidebar.")
        return

    failures = artifacts["raw"]["failures"]
    vehicles = artifacts["raw"]["vehicles"]

    kpis = _compute_fleet_kpis(failures)
    total_reactive = float(kpis["reactive_cost"].sum())
    total_savings = float(kpis["forecast_savings"].sum())

    cols = st.columns(4)
    _kpi_card(cols[0], "Fleet size", f"{len(vehicles):,}")
    _kpi_card(cols[1], "Observed failures", f"{int(failures['event_observed'].sum()):,}")
    _kpi_card(cols[2], "Reactive cost exposure", _formatted_usd(total_reactive))
    _kpi_card(cols[3], "Forecast savings", _formatted_usd(total_savings), delta="proactive vs reactive")

    st.divider()
    left, right = st.columns([3, 2])

    with left:
        st.subheader("Cost exposure by component")
        fig = px.bar(
            kpis.melt(id_vars="component", value_vars=["reactive_cost", "proactive_cost"]),
            x="component", y="value", color="variable",
            barmode="group",
            labels={"value": "USD", "component": "", "variable": ""},
        )
        fig.update_layout(legend=dict(orientation="h", y=-0.2), margin=dict(t=10, b=10))
        st.plotly_chart(fig, use_container_width=True)

    with right:
        st.subheader("Failures by region")
        # Failures already carry a `region` column from the generator; group
        # directly to avoid a name-collision merge.
        regional = (
            failures.groupby(["region", "component"], as_index=False)["event_observed"].sum()
        )
        fig = px.density_heatmap(
            regional, x="component", y="region", z="event_observed",
            color_continuous_scale="Reds",
            labels={"event_observed": "failures"},
        )
        fig.update_layout(margin=dict(t=10, b=10))
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Component KPI table")
    st.dataframe(
        kpis.assign(
            reactive_cost=kpis["reactive_cost"].map(_formatted_usd),
            proactive_cost=kpis["proactive_cost"].map(_formatted_usd),
            forecast_savings=kpis["forecast_savings"].map(_formatted_usd),
        ),
        use_container_width=True,
        hide_index=True,
    )


# ---------------------------------------------------------------------------
# View 2: Durability forecast
# ---------------------------------------------------------------------------

def view_durability():
    st.title("Durability forecast")
    st.caption("Predict remaining service life (days) for a target component on a given vehicle.")

    if artifacts["durability"] is None or artifacts["raw"] is None:
        st.warning("Train the durability model first.")
        return

    raw = artifacts["raw"]
    dur: DurabilityForecaster = artifacts["durability"]

    sample_vin = st.selectbox("Vehicle (VIN)", raw["vehicles"]["vin"].sample(80, random_state=1).tolist())
    component = st.selectbox("Component", COMPONENTS, index=0)

    c1, c2, c3 = st.columns(3)
    with c1:
        load = st.slider("Engine load (avg)", 0.0, 1.0, 0.45, 0.01)
    with c2:
        coolant = st.slider("Coolant temp (°C)", 70.0, 115.0, 92.0, 0.5)
    with c3:
        vibration = st.slider("Vibration (g)", 0.05, 0.6, 0.22, 0.01)

    if st.button("Forecast remaining life", type="primary"):
        v_row = raw["vehicles"].set_index("vin").loc[[sample_vin]].reset_index()
        tele = raw["telemetry"][raw["telemetry"]["vin"] == sample_vin].copy()
        if not tele.empty:
            # Apply user overrides to the most recent telemetry — gives a what-if knob.
            tele.loc[tele.index[-30:], "engine_load"] = load
            tele.loc[tele.index[-30:], "coolant_temp_c"] = coolant
            tele.loc[tele.index[-30:], "vibration_g"] = vibration

        synthetic_failure = pd.DataFrame([{
            "vin": sample_vin,
            "component": component,
            "duration_days": 0.0,
            "event_observed": 1,
            "region": v_row["region"].iloc[0],
            "fuel_type": v_row["fuel_type"].iloc[0],
            "drivetrain": v_row["drivetrain"].iloc[0],
            "model": v_row["model"].iloc[0],
            "model_year": v_row["model_year"].iloc[0],
        }])

        X, _ = build_durability_features(synthetic_failure, v_row, tele, observed_only=False)
        X = X.reindex(columns=dur.feature_names_, fill_value=0.0)
        eta_days = float(dur.predict(X)[0])

        st.metric(f"Estimated remaining life — {component}", f"{eta_days:,.0f} days")
        st.caption(f"≈ {eta_days / 30.0:.1f} months at current operating profile")

        st.subheader("Top feature contributors (model-wide)")
        st.bar_chart(dur.feature_importance(top_k=12).set_index("feature"))


# ---------------------------------------------------------------------------
# View 3: Complaint triage
# ---------------------------------------------------------------------------

def view_complaints():
    st.title("Complaint triage")
    st.caption("Classify a free-text complaint into the most likely component category.")

    if artifacts["complaints"] is None:
        st.warning("Train the complaint classifier first.")
        return

    clf: ComplaintClassifier = artifacts["complaints"]

    examples = [
        "transmission slips when shifting from second to third gear",
        "battery dies overnight even after a long drive",
        "grinding noise when applying the brakes",
        "coolant leaking from the water pump area",
    ]
    choice = st.selectbox("Or pick an example", ["(type your own)"] + examples)
    default = "" if choice == "(type your own)" else choice
    text = st.text_area("Customer complaint", value=default, height=110, placeholder="e.g. engine stalls at idle...")

    if st.button("Classify", type="primary") and text.strip():
        ranked = clf.top_k(text, k=5)
        df = pd.DataFrame(ranked, columns=["component", "probability"])
        st.subheader("Ranked components")
        fig = px.bar(df, x="probability", y="component", orientation="h", text_auto=".2%")
        fig.update_layout(yaxis=dict(autorange="reversed"), margin=dict(t=10, b=10))
        st.plotly_chart(fig, use_container_width=True)


# ---------------------------------------------------------------------------
# View 4: Survival curves
# ---------------------------------------------------------------------------

def view_survival():
    st.title("Survival curves")
    st.caption("Probability that a given component is still operational at time t.")

    if artifacts["survival"] is None:
        st.warning("Train the survival models first.")
        return

    surv: SurvivalAnalyzer = artifacts["survival"]
    selected = st.multiselect("Components", COMPONENTS, default=["engine", "transmission", "battery"])

    if not selected:
        st.info("Pick one or more components to plot.")
        return

    fig = go.Figure()
    summary_rows = []
    for comp in selected:
        curve = surv.survival_curve(comp)
        if curve.empty:
            continue
        fig.add_trace(go.Scatter(
            x=curve["t_days"], y=curve["survival"],
            name=comp, mode="lines",
        ))
        for horizon in (90, 180, 365):
            target = curve.iloc[(curve["t_days"] - horizon).abs().argsort().iloc[0]]
            summary_rows.append({
                "component": comp,
                "horizon_days": horizon,
                "P(failure within horizon)": 1.0 - float(target["survival"]),
            })

    fig.update_layout(
        xaxis_title="t (days)",
        yaxis_title="S(t) — survival probability",
        legend=dict(orientation="h", y=-0.2),
        margin=dict(t=10, b=10),
    )
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Hazard at fixed horizons")
    if summary_rows:
        st.dataframe(
            pd.DataFrame(summary_rows).pivot(
                index="component", columns="horizon_days", values="P(failure within horizon)"
            ).style.format("{:.1%}"),
            use_container_width=True,
        )


# ---------------------------------------------------------------------------
# View 5: ROI
# ---------------------------------------------------------------------------

def view_roi():
    st.title("Return on investment")
    st.caption("Compare proactive (predicted) and reactive maintenance economics.")

    if artifacts["raw"] is None:
        st.warning("Generate data first.")
        return

    fleet_size = st.number_input("Fleet size", min_value=100, max_value=200_000, value=CONFIG.data.fleet_size_for_roi, step=500)
    accuracy = st.slider("Forecast accuracy (recall on true failures)", 0.5, 0.99, 0.86, 0.01)
    avoid_downtime_days = st.slider("Avoided downtime per prevented failure (days)", 0, 14, 4)

    failures = artifacts["raw"]["failures"]
    kpis = _compute_fleet_kpis(failures)

    # Scale empirical failure rates to the user's hypothetical fleet size.
    sim_factor = fleet_size / max(len(artifacts["raw"]["vehicles"]), 1)
    sim = kpis.copy()
    sim[["at_risk", "failures", "reactive_cost", "proactive_cost"]] *= sim_factor
    sim["prevented_failures"] = sim["failures"] * accuracy
    sim["component_savings"] = sim["prevented_failures"] * sim["unit_cost"] * 0.45
    sim["downtime_savings"] = sim["prevented_failures"] * avoid_downtime_days * DOWNTIME_COST_PER_DAY
    sim["total_savings"] = sim["component_savings"] + sim["downtime_savings"]

    total = float(sim["total_savings"].sum())

    c1, c2, c3 = st.columns(3)
    _kpi_card(c1, "Annual savings (modelled)", _formatted_usd(total))
    _kpi_card(c2, "Avoided downtime (days)", f"{sim['prevented_failures'].sum() * avoid_downtime_days:,.0f}")
    _kpi_card(c3, "Prevented failures", f"{sim['prevented_failures'].sum():,.0f}")

    fig = px.bar(
        sim.sort_values("total_savings", ascending=True),
        x="total_savings", y="component", orientation="h",
        labels={"total_savings": "Modelled annual savings (USD)", "component": ""},
    )
    fig.update_layout(margin=dict(t=10, b=10))
    st.plotly_chart(fig, use_container_width=True)


# ---------------------------------------------------------------------------
# Router
# ---------------------------------------------------------------------------

if view == "Fleet overview":
    view_overview()
elif view == "Durability forecast":
    view_durability()
elif view == "Complaint triage":
    view_complaints()
elif view == "Survival curves":
    view_survival()
elif view == "ROI":
    view_roi()
