"""
app.py  -  Streamlit demo

    streamlit run app.py

Three tabs:
  1. Predict   : enter a shipment -> predicted time, range, late-risk, actions
  2. Results   : model comparison, leakage check, risk-tier validation, impact simulation
  3. About     : how it works + honest limitations
"""

import json
from pathlib import Path
import sys

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from config import OUTPUTS_DIR, ROUTE_TYPES, VIZ_DIR  # noqa: E402
from predict import DEFAULT_BUNDLE, WEATHER_TYPES, load_bundle, predict_shipment  # noqa: E402

st.set_page_config(page_title="Logistics Delivery Predictor", page_icon="🚚", layout="wide")


@st.cache_resource(show_spinner="Preparing the model (first launch only, about a minute)...")
def get_bundle():
    """Load the saved model. A pickled model is only safe under the SAME scikit-learn
    version that saved it, so if the file is missing or was saved by a different
    version, quickly retrain instead of crashing (this matters on cloud hosting)."""
    import sklearn
    try:
        bundle = load_bundle(DEFAULT_BUNDLE)
        if bundle.get("metadata", {}).get("sklearn_version") == sklearn.__version__:
            return bundle
    except Exception:
        pass
    from main import run
    run("nonlinear", 10000, quick=True)
    return load_bundle(DEFAULT_BUNDLE)


@st.cache_data
def get_summary():
    path = OUTPUTS_DIR / "latest_summary.json"
    return json.loads(path.read_text()) if path.exists() else None


st.title("🚚 Logistics Delivery Performance Predictor")
st.caption("Predicts delivery time and the chance of a late delivery from information "
           "available at dispatch. Trained on SYNTHETIC data - a portfolio project, "
           "not a production system.")

bundle, summary = get_bundle(), get_summary()
tab_predict, tab_results, tab_about = st.tabs(["🔮 Predict", "📊 Results", "ℹ️ About"])

# ---------------------------------------------------------------- Predict
with tab_predict:
    st.subheader("Describe the shipment")
    c1, c2, c3 = st.columns(3)
    with c1:
        route = st.selectbox("Route type", ROUTE_TYPES)
        distance = st.number_input("Distance (km)", 0.5, 400.0, 35.0, 1.0)
        stops = st.number_input("Number of stops", 1, 30, 4)
    with c2:
        volume = st.number_input("Shipment volume (load units)", 0.5, 80.0, 10.0, 0.5)
        hour = st.slider("Dispatch hour", 0, 23, 8)
        day = st.selectbox("Day of week", range(7),
                           format_func=lambda d: ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"][d])
    with c3:
        weather = st.selectbox("Weather forecast", WEATHER_TYPES)
        traffic = st.slider("Expected traffic (0 = free, 10 = gridlock)", 0.0, 10.0, 5.0, 0.5)

    if st.button("Predict", type="primary"):
        try:
            out = predict_shipment(bundle, {
                "route_type": route, "distance_km": distance, "number_of_stops": stops,
                "shipment_volume": volume, "dispatch_hour": hour, "day_of_week": day,
                "weather": weather, "traffic_index": traffic})
        except ValueError as err:
            st.error(str(err))
        else:
            m1, m2, m3 = st.columns(3)
            m1.metric("Predicted delivery time", f"{out['predicted_minutes']:.0f} min",
                      f"likely {out['range_low']:.0f}-{out['range_high']:.0f} "
                      f"({out['interval_coverage']:.0%} range)", delta_color="off")
            m2.metric("Chance of being late", f"{out['p_late']:.0%}")
            m3.metric("Risk level", out["risk_tier"])
            icon = {"High Risk": "🔴", "Medium Risk": "🟠", "Low Risk": "🟢"}[out["risk_tier"]]
            st.info(f"{icon} **Recommended action:** {out['actions']}")
            for w in out["warnings"]:
                st.warning(w)

# ---------------------------------------------------------------- Results
with tab_results:
    if not summary:
        st.info("Run `python main.py` to generate results.")
    else:
        k = summary["kpis"]
        st.subheader(f"Run: {summary['scenario']} data, {summary['n_records']:,} shipments")
        a, b, c, d = st.columns(4)
        a.metric("Best model (by CV)", summary["best_model"])
        b.metric("Test MAE", f"{summary['best_test_metrics']['Test_MAE']:.1f} min")
        c.metric("Test R²", f"{summary['best_test_metrics']['Test_R2']:.3f}")
        d.metric("On-time rate", f"{k['on_time_rate_pct']:.1f}%")

        run_viz = VIZ_DIR / f"{summary['scenario']}_{summary['n_records']}"
        st.markdown("#### Model comparison (5-fold cross-validation)")
        st.dataframe(pd.DataFrame(summary["cv_table"])[["Model", "CV_MAE", "CV_MAE_std", "CV_R2"]],
                     hide_index=True)
        if (run_viz / "model_comparison.png").exists():
            st.image(str(run_viz / "model_comparison.png"))

        st.markdown("#### Leakage check")
        st.caption("Same models with and without `delay_minutes` and `fuel_cost`, which are only "
                   "known AFTER the trip. The leaky version looks better but cannot be used at dispatch.")
        if (run_viz / "leakage_comparison.png").exists():
            st.image(str(run_viz / "leakage_comparison.png"))

        st.markdown("#### Does the risk flag work? (held-out test set)")
        st.dataframe(pd.DataFrame(summary["tier_validation"]), hide_index=True)
        if (run_viz / "risk_routes.png").exists():
            st.image(str(run_viz / "risk_routes.png"), width=520)

        st.markdown("#### Simulated business impact")
        cost = summary["costs_assumed"]
        st.caption(f"ASSUMED (not real) costs: late delivery = {cost['cost_late']:.0f}, "
                   f"intervention = {cost['cost_intervention']:.0f}, "
                   f"intervention success rate = {cost['success_rate']:.0%}.")
        st.dataframe(pd.DataFrame(summary["impact"]), hide_index=True)

        st.markdown("#### What drives delivery time?")
        if (run_viz / "feature_importance.png").exists():
            st.image(str(run_viz / "feature_importance.png"), width=620)

# ---------------------------------------------------------------- About
with tab_about:
    st.markdown("""
**Pipeline:** synthetic data -> validate -> split 80/20 -> sklearn Pipeline (impute, scale,
one-hot) -> cross-validate 5 models -> pick best by CV -> test once -> late-risk classifier ->
cost-based threshold -> recommendations.

**Honest limitations**
- The data is synthetic, so scores show the pipeline works, not real-world accuracy.
- Weather/traffic are modelled as forecasts, with built-in forecast errors.
- Business costs in the simulation are assumptions, not measurements.
- The model has not been validated on real operational data.
""")
