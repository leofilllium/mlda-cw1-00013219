"""Page 4: interactive reef stress simulator and unmonitored site screening table."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.data_pipeline import CATEGORICAL_FEATURES, NUMERIC_FEATURES
from src.streamlit_utils import (
    get_experiment_results,
    get_processed_data,
    get_trained_models,
    inject_custom_css,
    render_sidebar_footer,
)

st.set_page_config(page_title="Reef Risk Simulator & Screening | Coral Bleaching ML", page_icon="🪸", layout="wide")
inject_custom_css()
render_sidebar_footer()

_, reef_df, unmon_df, _ = get_processed_data()
results = get_experiment_results()
champion_pipe, all_models = get_trained_models()

st.markdown(
    """
    <div class="section-banner">
        <h2>4. Real-Time Reef Stress Inference Simulator &amp; Unmonitored Site Screening</h2>
        <p>Simulate hypothetical coral reef environments across all five tuned classifiers, or filter and export the 529 unmonitored tropical marine sites ranked by conservation priority.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

tab_sim, tab_screen = st.tabs(["Real-Time 5-Model Reef Risk Simulator", "Unmonitored Tropical Reef Screening (n=529)"])

PRESETS = {
    "Custom Manual Configuration": None,
    "Equatorial Coral Triangle Atoll (e.g., Raja Ampat, ID)": {
        "abs_lat": 1.2, "hemisphere_north": 0, "air_temp_min": 28.4, "air_temp_max": 29.8,
        "wind_p50_mean": 7.5, "wind_p90_mean": 11.8, "wind_p50_std": 1.4, "precip_mean": 7.8,
        "precip_max": 12.2, "dry_months_count": 0, "n_species": 95, "shannon_diversity": 3.8,
        "nearest_airport_km": 68.0, "nearest_hub_km": 420.0, "nearest_airport_routes": 6,
        "airports_within_100km": 1, "in_mpa_flag": 0, "activity_clean": "dive", "difficulty_clean": "intermediate",
    },
    "Northern Red Sea Subtropical Reef (e.g., Sharm El Sheikh, EG)": {
        "abs_lat": 27.9, "hemisphere_north": 1, "air_temp_min": 21.5, "air_temp_max": 34.2,
        "wind_p50_mean": 15.2, "wind_p90_mean": 19.6, "wind_p50_std": 2.6, "precip_mean": 0.1,
        "precip_max": 0.4, "dry_months_count": 12, "n_species": 64, "shannon_diversity": 3.3,
        "nearest_airport_km": 14.0, "nearest_hub_km": 14.0, "nearest_airport_routes": 28,
        "airports_within_100km": 2, "in_mpa_flag": 1, "activity_clean": "dive", "difficulty_clean": "beginner",
    },
    "Andaman Sea Tropical Dive Hub (e.g., Phi Phi / Phuket, TH)": {
        "abs_lat": 7.7, "hemisphere_north": 1, "air_temp_min": 28.1, "air_temp_max": 30.3,
        "wind_p50_mean": 9.1, "wind_p90_mean": 14.4, "wind_p50_std": 2.9, "precip_mean": 6.4,
        "precip_max": 13.5, "dry_months_count": 2, "n_species": 72, "shannon_diversity": 3.5,
        "nearest_airport_km": 46.0, "nearest_hub_km": 46.0, "nearest_airport_routes": 48,
        "airports_within_100km": 3, "in_mpa_flag": 0, "activity_clean": "dive", "difficulty_clean": "beginner",
    },
    "Subtropical Pacific Island (e.g., Okinawa, JP)": {
        "abs_lat": 26.2, "hemisphere_north": 1, "air_temp_min": 18.2, "air_temp_max": 29.4,
        "wind_p50_mean": 13.8, "wind_p90_mean": 18.9, "wind_p50_std": 3.2, "precip_mean": 5.1,
        "precip_max": 9.8, "dry_months_count": 0, "n_species": 110, "shannon_diversity": 4.1,
        "nearest_airport_km": 18.0, "nearest_hub_km": 18.0, "nearest_airport_routes": 39,
        "airports_within_100km": 3, "in_mpa_flag": 0, "activity_clean": "dive", "difficulty_clean": "intermediate",
    },
}

with tab_sim:
    preset_name = st.selectbox("Load Benchmark Reef Scenario Preset (or customize sliders below)", list(PRESETS.keys()))
    p = PRESETS[preset_name] or {
        "abs_lat": 12.0, "hemisphere_north": 1, "air_temp_min": 26.0, "air_temp_max": 30.5,
        "wind_p50_mean": 11.5, "wind_p90_mean": 15.2, "wind_p50_std": 2.1, "precip_mean": 4.2,
        "precip_max": 8.5, "dry_months_count": 4, "n_species": 45, "shannon_diversity": 3.1,
        "nearest_airport_km": 35.0, "nearest_hub_km": 180.0, "nearest_airport_routes": 14,
        "airports_within_100km": 2, "in_mpa_flag": 0, "activity_clean": "dive", "difficulty_clean": "beginner",
    }

    col_in1, col_in2, col_out = st.columns([1.05, 1.05, 1.25])

    with col_in1:
        st.markdown("#### Geography & Atmospheric Climatology")
        abs_lat = st.slider("Absolute Latitude (° from Equator)", 0.0, 35.0, float(p["abs_lat"]), 0.2)
        hemi = st.radio("Hemisphere", [1, 0], index=0 if p["hemisphere_north"] == 1 else 1, format_func=lambda v: "Northern" if v == 1 else "Southern", horizontal=True)
        air_min = st.slider("Coldest-Month Mean Air Temp (°C)", 14.0, 31.0, float(p["air_temp_min"]), 0.2)
        air_max = st.slider("Warmest-Month Mean Air Temp (°C)", max(air_min + 0.3, 20.0), 37.0, float(max(p["air_temp_max"], air_min + 0.5)), 0.2)
        wind_p50 = st.slider("Annual Median Wind Speed (knots)", 3.0, 22.0, float(p["wind_p50_mean"]), 0.2)
        wind_p90 = st.slider("90th-Pct Gust Wind Speed (knots)", max(wind_p50 + 0.5, 5.0), 30.0, float(max(p["wind_p90_mean"], wind_p50 + 1.0)), 0.2)
        wind_std = st.slider("Monthly Wind Speed Std Dev (knots)", 0.3, 6.0, float(p["wind_p50_std"]), 0.1)
        precip_mean = st.slider("Mean Daily Precipitation (mm/day)", 0.0, 14.0, float(p["precip_mean"]), 0.2)
        dry_months = st.slider("Dry Months per Year (<1 mm/day)", 0, 12, int(p["dry_months_count"]))

    with col_in2:
        st.markdown("#### Biodiversity, Aviation & Site Context")
        n_species = st.slider("Observed Marine Species Richness (5 km)", 1, 400, int(p["n_species"]))
        shannon = st.slider("Marine Shannon Diversity Index (H')", 0.0, 5.5, float(p["shannon_diversity"]), 0.1)
        near_air_km = st.slider("Distance to Nearest Commercial Airport (km)", 1.0, 500.0, float(p["nearest_airport_km"]), 2.0)
        near_hub_km = st.slider("Distance to Nearest Major Hub ≥20 routes (km)", near_air_km, 2500.0, float(max(p["nearest_hub_km"], near_air_km)), 10.0)
        near_routes = st.slider("Direct Routes at Nearest Airport", 1, 150, int(p["nearest_airport_routes"]))
        air_100km = st.slider("Commercial Airports Within 100 km", 0, 12, int(p["airports_within_100km"]))
        in_mpa = st.checkbox("Site Lies Inside a Marine Protected Area (MPA)", value=bool(p["in_mpa_flag"]))
        activity = st.selectbox("Primary Activity", ["dive", "surf", "kite", "other_subsurface"], index=["dive", "surf", "kite", "other_subsurface"].index(p["activity_clean"]))
        difficulty = st.selectbox("Site Difficulty", ["beginner", "intermediate", "advanced_expert", "unknown"], index=["beginner", "intermediate", "advanced_expert", "unknown"].index(p["difficulty_clean"]))

    # Build a single-row dataframe matching the model input columns
    air_mean = (air_min + air_max) / 2.0
    air_range = max(0.1, air_max - air_min)
    air_std = air_range / 2.85  # rough sinusoidal monthly SD
    precip_max = max(precip_mean * 1.8, p["precip_max"])
    total_obs = n_species * 2.5

    row_dict = {
        "abs_lat": abs_lat,
        "hemisphere_north": hemi,
        "dist_from_country_centroid_km": float(reef_df["dist_from_country_centroid_km"].median()),
        "best_months_count": 8,
        "peak_season_sin": 0.0,
        "peak_season_cos": 0.0,
        "in_mpa_flag": int(in_mpa),
        "n_dive_types": 1 if activity == "dive" else 0,
        "wind_p50_mean": wind_p50,
        "wind_p50_max": wind_p50 + 1.5 * wind_std,
        "wind_p50_std": wind_std,
        "wind_p90_mean": wind_p90,
        "wind_gust_ratio": wind_p90 / (wind_p50 + 0.1),
        "wind_seasonality_cv": wind_std / (wind_p50 + 0.1),
        "air_temp_mean": air_mean,
        "air_temp_min": air_min,
        "air_temp_max": air_max,
        "air_temp_std": air_std,
        "air_temp_range": air_range,
        "precip_mean": precip_mean,
        "precip_max": precip_max,
        "precip_concentration": precip_max / (precip_mean + 0.05),
        "dry_months_count": dry_months,
        "thermal_wind_stress_idx": air_max / (wind_p50 + 1.0),
        "log_species_richness": math.log1p(n_species),
        "log_total_obs": math.log1p(total_obs),
        "shannon_diversity": shannon,
        "pielou_evenness": shannon / math.log(max(2, n_species)),
        "reef_indicator_ratio": 0.18,
        "megafauna_present": 1.0 if n_species >= 30 else 0.0,
        "modern_obs_span_yr": 20.0,
        "log_nearest_airport_km": math.log1p(near_air_km),
        "log_nearest_hub_km": math.log1p(near_hub_km),
        "log_nearest_airport_routes": math.log1p(near_routes),
        "airports_within_100km": air_100km,
        "tourism_accessibility_idx": math.log1p(near_routes) / math.log1p(near_air_km + 1.0),
        "has_climate_data": 1,
        "has_species_data": 1,
        "has_best_months": 1,
        "activity_clean": activity,
        "difficulty_clean": difficulty,
    }
    X_sim = pd.DataFrame([row_dict])[NUMERIC_FEATURES + CATEGORICAL_FEATURES]

    champ_prob = float(champion_pipe.predict_proba(X_sim)[0, 1])
    model_preds = {mname: float(pipe.predict_proba(X_sim)[0, 1]) for mname, pipe in all_models.items()}

    with col_out:
        st.markdown("#### Real-Time Multi-Model Risk Assessment")
        tier = "HIGH RISK" if champ_prob >= 0.65 else ("MODERATE RISK" if champ_prob >= 0.35 else "LOW RISK")
        gauge_col = "#DC2626" if champ_prob >= 0.65 else ("#D97706" if champ_prob >= 0.35 else "#0E7490")

        fig_gauge = go.Figure(
            go.Indicator(
                mode="gauge+number",
                value=champ_prob * 100.0,
                number={"suffix": "%", "font": {"size": 34}},
                title={"text": f"Champion ({results['champion_model']['name']})<br><b>{tier}</b>"},
                gauge={
                    "axis": {"range": [0, 100]},
                    "bar": {"color": gauge_col},
                    "steps": [
                        {"range": [0, 35], "color": "#E0F2FE"},
                        {"range": [35, 65], "color": "#FEF3C7"},
                        {"range": [65, 100], "color": "#FEE2E2"},
                    ],
                    "threshold": {"line": {"color": "#0F172A", "width": 3}, "thickness": 0.75, "value": 50},
                },
            )
        )
        fig_gauge.update_layout(height=270, margin=dict(l=20, r=20, t=55, b=10))
        st.plotly_chart(fig_gauge, width="stretch")

        st.markdown("**5-Model Ensemble Consensus:**")
        cons_df = pd.DataFrame(
            [
                {
                    "Model": k,
                    "Stress Prob": round(v, 4),
                    "Prediction (t=0.50)": "Stressed" if v >= 0.50 else "No Stress",
                }
                for k, v in model_preds.items()
            ]
        )
        st.dataframe(cons_df, width="stretch", hide_index=True)

        st.markdown("**Derived Biophysical Indices:**")
        i1, i2 = st.columns(2)
        i1.metric("Annual Temp. Range", f"{air_range:.1f} °C")
        i2.metric("Thermal-Wind Index", f"{row_dict['thermal_wind_stress_idx']:.2f}")
        i3, i4 = st.columns(2)
        i3.metric("Wind Gust Ratio", f"{row_dict['wind_gust_ratio']:.2f}")
        i4.metric("Tourism Access Idx", f"{row_dict['tourism_accessibility_idx']:.2f}")

with tab_screen:
    st.subheader("Proactive Conservation Screening: 529 Unmonitored Tropical/Subtropical Sites (|lat| ≤ 35°)")
    s1, s2, s3 = st.columns([1.2, 1.0, 1.0])
    with s1:
        min_prob = st.slider("Minimum Predicted Bleaching Probability", 0.0, 0.95, 0.65, 0.05)
    with s2:
        unmon_mpa_opt = st.selectbox("Protection Status", ["All Unmonitored", "Unprotected (Outside MPA) Only", "Protected (Inside MPA) Only"])
    with s3:
        ctry_filter = st.multiselect("Filter Countries", sorted(unmon_df["country_name"].dropna().unique().tolist()), default=[])

    filt = unmon_df[unmon_df["predicted_stress_prob"] >= min_prob].copy()
    if unmon_mpa_opt == "Unprotected (Outside MPA) Only":
        filt = filt[filt["in_mpa_flag"] == 0]
    elif unmon_mpa_opt == "Protected (Inside MPA) Only":
        filt = filt[filt["in_mpa_flag"] == 1]
    if ctry_filter:
        filt = filt[filt["country_name"].isin(ctry_filter)]

    filt = filt.sort_values(["conservation_priority_score", "predicted_stress_prob"], ascending=[False, False])

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Flagged Sites", f"{len(filt):,}")
    m2.metric("Unprotected (No MPA)", f"{int((filt['in_mpa_flag'] == 0).sum()):,}")
    m3.metric("Countries Represented", f"{filt['country_name'].nunique()}")
    m4.metric("Mean Aviation Routes (Nearest)", f"{filt['nearest_airport_routes'].mean():.1f}" if len(filt) else "0.0")

    cols_show = [
        "slug", "country_name", "activity_clean", "lat", "lon", "in_mpa_flag",
        "air_temp_mean", "air_temp_range", "wind_p50_mean", "nearest_airport_iata",
        "nearest_airport_km", "nearest_airport_routes", "predicted_stress_prob", "conservation_priority_score",
    ]
    st.dataframe(filt[cols_show].round(3), width="stretch", height=390, hide_index=True)

    st.download_button(
        label="Export Priority Conservation Screening Table (CSV)",
        data=filt[cols_show].to_csv(index=False).encode("utf-8"),
        file_name="unmonitored_reef_priority_screening_00013219.csv",
        mime="text/csv",
    )
