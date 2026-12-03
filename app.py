"""Main Streamlit entry page: overview KPIs and global reef stress map."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from src.streamlit_utils import (
    get_experiment_results,
    get_processed_data,
    inject_custom_css,
    render_sidebar_footer,
)

st.set_page_config(
    page_title="Coral Reef Thermal Bleaching ML Dashboard | ID 00013219",
    page_icon="🌊",
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_custom_css()
render_sidebar_footer()

master_df, reef_df, unmon_df, audit = get_processed_data()
results = get_experiment_results()

st.markdown(
    """
    <div class="section-banner">
        <h1>Global Coral Reef Thermal Bleaching Stress Dashboard</h1>
        <p>
            Multi-source machine learning workflow joining <b>ERA5 weather climatology</b>,
            <b>OBIS/GBIF marine biodiversity</b>, <b>NOAA Coral Reef Watch telemetry</b>, and
            <b>OpenFlights aviation routes</b> across 2,928 marine sites in 64 countries.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

champ_name = results["champion_model"]["name"]
champ_test = results["models"][champ_name]["heldout_test"]
champ_spat = results["models"][champ_name]["spatial_country_cv"]
scr = results["unmonitored_screening"]

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Integrated Marine Sites", f"{len(master_df):,}", "64 countries · 6 CSV tables")
c2.metric("NOAA-Monitored Reefs", f"{len(reef_df):,}", f"{reef_df['thermal_stress'].mean()*100:.1f}% stressed")
c3.metric(f"Selected: {champ_name}", f"{champ_test['roc_auc']:.4f}", "Held-out Test ROC-AUC")
c4.metric("Unseen-Country Spatial CV", f"{champ_spat['fold_roc_auc_mean']:.4f}", f"± {champ_spat['fold_roc_auc_std']:.3f} (5-fold)")
c5.metric("Unmonitored High-Risk Reefs", f"{scr['high_risk_count_ge_0.65']}", f"{scr['high_risk_outside_mpa']} outside MPAs")

st.markdown("### Interactive Global Reef Bleaching & Conservation Priority Map")

f1, f2, f3 = st.columns([1.4, 1.2, 1.4])
with f1:
    layer_mode = st.radio(
        "Display Layer",
        ["Monitored NOAA CRW Reefs (n=1,373)", "Unmonitored Tropical Risk Predictions (n=529)"],
        horizontal=True,
    )
with f2:
    all_countries = sorted(
        (reef_df if "Monitored" in layer_mode else unmon_df)["country_name"].dropna().unique().tolist()
    )
    selected_countries = st.multiselect("Filter by Country (empty = all)", all_countries, default=[])
with f3:
    mpa_filter = st.selectbox("Marine Protected Area (MPA) Filter", ["All Sites", "Inside MPA Only", "Outside MPA Only"])

if "Monitored" in layer_mode:
    plot_df = reef_df.copy()
    if selected_countries:
        plot_df = plot_df[plot_df["country_name"].isin(selected_countries)]
    if mpa_filter == "Inside MPA Only":
        plot_df = plot_df[plot_df["in_mpa_flag"] == 1]
    elif mpa_filter == "Outside MPA Only":
        plot_df = plot_df[plot_df["in_mpa_flag"] == 0]

    tier_order = ["no_stress", "watch", "warning", "alert_1", "alert_2"]
    tier_colors = {
        "no_stress": "#1B6B93",
        "watch": "#E8A838",
        "warning": "#E07A2B",
        "alert_1": "#D94F30",
        "alert_2": "#8E1B24",
    }
    fig_map = px.scatter_geo(
        plot_df,
        lat="lat",
        lon="lon",
        color="bleaching_status",
        category_orders={"bleaching_status": tier_order},
        color_discrete_map=tier_colors,
        hover_name="slug",
        hover_data={
            "country_name": True,
            "activity_clean": True,
            "air_temp_mean": ":.1f",
            "air_temp_range": ":.1f",
            "wind_p50_mean": ":.1f",
            "n_species": True,
            "nearest_airport_iata": True,
            "nearest_airport_routes": True,
            "in_mpa_flag": True,
            "lat": ":.2f",
            "lon": ":.2f",
        },
        projection="natural earth",
        height=490,
        title=f"Observed NOAA Coral Reef Watch Bleaching Status ({len(plot_df):,} sites shown)",
    )
    fig_map.update_traces(marker=dict(size=7, opacity=0.85, line=dict(width=0.4, color="white")))
else:
    plot_df = unmon_df.copy()
    if selected_countries:
        plot_df = plot_df[plot_df["country_name"].isin(selected_countries)]
    if mpa_filter == "Inside MPA Only":
        plot_df = plot_df[plot_df["in_mpa_flag"] == 1]
    elif mpa_filter == "Outside MPA Only":
        plot_df = plot_df[plot_df["in_mpa_flag"] == 0]

    fig_map = px.scatter_geo(
        plot_df,
        lat="lat",
        lon="lon",
        color="predicted_stress_prob",
        color_continuous_scale="RdYlBu_r",
        range_color=[0, 1],
        size="conservation_priority_score",
        size_max=15,
        hover_name="slug",
        hover_data={
            "country_name": True,
            "predicted_stress_prob": ":.3f",
            "risk_tier": True,
            "conservation_priority_score": ":.2f",
            "in_mpa_flag": True,
            "air_temp_mean": ":.1f",
            "nearest_airport_iata": True,
            "nearest_airport_routes": True,
            "lat": ":.2f",
            "lon": ":.2f",
        },
        projection="natural earth",
        height=490,
        title=f"Champion Model ({champ_name}) Risk Screening on Unmonitored Tropical Sites ({len(plot_df):,} shown)",
    )

fig_map.update_geos(
    showcoastlines=True,
    coastlinecolor="#94A3B8",
    showland=True,
    landcolor="#F1F5F9",
    showocean=True,
    oceancolor="#E0F2FE",
    showcountries=True,
    countrycolor="#CBD5E1",
)
fig_map.update_layout(margin=dict(l=0, r=0, t=40, b=0), legend_title_text="Status / Risk")
st.plotly_chart(fig_map, width="stretch")

col_left, col_right = st.columns([1.15, 1.0])

with col_left:
    st.markdown("### Multi-Source Table Joins (6 Raw CSVs)")
    join_tbl = pd.DataFrame(
        [
            {"Table": "spots.csv", "Rows": "2,928", "Join Key / Method": "Base entity (id)", "Upstream Source": "OpenStreetMap + Dive Federations + NOAA CRW"},
            {"Table": "countries.csv", "Rows": "64", "Join Key / Method": "LEFT JOIN on country_code", "Upstream Source": "ISO-3166 / National Centroids"},
            {"Table": "monthly_climate.csv", "Rows": "24,576", "Join Key / Method": "Aggregated (12 mo) -> spot_id", "Upstream Source": "Open-Meteo / ECMWF ERA5 (2019 to 2023)"},
            {"Table": "species_by_spot.csv", "Rows": "63,163", "Join Key / Method": "Cleaned + Shannon H' -> spot_id", "Upstream Source": "OBIS v3 & GBIF (5 km coastal radius)"},
            {"Table": "airports.csv", "Rows": "4,563", "Join Key / Method": "Spatial WGS-84 Haversine NN", "Upstream Source": "OpenFlights IATA Registry (CC-BY 3.0)"},
            {"Table": "airport_routes.csv", "Rows": "34,876", "Join Key / Method": "Graph out-degree -> source_iata", "Upstream Source": "OpenFlights Direct Route Network"},
        ]
    )
    st.dataframe(join_tbl, width="stretch", hide_index=True)

with col_right:
    st.markdown("### Main Findings")
    st.markdown(
        """
        <div class="callout-card">
            <b>1. Annual Temperature Range Beats Mean Temperature:</b>
            Mean air temperature alone barely separates stressed from unstressed reefs (Spearman ρ = +0.06, MW-U p = 0.053).
            Derived <code>air_temp_range</code> (ρ = -0.74, p &lt; 0.001) shows that stressed equatorial reefs sit inside a flat
            year-round band (&lt;2 °C swing), while subtropical Red Sea reefs cool down sharply in winter.
        </div>
        <div class="callout-card">
            <b>2. Spatial Autocorrelation Exposed by Country-Blocked CV:</b>
            On random stratified test splits, Random Forest and XGBoost tie at ROC-AUC = 0.9996. Holding out entire countries via
            <code>StratifiedGroupKFold</code> opens a 0.126 to 0.248 AUC gap: bagged <b>Random Forest (0.8738 ± 0.094)</b>
            and regularized <b>Logistic Regression (0.8609 ± 0.098)</b> transfer better than XGBoost (0.8453 ± 0.141) and RBF-SVC (0.7241).
        </div>
        <div class="callout-warn">
            <b>3. Unprotected Tropical Reefs:</b>
            Scoring all 529 unmonitored tropical sites (|lat| ≤ 35°) flags <b>197 high-risk destinations</b> (p ≥ 0.65), and
            <b>176 (89.3%) sit outside any listed Marine Protected Area</b>.
        </div>
        """,
        unsafe_allow_html=True,
    )

st.info(
    "Navigate using the left sidebar across all four interactive modules: "
    "**1. Data Exploration**, **2. Preprocessing & Audit**, **3. Model Training & Evaluation**, and **4. Reef Risk Simulator & Screening**."
)
