"""Page 1: exploratory data analysis, hypothesis tests, correlations, and raw table viewer."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from scipy.stats import mannwhitneyu

from src.data_pipeline import NUMERIC_FEATURES
from src.streamlit_utils import (
    get_processed_data,
    get_raw_tables,
    inject_custom_css,
    render_sidebar_footer,
)

st.set_page_config(page_title="Data Exploration | Coral Bleaching ML", page_icon="📊", layout="wide")
inject_custom_css()
render_sidebar_footer()

raw_tables = get_raw_tables()
master_df, reef_df, _, audit = get_processed_data()

st.markdown(
    """
    <div class="section-banner">
        <h2>1. Exploratory Data Analysis &amp; Multi-Source Data Explorer</h2>
        <p>Inspect all six raw tables, verify summary statistics, test non-parametric class separation, examine rank correlations, and explore seasonal ERA5 climate dynamics.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

tab1, tab2, tab3, tab4 = st.tabs(
    [
        "Distributions & Hypothesis Tests",
        "Correlation Matrix",
        "Seasonal Climate Envelopes",
        "Raw & Joined Table Inspector",
    ]
)

with tab1:
    st.subheader("Stratified Feature Distribution & Mann-Whitney U Separation Test")
    c_sel, c_plot = st.columns([1.0, 2.3])
    with c_sel:
        selected_feat = st.selectbox(
            "Select Numeric / Engineered Feature",
            NUMERIC_FEATURES,
            index=NUMERIC_FEATURES.index("air_temp_range"),
        )
        chart_kind = st.radio("Chart Type", ["Histogram + Box Margin", "Violin + Strip"], horizontal=True)
        g0 = reef_df.loc[reef_df["thermal_stress"] == 0, selected_feat].dropna()
        g1 = reef_df.loc[reef_df["thermal_stress"] == 1, selected_feat].dropna()
        stat, pval = mannwhitneyu(g0, g1, alternative="two-sided")
        r_rb = 1.0 - (2.0 * stat) / (len(g0) * len(g1))

        st.markdown("#### Summary Statistics")
        stat_tbl = pd.DataFrame(
            {
                "Metric": ["Non-Null Count", "Mean", "Std Dev", "Variance", "Median", "IQR", "Skewness"],
                "No Stress (0)": [
                    f"{len(g0):,}",
                    f"{g0.mean():.3f}",
                    f"{g0.std():.3f}",
                    f"{g0.var():.3f}",
                    f"{g0.median():.3f}",
                    f"{np.percentile(g0, 75) - np.percentile(g0, 25):.3f}",
                    f"{g0.skew():.2f}",
                ],
                "Stressed (1)": [
                    f"{len(g1):,}",
                    f"{g1.mean():.3f}",
                    f"{g1.std():.3f}",
                    f"{g1.var():.3f}",
                    f"{g1.median():.3f}",
                    f"{np.percentile(g1, 75) - np.percentile(g1, 25):.3f}",
                    f"{g1.skew():.2f}",
                ],
            }
        )
        st.dataframe(stat_tbl, width="stretch", hide_index=True)
        st.metric("Mann-Whitney U p-value", "< 0.0001" if pval < 1e-4 else f"{pval:.4f}", f"|Rank-Biserial r| = {abs(r_rb):.3f}")

    with c_plot:
        plot_sub = reef_df[[selected_feat, "thermal_stress", "country_name", "slug", "bleaching_status"]].dropna(
            subset=[selected_feat]
        ).copy()
        plot_sub["Stress Status"] = plot_sub["thermal_stress"].map({0: "No Stress (0)", 1: "Active Thermal Stress (1)"})
        color_map = {"No Stress (0)": "#1B6B93", "Active Thermal Stress (1)": "#D94F30"}
        if chart_kind == "Histogram + Box Margin":
            fig_dist = px.histogram(
                plot_sub,
                x=selected_feat,
                color="Stress Status",
                barmode="overlay",
                marginal="box",
                nbins=35,
                opacity=0.65,
                color_discrete_map=color_map,
                hover_data=["slug", "country_name", "bleaching_status"],
                title=f"Distribution of '{selected_feat}' by Coral Bleaching Thermal Stress",
                height=460,
            )
        else:
            fig_dist = px.violin(
                plot_sub,
                x="Stress Status",
                y=selected_feat,
                color="Stress Status",
                box=True,
                points="outliers",
                color_discrete_map=color_map,
                hover_data=["slug", "country_name", "bleaching_status"],
                title=f"Violin Plot of '{selected_feat}' by Coral Bleaching Thermal Stress",
                height=460,
            )
        fig_dist.update_layout(margin=dict(l=10, r=10, t=45, b=10))
        st.plotly_chart(fig_dist, width="stretch")

with tab2:
    st.subheader("Interactive Feature Correlation Matrix")
    c_m1, c_m2 = st.columns([1.0, 2.0])
    with c_m1:
        corr_method = st.radio("Correlation Method", ["spearman", "pearson"], horizontal=True)
    with c_m2:
        default_corr = [
            "thermal_stress",
            "abs_lat",
            "hemisphere_north",
            "air_temp_mean",
            "air_temp_min",
            "air_temp_max",
            "air_temp_range",
            "wind_p50_mean",
            "wind_gust_ratio",
            "precip_mean",
            "dry_months_count",
            "thermal_wind_stress_idx",
            "shannon_diversity",
            "log_species_richness",
            "log_nearest_hub_km",
            "tourism_accessibility_idx",
        ]
        chosen_cols = st.multiselect(
            "Select Variables for Correlation Heatmap",
            ["thermal_stress"] + NUMERIC_FEATURES,
            default=default_corr,
        )
    if len(chosen_cols) >= 3:
        corr_df = reef_df[chosen_cols].corr(method=corr_method).round(2)
        fig_corr = px.imshow(
            corr_df,
            text_auto=True,
            aspect="auto",
            color_continuous_scale="RdBu_r",
            zmin=-1.0,
            zmax=1.0,
            title=f"{corr_method.title()} Correlation Matrix (n = {len(reef_df):,} Reef Sites)",
            height=620,
        )
        fig_corr.update_layout(margin=dict(l=10, r=10, t=45, b=10))
        st.plotly_chart(fig_corr, width="stretch")
    else:
        st.warning("Select at least 3 variables to render the correlation heatmap.")

with tab3:
    st.subheader("ERA5 Monthly Climatology Envelopes (2019–2023)")
    clim_raw = raw_tables["monthly_climate"]
    clim_joined = clim_raw.merge(
        reef_df[["id", "thermal_stress", "hemisphere_north", "country_name"]],
        left_on="spot_id",
        right_on="id",
        how="inner",
    )
    metric_map = {
        "Mean Air Temperature (°C)": "air_temp_c_mean",
        "Median Wind Speed (knots)": "wind_kn_p50_mean",
        "90th-Percentile Wind Gusts (knots)": "wind_kn_p90_mean",
        "Mean Daily Precipitation (mm)": "precip_mm_mean",
    }
    clim_choice = st.selectbox("Select Monthly Climate Variable", list(metric_map.keys()))
    clim_col = metric_map[clim_choice]

    clim_joined["Cohort"] = np.where(
        clim_joined["thermal_stress"] == 1,
        np.where(clim_joined["hemisphere_north"] == 1, "Stressed — N. Hemisphere", "Stressed — S. Hemisphere"),
        np.where(clim_joined["hemisphere_north"] == 1, "No Stress — N. Hemisphere", "No Stress — S. Hemisphere"),
    )
    monthly_agg = clim_joined.groupby(["Cohort", "month"], as_index=False)[clim_col].mean()
    month_names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    monthly_agg["Month"] = monthly_agg["month"].apply(lambda m: month_names[int(m) - 1])

    fig_season = px.line(
        monthly_agg,
        x="Month",
        y=clim_col,
        color="Cohort",
        markers=True,
        color_discrete_map={
            "Stressed — N. Hemisphere": "#D94F30",
            "Stressed — S. Hemisphere": "#E8A838",
            "No Stress — N. Hemisphere": "#1B6B93",
            "No Stress — S. Hemisphere": "#0F766E",
        },
        title=f"Monthly {clim_choice} Across Stressed vs. Non-Stressed Coral Reefs by Hemisphere",
        height=440,
    )
    fig_season.update_xaxes(categoryorder="array", categoryarray=month_names)
    st.plotly_chart(fig_season, width="stretch")

    st.caption(
        "Physical Insight: Subtropical Northern-Hemisphere non-stressed reefs (e.g., Red Sea, Okinawa) experience a ~10 °C winter-to-summer "
        "swing, whereas equatorial stressed reefs remain locked in a flat 28.4–30.0 °C year-round thermal plateau (< 2 °C amplitude)."
    )

with tab4:
    st.subheader("Inspect Raw Source Tables & Integrated Feature Matrix")
    tbl_choice = st.selectbox(
        "Choose Dataset Table",
        ["reef_modeling_dataset (joined, cleaned, n=1,373)", "master_all_spots (joined, n=2,928)"]
        + [f"raw: {k}.csv" for k in raw_tables.keys()],
    )
    if tbl_choice.startswith("reef_modeling"):
        view_df = reef_df
    elif tbl_choice.startswith("master_all"):
        view_df = master_df
    else:
        key = tbl_choice.replace("raw: ", "").replace(".csv", "")
        view_df = raw_tables[key]

    m1, m2, m3 = st.columns(3)
    m1.metric("Rows", f"{len(view_df):,}")
    m2.metric("Columns", f"{view_df.shape[1]}")
    m3.metric("Overall Missing Cells", f"{view_df.isna().mean().mean()*100:.2f}%")
    st.dataframe(view_df.head(200), width="stretch", height=360)
    st.download_button(
        label="Download Selected Table (CSV)",
        data=view_df.to_csv(index=False).encode("utf-8"),
        file_name=f"{tbl_choice.split(' ')[0].replace(':', '_')}.csv",
        mime="text/csv",
    )
