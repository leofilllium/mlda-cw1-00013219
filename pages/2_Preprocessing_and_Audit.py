"""Page 2: data quality error browser and live preprocessing benchmark."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold, train_test_split
from sklearn.pipeline import Pipeline

from src.data_pipeline import BASELINE_NUMERIC_FEATURES, CATEGORICAL_FEATURES, NUMERIC_FEATURES
from src.modeling import RANDOM_STATE, build_preprocessor, compute_classification_metrics, evaluate_spatial_cv
from src.streamlit_utils import (
    get_processed_data,
    get_raw_tables,
    inject_custom_css,
    render_sidebar_footer,
)

st.set_page_config(page_title="Preprocessing & Audit | Coral Bleaching ML", page_icon="🧹", layout="wide")
inject_custom_css()
render_sidebar_footer()

raw_tables = get_raw_tables()
_, reef_df, _, audit = get_processed_data()

st.markdown(
    """
    <div class="section-banner">
        <h2>2. Data Quality Audit, Error Correction &amp; Preprocessing Lab</h2>
        <p>Inspect real anomalies discovered across the six raw tables and benchmark imputation, scaling, winsorization, and feature-engineering choices live.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

tab_audit, tab_lab = st.tabs(["Real Data Quality & Error Audit", "Interactive Preprocessing Sandbox"])

with tab_audit:
    ed = audit["errors_detected"]
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Impossible Future Years", f"{ed['species_future_year_rows']}", "Years 2107 & 2930 in OBIS/GBIF")
    k2.metric("Pre-1950 Archival Species Rows", f"{ed['species_pre_1950_archival_rows']:,}", f"{ed['species_pre_1800_whaling_logbook_rows']} pre-1800 / Linnaean 1758")
    k3.metric("NOAA DHW-vs-Status Discordances", f"{ed['noaa_no_stress_with_residual_dhw_gt_0'] + ed['noaa_watch_with_dhw_ge_4']}", f"+ {ed['noaa_no_stress_missing_dhw']} missing DHW")
    k4.metric("Ultra-Sparse Columns Dropped", "7", ">75% missingness threshold")

    st.markdown("#### Concrete Erroneous / Anomalous Records Caught in Raw Tables")
    anom_selector = st.selectbox(
        "Inspect Actual Raw Anomalies",
        [
            "OBIS/GBIF Impossible Future Observation Years (> 2026)",
            "OBIS/GBIF Year 1 & Pre-1800 Linnaean / Whaling Logbook Records",
            "NOAA CRW 'no_stress' Sites Carrying Residual DHW > 0 °C-weeks",
            "NOAA CRW 'watch' Sites Carrying DHW >= 4.0 °C-weeks",
            "Repeated International Spot Slugs Across Countries (Join-Key Hazard)",
        ],
    )
    sp_raw = raw_tables["species_by_spot"]
    spots_raw = raw_tables["spots"]

    if "Future" in anom_selector:
        st.dataframe(
            sp_raw[sp_raw["last_year"] > 2026][["spot_id", "scientific_name", "class", "family", "observations", "first_year", "last_year"]],
            width="stretch",
            hide_index=True,
        )
    elif "Pre-1800" in anom_selector:
        st.dataframe(
            sp_raw[sp_raw["first_year"] < 1800].sort_values("first_year")[
                ["spot_id", "scientific_name", "common_name", "class", "observations", "first_year", "last_year"]
            ].head(30),
            width="stretch",
            hide_index=True,
        )
    elif "'no_stress'" in anom_selector:
        st.dataframe(
            spots_raw[(spots_raw["bleaching_status"] == "no_stress") & (spots_raw["bleaching_dhw"] > 0)][
                ["id", "slug", "country_code", "lat", "lon", "bleaching_status", "bleaching_dhw"]
            ].sort_values("bleaching_dhw", ascending=False).head(30),
            width="stretch",
            hide_index=True,
        )
    elif "'watch'" in anom_selector:
        st.dataframe(
            spots_raw[(spots_raw["bleaching_status"] == "watch") & (spots_raw["bleaching_dhw"] >= 4.0)][
                ["id", "slug", "country_code", "lat", "lon", "bleaching_status", "bleaching_dhw"]
            ].sort_values("bleaching_dhw", ascending=False),
            width="stretch",
            hide_index=True,
        )
    else:
        dup_slugs = spots_raw[spots_raw.duplicated("slug", keep=False)].sort_values("slug")
        st.dataframe(
            dup_slugs[["id", "slug", "country_code", "country_slug", "activity", "lat", "lon"]].head(40),
            width="stretch",
            hide_index=True,
        )

    st.markdown("#### Structural Missingness & Feature Retention Decisions")
    miss_df = pd.DataFrame(
        [
            {"Column / Source": k, "Missing (%)": v, "Decision": "Dropped (>75% missing / leak)"}
            for k, v in ed["ultra_sparse_columns_missing_pct"].items()
        ]
        + [
            {"Column / Source": "bleaching_dhw (NOAA)", "Missing (%)": round(spots_raw["bleaching_dhw"].isna().mean() * 100, 2), "Decision": "Excluded (Co-measurement Target Leak)"},
            {"Column / Source": "OBIS/GBIF Species (Reef Join)", "Missing (%)": round((1 - reef_df["has_species_data"].mean()) * 100, 2), "Decision": "Retained + Missingness Flag + KNN Impute"},
            {"Column / Source": "best_months (Spots)", "Missing (%)": round(spots_raw["best_months"].isna().mean() * 100, 2), "Decision": "Parsed Circular Sin/Cos + Flag"},
            {"Column / Source": "ERA5 Climate (Reef Join)", "Missing (%)": round((1 - reef_df["has_climate_data"].mean()) * 100, 2), "Decision": "Retained + Missingness Flag + KNN Impute"},
            {"Column / Source": "difficulty (Spots)", "Missing (%)": round(spots_raw["difficulty"].isna().mean() * 100, 2), "Decision": "Explicit 'unknown' Category"},
        ]
    ).sort_values("Missing (%)", ascending=True)
    fig_miss = px.bar(
        miss_df,
        x="Missing (%)",
        y="Column / Source",
        color="Decision",
        orientation="h",
        text="Missing (%)",
        height=420,
        title="Missingness Audit Across Raw & Joined Predictors",
    )
    fig_miss.add_vline(x=75.0, line_dash="dash", line_color="#DC2626", annotation_text="75% Drop Cutoff")
    st.plotly_chart(fig_miss, width="stretch")

with tab_lab:
    st.subheader("Live Leak-Free Preprocessing & Feature-Set Benchmark")
    st.markdown(
        "Configure imputation, outlier winsorization, scaling, feature subset, and target definition below. "
        "Every transformer is fitted **strictly inside training folds** to prevent data leakage."
    )

    p1, p2, p3 = st.columns(3)
    with p1:
        imputer_opt = st.selectbox("Numeric Imputation", ["knn", "median"], format_func=lambda x: "KNN Imputer (k=5, distance)" if x == "knn" else "Median SimpleImputer")
        scaler_opt = st.selectbox("Feature Scaling", ["robust", "standard", "none"], format_func=lambda x: {"robust": "RobustScaler (IQR-based)", "standard": "StandardScaler (Z-score)", "none": "No Scaling (raw units)"}[x])
    with p2:
        winsor_opt = st.checkbox("Apply Train-Only IQR Winsorization (3×IQR)", value=True)
        feat_set_opt = st.selectbox(
            "Feature Representation",
            ["Full Engineered Multi-Source (41 features)", "Raw Non-Engineered Baseline (12 features)", "Climate + Geography Only (28 features)"],
        )
    with p3:
        target_opt = st.selectbox(
            "Target Label Definition",
            ["thermal_stress", "thermal_stress_reconciled"],
            format_func=lambda x: "Operational NOAA Status (primary)" if x == "thermal_stress" else "Reconciled Status OR DHW ≥ 1.0 (sensitivity)",
        )
        run_btn = st.button("Run Live Preprocessing Experiment", type="primary", width="stretch")

    if run_btn:
        if "Full" in feat_set_opt:
            num_f = NUMERIC_FEATURES
        elif "Raw" in feat_set_opt:
            num_f = BASELINE_NUMERIC_FEATURES
        else:
            num_f = [
                c
                for c in NUMERIC_FEATURES
                if not any(tok in c for tok in ["species", "obs", "shannon", "pielou", "reef_indicator", "megafauna", "airport", "hub", "tourism"])
            ]

        X = reef_df[num_f + CATEGORICAL_FEATURES].copy()
        y = reef_df[target_opt].to_numpy(dtype=int)
        groups = reef_df["country_code"].to_numpy()

        idx_tr, idx_va = train_test_split(np.arange(len(reef_df)), test_size=0.20, stratify=y, random_state=RANDOM_STATE)
        with st.spinner("Fitting Logistic Regression & Random Forest on Stratified Split + 5-Fold Country-Blocked Spatial CV..."):
            rows_out = []
            for mname, clf in [
                ("Logistic Regression", LogisticRegression(C=1.0, max_iter=3000, random_state=RANDOM_STATE)),
                ("Random Forest", RandomForestClassifier(n_estimators=200, max_depth=12, min_samples_leaf=1, random_state=RANDOM_STATE, n_jobs=-1)),
            ]:
                pipe = Pipeline(
                    [
                        (
                            "pre",
                            build_preprocessor(
                                num_features=num_f,
                                cat_features=CATEGORICAL_FEATURES,
                                imputer_strategy=imputer_opt,
                                scaler_strategy=scaler_opt,
                                winsorize=winsor_opt,
                            ),
                        ),
                        ("clf", clf),
                    ]
                )
                pipe.fit(X.iloc[idx_tr], y[idx_tr])
                val_probs = pipe.predict_proba(X.iloc[idx_va])[:, 1]
                val_m = compute_classification_metrics(y[idx_va], val_probs)
                sp_m = evaluate_spatial_cv(pipe, X, y, groups, n_splits=5)
                rows_out.append(
                    {
                        "Model": mname,
                        "Features": len(num_f) + len(CATEGORICAL_FEATURES),
                        "Hold-Out ROC-AUC": val_m["roc_auc"],
                        "Hold-Out F1": val_m["f1"],
                        "Hold-Out Brier": val_m["brier"],
                        "Spatial Country-CV AUC": f"{sp_m['fold_roc_auc_mean']:.4f} ± {sp_m['fold_roc_auc_std']:.3f}",
                        "Spatial Gap": round(val_m["roc_auc"] - sp_m["fold_roc_auc_mean"], 4),
                    }
                )
            st.success("Live preprocessing benchmark completed.")
            st.dataframe(pd.DataFrame(rows_out), width="stretch", hide_index=True)
            if scaler_opt == "none":
                st.warning(
                    "Notice how disabling scaling degrades Logistic Regression convergence and spatial transferability, "
                    "whereas scale-invariant Random Forest trees remain largely unaffected."
                )
    else:
        st.info("Click **Run Live Preprocessing Experiment** above to test any custom pipeline configuration live on both Stratified and Country-Blocked Spatial CV.")
