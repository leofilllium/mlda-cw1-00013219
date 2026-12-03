"""Page 3: model benchmark, spatial CV audit, threshold slider, and custom trainer."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.calibration import calibration_curve
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from src.data_pipeline import CATEGORICAL_FEATURES, NUMERIC_FEATURES
from src.modeling import RANDOM_STATE, build_preprocessor, compute_classification_metrics
from src.streamlit_utils import (
    get_experiment_results,
    get_processed_data,
    get_trained_models,
    inject_custom_css,
    render_sidebar_footer,
)

st.set_page_config(page_title="Model Training & Evaluation | Coral Bleaching ML", page_icon="🤖", layout="wide")
inject_custom_css()
render_sidebar_footer()

_, reef_df, _, _ = get_processed_data()
results = get_experiment_results()
_, tuned_models = get_trained_models()

st.markdown(
    """
    <div class="section-banner">
        <h2>3. Model Training, Spatial Validation &amp; Performance Evaluation</h2>
        <p>Compare five tuned ML paradigms across Stratified Held-Out Test (n=275) and Country-Blocked Spatial CV, tune decision thresholds interactively, or train custom models live.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

tab_comp, tab_thresh, tab_imp, tab_live = st.tabs(
    [
        "5-Model Benchmark & Spatial Audit",
        "Interactive Threshold & Confusion Matrix",
        "Feature Importance & Ablations",
        "Live Custom Model Trainer",
    ]
)

MODEL_COLORS = {
    "Logistic Regression": "#3B82F6",
    "K-Nearest Neighbors": "#10B981",
    "RBF Support Vector Machine": "#8B5CF6",
    "Random Forest": "#F59E0B",
    "XGBoost": "#DC2626",
}

# Rebuild the same 80/20 split used during offline training
all_features = NUMERIC_FEATURES + CATEGORICAL_FEATURES
X_all = reef_df[all_features]
y_all = reef_df["thermal_stress"].to_numpy(dtype=int)
idx_all = np.arange(len(reef_df))
idx_trainval, idx_test = train_test_split(idx_all, test_size=0.20, stratify=y_all, random_state=RANDOM_STATE)
X_trainval, y_trainval = X_all.iloc[idx_trainval], y_all[idx_trainval]
X_test, y_test = X_all.iloc[idx_test], y_all[idx_test]

with tab_comp:
    champ = results["champion_model"]
    st.success(
        f"**Selected Model: {champ['name']}** (composite score "
        f"`{champ['selection_formula']}` = **{champ['composite_scores'][champ['name']]:.4f}**, "
        "balancing held-out test AUC, probability calibration, and cross-country spatial CV)."
    )

    eval_rows = []
    for mname, mdata in results["models"].items():
        t = mdata["heldout_test"]
        s = mdata["spatial_country_cv"]
        eval_rows.append(
            {
                "Algorithm": mname,
                "Paradigm": mdata["family"],
                "TPR (Recall)": t["tpr"],
                "TNR (Spec.)": t["tnr"],
                "Precision": t["precision"],
                "F1-Score": t["f1"],
                "ROC-AUC": t["roc_auc"],
                "PR-AUC": t["pr_auc"],
                "MCC": t["mcc"],
                "Brier": t["brier"],
                "Spatial CV AUC": f"{s['fold_roc_auc_mean']:.4f} ± {s['fold_roc_auc_std']:.3f}",
                "Spatial Gap": mdata["spatial_generalization_gap_auc"],
                "Composite": champ["composite_scores"][mname],
            }
        )
    st.dataframe(pd.DataFrame(eval_rows).sort_values("Composite", ascending=False), width="stretch", hide_index=True)

    c_roc, c_spat = st.columns(2)
    with c_roc:
        fig_roc = go.Figure()
        for mname, rc in results["curves"]["roc"].items():
            fig_roc.add_trace(
                go.Scatter(
                    x=rc["fpr"],
                    y=rc["tpr"],
                    mode="lines",
                    name=f"{mname} (AUC={rc['auc']:.4f})",
                    line=dict(color=MODEL_COLORS[mname], width=2.3),
                )
            )
        fig_roc.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Random Baseline", line=dict(dash="dash", color="#94A3B8")))
        fig_roc.update_layout(
            title="Held-Out Test ROC Curves (n = 275)",
            xaxis_title="False Positive Rate (1 − Specificity)",
            yaxis_title="True Positive Rate (Sensitivity)",
            height=410,
            legend=dict(x=0.45, y=0.04, bgcolor="rgba(255,255,255,0.88)"),
            margin=dict(l=10, r=10, t=42, b=10),
        )
        st.plotly_chart(fig_roc, width="stretch")

    with c_spat:
        mnames = list(results["models"].keys())
        fig_gap = go.Figure()
        fig_gap.add_trace(
            go.Bar(
                name="Stratified Held-Out Test ROC-AUC",
                x=mnames,
                y=[results["models"][m]["heldout_test"]["roc_auc"] for m in mnames],
                marker_color="#1B6B93",
                text=[f"{results['models'][m]['heldout_test']['roc_auc']:.4f}" for m in mnames],
                textposition="outside",
            )
        )
        fig_gap.add_trace(
            go.Bar(
                name="Country-Blocked Spatial 5-Fold CV (±1 SD)",
                x=mnames,
                y=[results["models"][m]["spatial_country_cv"]["fold_roc_auc_mean"] for m in mnames],
                error_y=dict(type="data", array=[results["models"][m]["spatial_country_cv"]["fold_roc_auc_std"] for m in mnames]),
                marker_color="#D94F30",
                text=[f"{results['models'][m]['spatial_country_cv']['fold_roc_auc_mean']:.3f}" for m in mnames],
                textposition="outside",
            )
        )
        fig_gap.update_layout(
            barmode="group",
            title="Spatial Autocorrelation Audit: Stratified Test vs. Unseen-Country CV",
            yaxis=dict(range=[0.5, 1.12], title="ROC-AUC"),
            height=410,
            legend=dict(orientation="h", y=-0.22),
            margin=dict(l=10, r=10, t=42, b=10),
        )
        st.plotly_chart(fig_gap, width="stretch")

    with st.expander("Inspect GridSearchCV Best Hyperparameters & Untuned vs. Tuned Validation Lift"):
        hp_rows = []
        for mname, mdata in results["models"].items():
            hp_rows.append(
                {
                    "Model": mname,
                    "Untuned Val AUC": mdata["baseline_val"]["roc_auc"],
                    "Tuned Val AUC": mdata["tuned_val"]["roc_auc"],
                    "Val AUC Lift": round(mdata["tuned_val"]["roc_auc"] - mdata["baseline_val"]["roc_auc"], 4),
                    "Train 5F-CV AUC": mdata["train_cv_roc_auc"],
                    "Best Hyperparameters": json.dumps(mdata["best_params"]),
                }
            )
        st.dataframe(pd.DataFrame(hp_rows), width="stretch", hide_index=True)

with tab_thresh:
    st.subheader("Post-Processing Operating Threshold Simulator (Held-Out Test Set, n=275)")
    tc1, tc2 = st.columns([1.2, 1.8])
    with tc1:
        sel_model = st.selectbox("Select Tuned Model", list(tuned_models.keys()), index=3)
        threshold = st.slider(
            "Decision Probability Threshold (t)",
            min_value=0.10,
            max_value=0.90,
            value=0.50,
            step=0.02,
            help="Lower threshold increases Sensitivity/TPR (fewer missed bleaching reefs) at the cost of extra False Positives.",
        )
        probs = tuned_models[sel_model].predict_proba(X_test)[:, 1]
        m_live = compute_classification_metrics(y_test, probs, threshold=threshold)
        cm = m_live["confusion_matrix"]

        r1a, r1b = st.columns(2)
        r1a.metric("TPR (Sensitivity)", f"{m_live['tpr']:.4f}", f"Missed Bleaching (FN): {cm['fn']}")
        r1b.metric("TNR (Specificity)", f"{m_live['tnr']:.4f}", f"False Alarms (FP): {cm['fp']}")
        r2a, r2b = st.columns(2)
        r2a.metric("Precision (PPV)", f"{m_live['precision']:.4f}")
        r2b.metric("F1-Score / MCC", f"{m_live['f1']:.4f}", f"MCC = {m_live['mcc']:.4f}")

    with tc2:
        cm_mat = np.array([[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]])
        fig_cm = px.imshow(
            cm_mat,
            text_auto=True,
            color_continuous_scale="Blues",
            x=["Predicted: No Stress (0)", "Predicted: Stressed (1)"],
            y=["Actual: No Stress (0)", "Actual: Stressed (1)"],
            title=f"{sel_model} — Held-Out Test Confusion Matrix at Threshold t = {threshold:.2f}",
            height=380,
        )
        fig_cm.update_traces(textfont_size=18)
        fig_cm.update_coloraxes(showscale=False)
        st.plotly_chart(fig_cm, width="stretch")

    # Calibration curve comparison
    fig_cal = go.Figure()
    for mname, pipe in tuned_models.items():
        p = pipe.predict_proba(X_test)[:, 1]
        fp_c, mp_c = calibration_curve(y_test, p, n_bins=8, strategy="quantile")
        fig_cal.add_trace(
            go.Scatter(
                x=mp_c,
                y=fp_c,
                mode="lines+markers",
                name=f"{mname} (Brier={results['models'][mname]['heldout_test']['brier']:.4f})",
                line=dict(color=MODEL_COLORS[mname], width=2),
            )
        )
    fig_cal.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Perfect Calibration", line=dict(dash="dash", color="#64748B")))
    fig_cal.update_layout(
        title="Probability Calibration Reliability Diagram (Held-Out Test Set)",
        xaxis_title="Mean Predicted Bleaching Probability",
        yaxis_title="Observed Fraction of Stressed Reefs",
        height=370,
    )
    st.plotly_chart(fig_cal, width="stretch")

with tab_imp:
    st.subheader("Champion Feature Importance & Preprocessing/Target Ablation Study")
    ci1, ci2 = st.columns([1.15, 1.0])
    with ci1:
        champ_pipe = tuned_models[results["champion_model"]["name"]]
        raw_names = [n.split("__", 1)[-1] for n in champ_pipe.named_steps["pre"].get_feature_names_out()]
        mdi_df = pd.DataFrame(
            {"Feature": raw_names, "MDI Importance": champ_pipe.named_steps["clf"].feature_importances_}
        ).sort_values("MDI Importance", ascending=False).head(15)
        fig_imp = px.bar(
            mdi_df.iloc[::-1],
            x="MDI Importance",
            y="Feature",
            orientation="h",
            text=mdi_df.iloc[::-1]["MDI Importance"].round(3),
            color_discrete_sequence=["#0E7490"],
            title=f"Top 15 Mean Decrease in Impurity Features ({results['champion_model']['name']})",
            height=460,
        )
        st.plotly_chart(fig_imp, width="stretch")

    with ci2:
        st.markdown("#### Quantitative Ablation Results (A1–A5)")
        ab_rows = []
        for k, v in results["ablations"].items():
            ab_rows.append(
                {
                    "Experiment": k,
                    "Feats": v["n_features"],
                    "Test AUC": v["heldout_test_roc_auc"],
                    "Test F1": v["heldout_test_f1"],
                    "Spatial CV AUC": f"{v['spatial_cv_roc_auc']:.4f} ± {v['spatial_cv_roc_auc_std']:.3f}",
                }
            )
        st.dataframe(pd.DataFrame(ab_rows), width="stretch", hide_index=True)
        st.markdown(
            """
            <div class="callout-card">
                <b>Why Ablation A3 Beats A1 on Unseen Countries:</b>
                On random splits all variants sit near 0.999, hiding preprocessing gains.
                Under Country-Blocked Spatial CV, adding derived weather and ecological features plus KNN imputation and RobustScaler
                raises unseen-country ROC-AUC from <b>0.8337 ± 0.155</b> (A1) to <b>0.8738 ± 0.094</b> (A3), a <b>+4.01 pp gain</b>
                with <b>39% lower cross-country variance</b>.
            </div>
            """,
            unsafe_allow_html=True,
        )

with tab_live:
    st.subheader("Interactive Live Model Trainer (Train Custom Hyperparameters on 80/20 Split)")
    lc1, lc2 = st.columns([1.0, 1.5])
    with lc1:
        algo_choice = st.selectbox("Choose Algorithm", ["Random Forest", "XGBoost", "Logistic Regression", "K-Nearest Neighbors"])
        if algo_choice == "Random Forest":
            n_est = st.slider("n_estimators", 50, 500, 200, step=50)
            m_depth = st.slider("max_depth (0 = unlimited)", 2, 20, 12)
            min_leaf = st.slider("min_samples_leaf", 1, 10, 1)
            custom_clf = RandomForestClassifier(
                n_estimators=n_est, max_depth=None if m_depth == 0 else m_depth, min_samples_leaf=min_leaf, random_state=RANDOM_STATE, n_jobs=-1
            )
        elif algo_choice == "XGBoost":
            n_est = st.slider("n_estimators", 50, 400, 150, step=50)
            m_depth = st.slider("max_depth", 2, 10, 5)
            lr = st.select_slider("learning_rate", options=[0.01, 0.03, 0.05, 0.08, 0.15, 0.30], value=0.08)
            reg_l = st.select_slider("reg_lambda (L2)", options=[0.5, 1.0, 3.0, 5.0, 10.0], value=1.0)
            custom_clf = XGBClassifier(
                n_estimators=n_est, max_depth=m_depth, learning_rate=lr, reg_lambda=reg_l, eval_metric="logloss", random_state=RANDOM_STATE, n_jobs=4
            )
        elif algo_choice == "Logistic Regression":
            c_val = st.select_slider("Inverse Regularization (C)", options=[0.01, 0.05, 0.25, 1.0, 5.0, 20.0], value=1.0)
            cw = st.selectbox("Class Weight", [None, "balanced"])
            custom_clf = LogisticRegression(C=c_val, class_weight=cw, max_iter=3000, random_state=RANDOM_STATE)
        else:
            k_nn = st.slider("n_neighbors (k)", 3, 35, 9, step=2)
            wt = st.selectbox("weights", ["distance", "uniform"])
            met = st.selectbox("metric", ["manhattan", "euclidean"])
            custom_clf = KNeighborsClassifier(n_neighbors=k_nn, weights=wt, metric=met)

        train_now = st.button("Train Custom Model on Train+Val & Evaluate on Test", type="primary", width="stretch")

    with lc2:
        if train_now:
            with st.spinner(f"Training custom {algo_choice} pipeline..."):
                custom_pipe = Pipeline([("pre", build_preprocessor()), ("clf", custom_clf)])
                custom_pipe.fit(X_trainval, y_trainval)
                c_probs = custom_pipe.predict_proba(X_test)[:, 1]
                c_m = compute_classification_metrics(y_test, c_probs, threshold=0.50)

                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Held-Out ROC-AUC", f"{c_m['roc_auc']:.4f}")
                m2.metric("Held-Out F1", f"{c_m['f1']:.4f}")
                m3.metric("TPR / TNR", f"{c_m['tpr']:.3f} / {c_m['tnr']:.3f}")
                m4.metric("Brier Score", f"{c_m['brier']:.4f}")

                st.success(f"Custom {algo_choice} trained cleanly inside leak-free KNN+RobustScaler pipeline.")
                st.json(c_m)
        else:
            st.info("Configure hyperparameters on the left and click **Train Custom Model** to run live training and untouched test evaluation.")
