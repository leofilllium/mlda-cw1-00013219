"""Generate the eight 300-DPI Matplotlib/Seaborn figures used in the report and notebook."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import mannwhitneyu
from sklearn.calibration import calibration_curve

from src.data_pipeline import CATEGORICAL_FEATURES, NUMERIC_FEATURES, PROCESSED_DIR, PROJECT_ROOT, RAW_DIR
from src.modeling import MODELS_DIR, RANDOM_STATE

FIGURES_DIR = PROJECT_ROOT / "figures"

PALETTE = {
    "no_stress": "#1B6B93",
    "stress": "#D94F30",
    "watch": "#E8A838",
    "warning": "#E07A2B",
    "alert_1": "#D94F30",
    "alert_2": "#8E1B24",
    "unmonitored": "#8FA3B0",
    "climate": "#0E7490",
    "geo": "#3B5998",
    "bio": "#2E8B57",
    "aviation": "#8B5CF6",
    "meta": "#64748B",
}

MODEL_COLORS = {
    "Logistic Regression": "#3B82F6",
    "K-Nearest Neighbors": "#10B981",
    "RBF Support Vector Machine": "#8B5CF6",
    "Random Forest": "#F59E0B",
    "XGBoost": "#DC2626",
}


def _apply_style() -> None:
    sns.set_theme(style="whitegrid", context="paper")
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "xtick.labelsize": 8.8,
            "ytick.labelsize": 8.8,
            "legend.fontsize": 8.5,
            "figure.dpi": 300,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def _feature_source_group(feat: str) -> str:
    if any(k in feat for k in ["wind", "air_temp", "precip", "dry_months", "thermal_wind", "has_climate"]):
        return "Climate (ERA5)"
    if any(k in feat for k in ["species", "obs", "shannon", "pielou", "reef_indicator", "megafauna"]):
        return "Biodiversity (OBIS/GBIF)"
    if any(k in feat for k in ["airport", "hub", "tourism"]):
        return "Aviation (OpenFlights)"
    if any(k in feat for k in ["lat", "hemisphere", "centroid", "season", "months"]):
        return "Geography & Seasonality"
    return "Site Metadata"


def generate_all_figures() -> list[Path]:
    """Generate and save all eight PNG figures."""
    _apply_style()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    master = pd.read_csv(PROCESSED_DIR / "master_all_spots.csv")
    reef = pd.read_csv(PROCESSED_DIR / "reef_modeling_dataset.csv")
    unmon = pd.read_csv(PROCESSED_DIR / "unmonitored_tropical_predictions.csv")
    raw_spots = pd.read_csv(RAW_DIR / "spots.csv")
    raw_clim = pd.read_csv(RAW_DIR / "monthly_climate.csv")
    with open(PROCESSED_DIR / "data_audit.json", encoding="utf-8") as fh:
        audit = json.load(fh)
    with open(MODELS_DIR / "experiment_results.json", encoding="utf-8") as fh:
        results = json.load(fh)
    tuned_models = joblib.load(MODELS_DIR / "all_tuned_models.joblib")

    saved: list[Path] = []

    # Figure 1: global map and latitude profile
    fig = plt.figure(figsize=(11.5, 5.2))
    gs = fig.add_gridspec(1, 2, width_ratios=[4.2, 1.0], wspace=0.08)
    ax_map = fig.add_subplot(gs[0])
    ax_lat = fig.add_subplot(gs[1], sharey=ax_map)

    other_unmon = master[master["bleaching_status"].isna() & (master["abs_lat"] > 35.0)]
    trop_unmon = master[master["bleaching_status"].isna() & (master["abs_lat"] <= 35.0)]

    ax_map.scatter(
        other_unmon["lon"], other_unmon["lat"], s=7, c="#CBD5E1", alpha=0.45, label=f"Temperate Unmonitored (n={len(other_unmon)})", linewidths=0
    )
    ax_map.scatter(
        trop_unmon["lon"], trop_unmon["lat"], s=11, c="#64748B", alpha=0.55, marker="^", label=f"Tropical Unmonitored Candidates (n={len(trop_unmon)})", linewidths=0
    )
    tier_specs = [
        ("no_stress", "No Stress", PALETTE["no_stress"], 15),
        ("watch", "Watch", PALETTE["watch"], 16),
        ("warning", "Warning", PALETTE["warning"], 22),
        ("alert_1", "Alert Level 1", PALETTE["alert_1"], 28),
        ("alert_2", "Alert Level 2", PALETTE["alert_2"], 34),
    ]
    for code, lbl, col, sz in tier_specs:
        sub = reef[reef["bleaching_status"] == code]
        ax_map.scatter(sub["lon"], sub["lat"], s=sz, c=col, alpha=0.85, edgecolors="white", linewidths=0.25, label=f"{lbl} (n={len(sub)})")

    ax_map.axhline(35, color="#94A3B8", linestyle="--", linewidth=0.8, alpha=0.7)
    ax_map.axhline(-35, color="#94A3B8", linestyle="--", linewidth=0.8, alpha=0.7)
    ax_map.axhline(0, color="#475569", linestyle=":", linewidth=0.8, alpha=0.6)
    ax_map.set_xlim(-180, 180)
    ax_map.set_ylim(-60, 72)
    ax_map.set_xlabel("Longitude (°)")
    ax_map.set_ylabel("Latitude (°)")
    ax_map.set_title("A. Global OpenWaterAtlas Sites (n=2,928) & NOAA CRW Coral Bleaching Status (n=1,373)")
    ax_map.legend(loc="lower left", ncol=2, frameon=True, facecolor="white", framealpha=0.92, fontsize=7.6)

    sns.kdeplot(y=reef[reef["thermal_stress"] == 0]["lat"], ax=ax_lat, color=PALETTE["no_stress"], fill=True, alpha=0.35, label="No Stress")
    sns.kdeplot(y=reef[reef["thermal_stress"] == 1]["lat"], ax=ax_lat, color=PALETTE["stress"], fill=True, alpha=0.35, label="Stressed")
    ax_lat.axhline(0, color="#475569", linestyle=":", linewidth=0.8)
    ax_lat.set_xlabel("Density")
    ax_lat.set_ylabel("")
    ax_lat.set_title("B. Latitudinal\nProfile")
    ax_lat.tick_params(labelleft=False)
    ax_lat.legend(loc="upper right", fontsize=7.5, frameon=True)

    p1 = FIGURES_DIR / "fig01_global_reef_bleaching_map.png"
    fig.savefig(p1)
    plt.close(fig)
    saved.append(p1)

    # Figure 2: missingness rates and data audit counts
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.7))

    raw_miss_cols = [
        ("visibility_m_avg", "Visibility (raw, DROPPED)"),
        ("min_depth_m", "Min Depth (raw, DROPPED)"),
        ("max_depth_m", "Max Depth (raw, DROPPED)"),
        ("water_temp_c_min", "Water Temp Min/Max (DROPPED)"),
        ("current_strength", "Current Strength (DROPPED)"),
        ("mpa_name", "MPA Name (leak, DROPPED)"),
        ("bleaching_dhw", "Bleaching DHW (leak, EXCLUDED)"),
        ("bleaching_status", "Bleaching Status (TARGET)"),
        ("best_months", "Best Months (retained + flag)"),
        ("difficulty", "Difficulty (encoded 'unknown')"),
    ]
    miss_vals = [raw_spots[c].isna().mean() * 100.0 for c, _ in raw_miss_cols]
    # Add multi-source join missingness inside reef cohort
    miss_labels = [lbl for _, lbl in raw_miss_cols] + [
        "OBIS/GBIF Species (reef join)",
        "ERA5 Climate (reef join)",
    ]
    miss_vals += [
        (1.0 - reef["has_species_data"].mean()) * 100.0,
        (1.0 - reef["has_climate_data"].mean()) * 100.0,
    ]
    colors_m = [
        "#DC2626" if "DROPPED" in lbl else ("#7C3AED" if ("EXCLUDED" in lbl or "TARGET" in lbl) else "#0E7490")
        for lbl in miss_labels
    ]
    y_pos = np.arange(len(miss_labels))
    ax1.barh(y_pos, miss_vals, color=colors_m, alpha=0.88)
    ax1.axvline(75, color="#991B1B", linestyle="--", linewidth=1.0, label="75% Drop Threshold")
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(miss_labels, fontsize=8.2)
    ax1.invert_yaxis()
    ax1.set_xlabel("Missingness (%)")
    ax1.set_xlim(0, 108)
    ax1.set_title("A. Structural Missingness & Feature Retention Audit")
    for i, v in enumerate(miss_vals):
        ax1.text(v + 1.2, i, f"{v:.1f}%", va="center", fontsize=7.8)
    ax1.legend(loc="lower right", fontsize=8)

    # Panel B: Real anomalies detected across tables (log scale counts)
    ed = audit["errors_detected"]
    anom_items = [
        ("OBIS/GBIF Missing Obs. Years", ed["species_missing_year_rows"]),
        ("Pre-1950 Archival Species Records", ed["species_pre_1950_archival_rows"]),
        ("OBIS/GBIF Missing Taxonomic Family", ed["species_missing_family_rows"]),
        ("Pre-1800 Linnaean / Whaling Logs", ed["species_pre_1800_whaling_logbook_rows"]),
        ("NOAA 'no_stress' Missing DHW", ed["noaa_no_stress_missing_dhw"]),
        ("NOAA 'no_stress' w/ Residual DHW>0", ed["noaa_no_stress_with_residual_dhw_gt_0"]),
        ("Repeated Slugs Across Countries", ed["repeated_slug_strings_across_countries"]),
        ("NOAA 'watch' w/ DHW ≥ 4.0", ed["noaa_watch_with_dhw_ge_4"]),
        ("Ultra-Rare Activity / Expert Labels", ed["rare_activity_rows_consolidated"] + ed["rare_expert_difficulty_rows_consolidated"]),
        ("Co-located Coordinate Pairs", ed["colocated_coordinate_pairs"]),
        ("Impossible Future Years (2107, 2930)", ed["species_future_year_rows"]),
    ]
    a_labels = [x[0] for x in anom_items]
    a_counts = [x[1] for x in anom_items]
    y_a = np.arange(len(a_labels))
    ax2.barh(y_a, a_counts, color="#D97706", alpha=0.88)
    ax2.set_xscale("log")
    ax2.set_yticks(y_a)
    ax2.set_yticklabels(a_labels, fontsize=8.2)
    ax2.invert_yaxis()
    ax2.set_xlabel("Affected Records (log scale)")
    ax2.set_xlim(1, 35000)
    ax2.set_title("B. Empirical Data Quality Anomalies Audited Across 6 Tables")
    for i, v in enumerate(a_counts):
        ax2.text(v * 1.18, i, f"{v:,}", va="center", fontsize=7.8)

    fig.tight_layout()
    p2 = FIGURES_DIR / "fig02_missingness_and_data_audit.png"
    fig.savefig(p2)
    plt.close(fig)
    saved.append(p2)

    # Figure 3: feature distributions split by thermal stress
    eda_feats = [
        ("abs_lat", "Absolute Latitude (°)"),
        ("air_temp_mean", "Mean Air Temperature (°C)"),
        ("air_temp_range", "Annual Temp. Range (°C)"),
        ("wind_p50_mean", "Median Wind Speed (knots)"),
        ("thermal_wind_stress_idx", "Thermal-Wind Stress Index"),
        ("precip_mean", "Mean Daily Precipitation (mm)"),
        ("shannon_diversity", "Marine Shannon Diversity (H')"),
        ("log_nearest_hub_km", "log(1 + Nearest Hub Distance km)"),
    ]
    fig, axes = plt.subplots(2, 4, figsize=(12.2, 5.8))
    for ax, (col, label) in zip(axes.ravel(), eda_feats):
        s0 = reef.loc[reef["thermal_stress"] == 0, col].dropna()
        s1 = reef.loc[reef["thermal_stress"] == 1, col].dropna()
        sns.kdeplot(s0, ax=ax, color=PALETTE["no_stress"], fill=True, alpha=0.30, linewidth=1.5, label="No Stress")
        sns.kdeplot(s1, ax=ax, color=PALETTE["stress"], fill=True, alpha=0.30, linewidth=1.5, label="Stressed")
        _, pval = mannwhitneyu(s0, s1, alternative="two-sided")
        p_txt = "p < 0.001" if pval < 0.001 else f"p = {pval:.3f}"
        ax.set_title(f"{label}\n(MW-U {p_txt})", fontsize=9.2)
        ax.set_xlabel("")
        ax.set_ylabel("")
    axes[0, 0].legend(loc="upper right", fontsize=8, frameon=True)
    fig.suptitle("Distributions of Key Multi-Source Features Stratified by Coral Thermal Bleaching Stress", fontsize=12, fontweight="bold", y=1.01)
    fig.tight_layout()
    p3 = FIGURES_DIR / "fig03_eda_distributions_by_stress.png"
    fig.savefig(p3)
    plt.close(fig)
    saved.append(p3)

    # Figure 4: Spearman correlation heatmap
    corr_cols = [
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
        "log_species_richness",
        "shannon_diversity",
        "reef_indicator_ratio",
        "log_nearest_airport_km",
        "log_nearest_hub_km",
        "tourism_accessibility_idx",
    ]
    pretty_names = {
        "thermal_stress": "Thermal Stress (Target)",
        "abs_lat": "Abs. Latitude",
        "hemisphere_north": "Northern Hem.",
        "air_temp_mean": "Air Temp Mean",
        "air_temp_min": "Air Temp Min",
        "air_temp_max": "Air Temp Max",
        "air_temp_range": "Air Temp Range",
        "wind_p50_mean": "Wind p50 Mean",
        "wind_gust_ratio": "Wind Gust Ratio",
        "precip_mean": "Precip. Mean",
        "dry_months_count": "Dry Months",
        "thermal_wind_stress_idx": "Thermal-Wind Idx",
        "log_species_richness": "log(Species)",
        "shannon_diversity": "Shannon H'",
        "reef_indicator_ratio": "Reef Taxa Ratio",
        "log_nearest_airport_km": "log(Airport km)",
        "log_nearest_hub_km": "log(Hub km)",
        "tourism_accessibility_idx": "Tourism Access Idx",
    }
    corr_mat = reef[corr_cols].rename(columns=pretty_names).corr(method="spearman")
    mask = np.triu(np.ones_like(corr_mat, dtype=bool), k=1)
    fig, ax = plt.subplots(figsize=(10.8, 8.8))
    sns.heatmap(
        corr_mat,
        mask=mask,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        center=0.0,
        vmin=-1.0,
        vmax=1.0,
        square=True,
        linewidths=0.4,
        cbar_kws={"shrink": 0.78, "label": "Spearman Rank Correlation (ρ)"},
        annot_kws={"size": 7.2},
        ax=ax,
    )
    ax.set_title("Spearman Correlation Matrix Across Joined Climatology, Biodiversity, Aviation & Engineered Features")
    plt.xticks(rotation=42, ha="right")
    fig.tight_layout()
    p4 = FIGURES_DIR / "fig04_correlation_heatmap.png"
    fig.savefig(p4)
    plt.close(fig)
    saved.append(p4)

    # Figure 5: NOAA DHW vs status check and monthly temperature curves
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.5))
    order_st = ["no_stress", "watch", "warning", "alert_1", "alert_2"]
    lbl_st = ["No Stress", "Watch", "Warning", "Alert 1", "Alert 2"]
    sub_dhw = reef.dropna(subset=["bleaching_dhw"])
    sns.boxplot(
        data=sub_dhw,
        x="bleaching_status",
        y="bleaching_dhw",
        order=order_st,
        hue="bleaching_status",
        hue_order=order_st,
        palette=[PALETTE[k] for k in order_st],
        legend=False,
        fliersize=3.2,
        ax=ax1,
    )
    ax1.axhline(4.0, color="#DC2626", linestyle="--", linewidth=0.9, label="NOAA Alert 1 Threshold (4 °C-wks)")
    ax1.axhline(8.0, color="#7F1D1D", linestyle=":", linewidth=0.9, label="NOAA Alert 2 Threshold (8 °C-wks)")
    ax1.set_xticks(range(len(lbl_st)))
    ax1.set_xticklabels(lbl_st)
    ax1.set_xlabel("NOAA CRW Bleaching Alert Tier")
    ax1.set_ylabel("Degree Heating Weeks (DHW, °C-weeks)")
    ax1.set_title("A. NOAA DHW vs. Status Audit (Target Leak Proof)", fontsize=10.8)
    ax1.legend(loc="upper left", fontsize=7.8)

    # Panel B: Monthly climate seasonal cycle (air temp) for stressed vs non-stressed reef spots
    clim_reef = raw_clim.merge(reef[["id", "thermal_stress", "hemisphere_north"]], left_on="spot_id", right_on="id", how="inner")
    for stress_val, hemi_val, col, ls, lbl in [
        (1, 1, "#D94F30", "-", "Stressed — N. Hemisphere"),
        (0, 1, "#1B6B93", "-", "No Stress — N. Hemisphere"),
        (1, 0, "#E8A838", "--", "Stressed — S. Hemisphere"),
        (0, 0, "#0F766E", "--", "No Stress — S. Hemisphere"),
    ]:
        sub_c = clim_reef[(clim_reef["thermal_stress"] == stress_val) & (clim_reef["hemisphere_north"] == hemi_val)]
        monthly = sub_c.groupby("month")["air_temp_c_mean"].agg(["mean", "sem"]).reset_index()
        ax2.plot(monthly["month"], monthly["mean"], color=col, linestyle=ls, marker="o", markersize=4, linewidth=1.8, label=lbl)
        ax2.fill_between(monthly["month"], monthly["mean"] - 1.96 * monthly["sem"], monthly["mean"] + 1.96 * monthly["sem"], color=col, alpha=0.12)
    ax2.set_xticks(range(1, 13))
    ax2.set_xticklabels(["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"])
    ax2.set_xlabel("Calendar Month (ERA5 2019–2023 Climatology)")
    ax2.set_ylabel("Mean Air Temperature (°C, ±95% CI)")
    ax2.set_title("B. Seasonal Thermal Envelopes: Stressed vs. Non-Stressed Reefs", fontsize=10.8)
    ax2.legend(loc="lower right", fontsize=7.8, frameon=True)

    fig.tight_layout(w_pad=2.4)
    p5 = FIGURES_DIR / "fig05_noaa_dhw_audit_and_seasonality.png"
    fig.savefig(p5)
    plt.close(fig)
    saved.append(p5)

    # Figure 6: ROC, precision-recall, and calibration curves on test split
    from sklearn.model_selection import train_test_split

    all_features = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    X = reef[all_features]
    y = reef["thermal_stress"].to_numpy(dtype=int)
    _, idx_test = train_test_split(np.arange(len(reef)), test_size=0.20, stratify=y, random_state=RANDOM_STATE)
    X_test, y_test = X.iloc[idx_test], y[idx_test]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13.0, 4.2))
    for mname, mdata in results["models"].items():
        col = MODEL_COLORS[mname]
        rc = results["curves"]["roc"][mname]
        pc = results["curves"]["pr"][mname]
        ax1.plot(rc["fpr"], rc["tpr"], color=col, linewidth=1.8, label=f"{mname} (AUC={rc['auc']:.3f})")
        ax2.plot(pc["recall"], pc["precision"], color=col, linewidth=1.8, label=f"{mname} (AP={pc['pr_auc']:.3f})")

        probs = tuned_models[mname].predict_proba(X_test)[:, 1]
        frac_pos, mean_pred = calibration_curve(y_test, probs, n_bins=8, strategy="quantile")
        ax3.plot(mean_pred, frac_pos, marker="o", markersize=4, color=col, linewidth=1.6, label=f"{mname} (Brier={mdata['heldout_test']['brier']:.3f})")

    ax1.plot([0, 1], [0, 1], "k--", linewidth=0.9, alpha=0.6)
    ax1.set_xlabel("False Positive Rate (1 − Specificity)")
    ax1.set_ylabel("True Positive Rate (Sensitivity)")
    ax1.set_title("A. Held-Out Test ROC Curves (n=275)")
    ax1.legend(loc="lower right", fontsize=7.3, frameon=True)

    ax2.axhline(y_test.mean(), color="k", linestyle="--", linewidth=0.9, alpha=0.6, label=f"No-Skill ({y_test.mean():.2f})")
    ax2.set_xlabel("Recall (Sensitivity)")
    ax2.set_ylabel("Precision (PPV)")
    ax2.set_title("B. Precision–Recall Curves")
    ax2.legend(loc="lower left", fontsize=7.3, frameon=True)

    ax3.plot([0, 1], [0, 1], "k--", linewidth=0.9, alpha=0.6, label="Perfect Calibration")
    ax3.set_xlabel("Mean Predicted Stress Probability")
    ax3.set_ylabel("Observed Fraction of Stressed Reefs")
    ax3.set_title("C. Probability Calibration (Reliability)")
    ax3.legend(loc="upper left", fontsize=7.0, frameon=True)

    fig.tight_layout()
    p6 = FIGURES_DIR / "fig06_roc_pr_calibration_curves.png"
    fig.savefig(p6)
    plt.close(fig)
    saved.append(p6)

    # Figure 7: stratified vs country-blocked CV and confusion matrix
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.6), gridspec_kw={"width_ratios": [1.55, 1.0]})
    mnames = list(results["models"].keys())
    short_names = ["LogReg", "KNN", "RBF-SVC", "Random\nForest", "XGBoost"]
    test_aucs = [results["models"][m]["heldout_test"]["roc_auc"] for m in mnames]
    spat_means = [results["models"][m]["spatial_country_cv"]["fold_roc_auc_mean"] for m in mnames]
    spat_stds = [results["models"][m]["spatial_country_cv"]["fold_roc_auc_std"] for m in mnames]

    x = np.arange(len(mnames))
    w = 0.35
    b1 = ax1.bar(x - w / 2, test_aucs, w, color="#1B6B93", alpha=0.9, label="Stratified Held-Out Test ROC-AUC")
    b2 = ax1.bar(
        x + w / 2,
        spat_means,
        w,
        yerr=spat_stds,
        capsize=4,
        color="#D94F30",
        alpha=0.88,
        error_kw={"elinewidth": 1.1, "ecolor": "#475569"},
        label="Country-Blocked Spatial 5-Fold CV ROC-AUC (±1 SD)",
    )
    ax1.set_xticks(x)
    ax1.set_xticklabels(short_names)
    ax1.set_ylim(0.50, 1.08)
    ax1.set_ylabel("ROC-AUC")
    ax1.set_title("A. Spatial Autocorrelation Gap: Stratified Test vs. Unseen-Country CV")
    ax1.legend(loc="lower right", fontsize=8, frameon=True)
    for rect in b1:
        ax1.text(rect.get_x() + rect.get_width() / 2, rect.get_height() + 0.012, f"{rect.get_height():.4f}", ha="center", va="bottom", fontsize=7.4, fontweight="bold")
    for rect, sd in zip(b2, spat_stds):
        ax1.text(rect.get_x() + rect.get_width() / 2, rect.get_height() + sd + 0.012, f"{rect.get_height():.3f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#991B1B")

    # Panel B: Champion Model Confusion Matrix on Held-Out Test
    champ_name = results["champion_model"]["name"]
    cm_dict = results["models"][champ_name]["heldout_test"]["confusion_matrix"]
    cm_arr = np.array([[cm_dict["tn"], cm_dict["fp"]], [cm_dict["fn"], cm_dict["tp"]]])
    cm_pct = cm_arr / cm_arr.sum() * 100.0
    annot_txt = np.array([[f"{cm_arr[i, j]}\n({cm_pct[i, j]:.1f}%)" for j in range(2)] for i in range(2)])
    sns.heatmap(
        cm_arr,
        annot=annot_txt,
        fmt="",
        cmap="Blues",
        cbar=False,
        xticklabels=["Pred: No Stress", "Pred: Stressed"],
        yticklabels=["Actual: No Stress", "Actual: Stressed"],
        annot_kws={"size": 11, "weight": "bold"},
        ax=ax2,
    )
    ax2.set_title(f"B. Champion ({champ_name})\nHeld-Out Test Confusion Matrix (n=275)")

    fig.tight_layout()
    p7 = FIGURES_DIR / "fig07_stratified_vs_spatial_cv_and_cm.png"
    fig.savefig(p7)
    plt.close(fig)
    saved.append(p7)

    # Figure 8: top 15 feature importances and unmonitored site risk histogram
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 5.0), gridspec_kw={"width_ratios": [1.35, 1.0]})
    champ_pipe = tuned_models[champ_name]
    pre_fitted = champ_pipe.named_steps["pre"]
    clf_fitted = champ_pipe.named_steps["clf"]
    if hasattr(clf_fitted, "feature_importances_"):
        raw_names = [n.split("__", 1)[-1] for n in pre_fitted.get_feature_names_out()]
        mdi_df = pd.DataFrame(
            {"feature": raw_names, "importance": clf_fitted.feature_importances_}
        ).sort_values("importance", ascending=False).head(15)
        mdi_df["source"] = mdi_df["feature"].apply(_feature_source_group)
        src_colors = {
            "Climate (ERA5)": PALETTE["climate"],
            "Geography & Seasonality": PALETTE["geo"],
            "Biodiversity (OBIS/GBIF)": PALETTE["bio"],
            "Aviation (OpenFlights)": PALETTE["aviation"],
            "Site Metadata": PALETTE["meta"],
        }
        bar_cols = [src_colors[s] for s in mdi_df["source"]]
        y_f = np.arange(len(mdi_df))
        ax1.barh(y_f, mdi_df["importance"], color=bar_cols, alpha=0.92)
        for i, v in enumerate(mdi_df["importance"]):
            ax1.text(v + 0.0025, i, f"{v:.3f}", va="center", fontsize=7.6)
        ax1.set_yticks(y_f)
        ax1.set_yticklabels(mdi_df["feature"], fontsize=8.3)
        ax1.invert_yaxis()
        ax1.set_xlim(0, mdi_df["importance"].max() * 1.18)
        ax1.set_xlabel("Mean Decrease in Gini Impurity (MDI Importance)")
        ax1.set_title(f"A. Top 15 Multi-Source Feature Importances ({champ_name})")
        handles = [plt.Rectangle((0, 0), 1, 1, color=c, label=k) for k, c in src_colors.items()]
        ax1.legend(handles=handles, loc="lower right", fontsize=7.6, frameon=True)

    # Panel B: Predicted bleaching probability distribution on 529 unmonitored tropical sites by MPA status
    unmon_mpa = unmon[unmon["in_mpa_flag"] == 1]["predicted_stress_prob"]
    unmon_non = unmon[unmon["in_mpa_flag"] == 0]["predicted_stress_prob"]
    bins = np.linspace(0, 1, 21)
    ax2.hist(unmon_non, bins=bins, color="#D94F30", alpha=0.65, label=f"Outside MPA (n={len(unmon_non)})", edgecolor="white")
    ax2.hist(unmon_mpa, bins=bins, color="#1B6B93", alpha=0.75, label=f"Inside MPA (n={len(unmon_mpa)})", edgecolor="white")
    ax2.axvline(0.65, color="#7F1D1D", linestyle="--", linewidth=1.2, label="High-Risk Tier (≥ 0.65)")
    ax2.set_xlabel("Predicted Thermal Bleaching Stress Probability")
    ax2.set_ylabel("Number of Unmonitored Tropical Sites")
    ax2.set_title(f"B. Unmonitored Tropical Reef Screening (n={len(unmon)})")
    ax2.legend(loc="upper center", fontsize=7.8, frameon=True)

    fig.tight_layout()
    p8 = FIGURES_DIR / "fig08_permutation_importance_and_unmonitored.png"
    fig.savefig(p8)
    plt.close(fig)
    saved.append(p8)

    return saved


if __name__ == "__main__":
    paths = generate_all_figures()
    print(f"Saved {len(paths)} figures:")
    for p in paths:
        print(" -", p)
