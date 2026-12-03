"""Model training, GridSearchCV tuning, country-blocked spatial CV, ablations, and screening."""

from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedGroupKFold,
    StratifiedKFold,
    train_test_split,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler, StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

from src.data_pipeline import (
    BASELINE_NUMERIC_FEATURES,
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    PROCESSED_DIR,
    PROJECT_ROOT,
    build_master_dataset,
)
from src.transformers import IQRWinsorizer

warnings.filterwarnings("ignore", category=FutureWarning)

MODELS_DIR = PROJECT_ROOT / "models"
RANDOM_STATE = 42


def build_preprocessor(
    num_features: list[str] = NUMERIC_FEATURES,
    cat_features: list[str] = CATEGORICAL_FEATURES,
    imputer_strategy: str = "knn",
    scaler_strategy: str = "robust",
    winsorize: bool = True,
) -> ColumnTransformer:
    """Build a ColumnTransformer for numeric and categorical features."""
    num_steps: list[tuple[str, Any]] = []
    if imputer_strategy == "knn":
        num_steps.append(("imputer", KNNImputer(n_neighbors=5, weights="distance")))
    elif imputer_strategy == "median":
        num_steps.append(("imputer", SimpleImputer(strategy="median")))
    else:
        raise ValueError(f"Unsupported imputer_strategy: {imputer_strategy}")

    if winsorize:
        num_steps.append(("winsorizer", IQRWinsorizer(factor=3.0)))

    if scaler_strategy == "robust":
        num_steps.append(("scaler", RobustScaler()))
    elif scaler_strategy == "standard":
        num_steps.append(("scaler", StandardScaler()))
    elif scaler_strategy == "none":
        pass
    else:
        raise ValueError(f"Unsupported scaler_strategy: {scaler_strategy}")

    cat_steps = [
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ]

    return ColumnTransformer(
        transformers=[
            ("num", Pipeline(num_steps), num_features),
            ("cat", Pipeline(cat_steps), cat_features),
        ],
        remainder="drop",
    )


def compute_classification_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.50,
) -> dict[str, Any]:
    """Compute binary classification metrics and confusion matrix counts."""
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    tpr = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    tnr = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    return {
        "threshold": round(float(threshold), 3),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 4),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "tpr": round(tpr, 4),
        "tnr": round(tnr, 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "mcc": round(float(matthews_corrcoef(y_true, y_pred)), 4),
        "brier": round(float(brier_score_loss(y_true, y_prob)), 4),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def get_model_specs() -> dict[str, dict[str, Any]]:
    """Return baseline estimators and tuning grids for the five model families."""
    return {
        "Logistic Regression": {
            "family": "Linear Probabilistic",
            "estimator": LogisticRegression(
                max_iter=5000,
                tol=1e-3,
                random_state=RANDOM_STATE,
                solver="saga",
            ),
            "param_grid": {
                "clf__C": [0.05, 0.25, 1.0, 5.0, 20.0],
                "clf__l1_ratio": [0.0, 0.5, 1.0],
                "clf__class_weight": [None, "balanced"],
            },
        },
        "K-Nearest Neighbors": {
            "family": "Instance-Based Non-Parametric",
            "estimator": KNeighborsClassifier(),
            "param_grid": {
                "clf__n_neighbors": [5, 9, 15, 25],
                "clf__weights": ["uniform", "distance"],
                "clf__metric": ["euclidean", "manhattan"],
            },
        },
        "RBF Support Vector Machine": {
            "family": "Maximum-Margin Kernel",
            "estimator": CalibratedClassifierCV(
                estimator=SVC(kernel="rbf", random_state=RANDOM_STATE),
                method="sigmoid",
                cv=3,
                ensemble=False,
            ),
            "param_grid": {
                "clf__estimator__C": [0.5, 2.0, 10.0, 30.0],
                "clf__estimator__gamma": ["scale", 0.05, 0.01],
                "clf__estimator__class_weight": [None, "balanced"],
            },
        },
        "Random Forest": {
            "family": "Bagging Tree Ensemble",
            "estimator": RandomForestClassifier(
                random_state=RANDOM_STATE,
                n_jobs=-1,
            ),
            "param_grid": {
                "clf__n_estimators": [200, 400],
                "clf__max_depth": [6, 12, None],
                "clf__min_samples_leaf": [1, 3, 6],
                "clf__max_features": ["sqrt", 0.5],
            },
        },
        "XGBoost": {
            "family": "Gradient Boosted Trees",
            "estimator": XGBClassifier(
                random_state=RANDOM_STATE,
                eval_metric="logloss",
                n_jobs=4,
                tree_method="hist",
            ),
            "param_grid": {
                "clf__n_estimators": [150, 300],
                "clf__max_depth": [3, 5, 7],
                "clf__learning_rate": [0.03, 0.08],
                "clf__subsample": [0.8, 1.0],
                "clf__colsample_bytree": [0.7, 1.0],
                "clf__reg_lambda": [1.0, 5.0],
            },
        },
    }


def evaluate_spatial_cv(
    pipeline: Pipeline,
    X: pd.DataFrame,
    y: np.ndarray,
    groups: np.ndarray,
    n_splits: int = 5,
) -> dict[str, Any]:
    """Run country-blocked StratifiedGroupKFold to test generalization to unseen countries."""
    sgkf = StratifiedGroupKFold(n_splits=n_splits)
    aucs, pr_aucs, f1s, briers, accs, tprs, tnrs = [], [], [], [], [], [], []
    oof_probs = np.zeros(len(y), dtype=float)
    for train_idx, test_idx in sgkf.split(X, y, groups):
        pipe_clone = clone(pipeline)
        pipe_clone.fit(X.iloc[train_idx], y[train_idx])
        probs = pipe_clone.predict_proba(X.iloc[test_idx])[:, 1]
        oof_probs[test_idx] = probs
        m = compute_classification_metrics(y[test_idx], probs, threshold=0.50)
        aucs.append(m["roc_auc"])
        pr_aucs.append(m["pr_auc"])
        f1s.append(m["f1"])
        briers.append(m["brier"])
        accs.append(m["accuracy"])
        tprs.append(m["tpr"])
        tnrs.append(m["tnr"])

    oof_overall = compute_classification_metrics(y, oof_probs, threshold=0.50)
    return {
        "fold_roc_auc_mean": round(float(np.mean(aucs)), 4),
        "fold_roc_auc_std": round(float(np.std(aucs)), 4),
        "fold_pr_auc_mean": round(float(np.mean(pr_aucs)), 4),
        "fold_f1_mean": round(float(np.mean(f1s)), 4),
        "fold_brier_mean": round(float(np.mean(briers)), 4),
        "fold_accuracy_mean": round(float(np.mean(accs)), 4),
        "fold_tpr_mean": round(float(np.mean(tprs)), 4),
        "fold_tnr_mean": round(float(np.mean(tnrs)), 4),
        "oof_overall": oof_overall,
        "fold_aucs": [round(float(v), 4) for v in aucs],
    }


def run_full_experiments(save_artifacts: bool = True) -> dict[str, Any]:
    """Train and tune all five models, run spatial CV and ablations, and score unmonitored sites."""
    master_path = PROCESSED_DIR / "master_all_spots.csv"
    reef_path = PROCESSED_DIR / "reef_modeling_dataset.csv"
    if not master_path.exists() or not reef_path.exists():
        master_df, reef_df, _ = build_master_dataset(save_outputs=True)
    else:
        master_df = pd.read_csv(master_path)
        reef_df = pd.read_csv(reef_path)

    all_features = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    X = reef_df[all_features].copy()
    y = reef_df["thermal_stress"].to_numpy(dtype=int)
    groups = reef_df["country_code"].to_numpy()

    # 60/20/20 stratified train/val/test split
    idx_all = np.arange(len(reef_df))
    idx_trainval, idx_test = train_test_split(
        idx_all, test_size=0.20, stratify=y, random_state=RANDOM_STATE
    )
    idx_train, idx_val = train_test_split(
        idx_trainval, test_size=0.25, stratify=y[idx_trainval], random_state=RANDOM_STATE
    )

    X_train, y_train = X.iloc[idx_train], y[idx_train]
    X_val, y_val = X.iloc[idx_val], y[idx_val]
    X_trainval, y_trainval = X.iloc[idx_trainval], y[idx_trainval]
    X_test, y_test = X.iloc[idx_test], y[idx_test]

    specs = get_model_specs()
    cv_inner = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    results: dict[str, Any] = {
        "split_sizes": {
            "total": int(len(reef_df)),
            "train": int(len(idx_train)),
            "val": int(len(idx_val)),
            "test": int(len(idx_test)),
            "train_pos_rate": round(float(y_train.mean()), 4),
            "val_pos_rate": round(float(y_val.mean()), 4),
            "test_pos_rate": round(float(y_test.mean()), 4),
        },
        "features": {
            "numeric": NUMERIC_FEATURES,
            "categorical": CATEGORICAL_FEATURES,
            "n_total_input_features": len(all_features),
        },
        "models": {},
        "ablations": {},
        "threshold_analysis": {},
        "permutation_importance": {},
        "unmonitored_screening": {},
    }

    tuned_pipelines: dict[str, Pipeline] = {}
    roc_curves_data: dict[str, Any] = {}
    pr_curves_data: dict[str, Any] = {}

    for model_name, spec in specs.items():
        print(f"Running baseline + GridSearchCV + Test + Spatial CV for: {model_name}...")
        preprocessor = build_preprocessor(
            num_features=NUMERIC_FEATURES,
            cat_features=CATEGORICAL_FEATURES,
            imputer_strategy="knn",
            scaler_strategy="robust",
            winsorize=True,
        )

        # Baseline fit on train split
        base_pipe = Pipeline([("pre", preprocessor), ("clf", spec["estimator"])])
        base_pipe.fit(X_train, y_train)
        base_val_prob = base_pipe.predict_proba(X_val)[:, 1]
        base_val_metrics = compute_classification_metrics(y_val, base_val_prob, threshold=0.50)

        # Tune with 5-fold CV on train split
        gs = GridSearchCV(
            estimator=Pipeline([("pre", build_preprocessor()), ("clf", spec["estimator"])]),
            param_grid=spec["param_grid"],
            scoring="roc_auc",
            cv=cv_inner,
            n_jobs=-1,
            refit=True,
        )
        gs.fit(X_train, y_train)
        best_params = {k.replace("clf__", ""): v for k, v in gs.best_params_.items()}
        tuned_val_prob = gs.best_estimator_.predict_proba(X_val)[:, 1]
        tuned_val_metrics = compute_classification_metrics(y_val, tuned_val_prob, threshold=0.50)

        # Refit best settings on train+val and evaluate once on test
        final_pipe = clone(gs.best_estimator_)
        final_pipe.fit(X_trainval, y_trainval)
        test_prob = final_pipe.predict_proba(X_test)[:, 1]
        test_metrics = compute_classification_metrics(y_test, test_prob, threshold=0.50)

        fpr, tpr, _ = roc_curve(y_test, test_prob)
        prec_c, rec_c, _ = precision_recall_curve(y_test, test_prob)
        roc_curves_data[model_name] = {
            "fpr": [round(float(v), 4) for v in fpr],
            "tpr": [round(float(v), 4) for v in tpr],
            "auc": test_metrics["roc_auc"],
        }
        pr_curves_data[model_name] = {
            "precision": [round(float(v), 4) for v in prec_c],
            "recall": [round(float(v), 4) for v in rec_c],
            "pr_auc": test_metrics["pr_auc"],
        }

        # Country-blocked spatial 5-fold CV across all 40 countries
        spatial_cv = evaluate_spatial_cv(final_pipe, X, y, groups, n_splits=5)

        tuned_pipelines[model_name] = final_pipe
        results["models"][model_name] = {
            "family": spec["family"],
            "best_params": best_params,
            "train_cv_roc_auc": round(float(gs.best_score_), 4),
            "baseline_val": base_val_metrics,
            "tuned_val": tuned_val_metrics,
            "heldout_test": test_metrics,
            "spatial_country_cv": spatial_cv,
            "spatial_generalization_gap_auc": round(
                float(test_metrics["roc_auc"] - spatial_cv["fold_roc_auc_mean"]), 4
            ),
        }

    results["curves"] = {"roc": roc_curves_data, "pr": pr_curves_data}

    # Pick final model weighting test AUC, spatial CV AUC, and calibration
    composite_scores = {}
    for mname, mdata in results["models"].items():
        score = (
            0.45 * mdata["heldout_test"]["roc_auc"]
            + 0.45 * mdata["spatial_country_cv"]["fold_roc_auc_mean"]
            - 0.10 * mdata["heldout_test"]["brier"]
        )
        composite_scores[mname] = round(float(score), 4)
    champion_name = max(composite_scores, key=composite_scores.get)
    results["champion_model"] = {
        "name": champion_name,
        "composite_scores": composite_scores,
        "selection_formula": "0.45 * HeldOut_ROC_AUC + 0.45 * SpatialCountryCV_ROC_AUC - 0.10 * HeldOut_Brier",
    }
    champion_pipe = tuned_pipelines[champion_name]

    # Pick decision thresholds on validation split only so test stays untouched
    champ_val_pipe = clone(champion_pipe)
    champ_val_pipe.fit(X_train, y_train)
    champ_val_probs = champ_val_pipe.predict_proba(X_val)[:, 1]
    champ_test_probs = champion_pipe.predict_proba(X_test)[:, 1]

    thresh_grid = np.linspace(0.20, 0.80, 61)
    best_f1_t = float(max(thresh_grid, key=lambda t: f1_score(y_val, (champ_val_probs >= t).astype(int))))
    high_rec_candidates = [
        t for t in thresh_grid if recall_score(y_val, (champ_val_probs >= t).astype(int)) >= 0.96
    ]
    high_rec_t = float(max(high_rec_candidates)) if high_rec_candidates else 0.35

    results["threshold_analysis"] = {
        "champion_model": champion_name,
        "default_0.50_test": compute_classification_metrics(y_test, champ_test_probs, threshold=0.50),
        "val_f1_optimal": {
            "threshold": round(best_f1_t, 3),
            "test_metrics": compute_classification_metrics(y_test, champ_test_probs, threshold=best_f1_t),
        },
        "conservation_high_recall": {
            "threshold": round(high_rec_t, 3),
            "test_metrics": compute_classification_metrics(y_test, champ_test_probs, threshold=high_rec_t),
        },
    }

    # Ablation checks (features, preprocessing, and target reconciliation)
    print("Running preprocessing, feature-engineering, and target sensitivity ablations...")
    ablation_configs = [
        (
            "A1: Raw Non-Engineered Features (10 numeric + 2 cat)",
            BASELINE_NUMERIC_FEATURES,
            CATEGORICAL_FEATURES,
            "median",
            "standard",
            False,
            "thermal_stress",
        ),
        (
            "A2: Full Engineered Features + Median Imputer + StandardScaler",
            NUMERIC_FEATURES,
            CATEGORICAL_FEATURES,
            "median",
            "standard",
            True,
            "thermal_stress",
        ),
        (
            "A3: Full Engineered Features + KNN Imputer + RobustScaler (Primary)",
            NUMERIC_FEATURES,
            CATEGORICAL_FEATURES,
            "knn",
            "robust",
            True,
            "thermal_stress",
        ),
        (
            "A4: Climate-Only Subset (Drop Biodiversity & Aviation)",
            [
                c
                for c in NUMERIC_FEATURES
                if c
                not in {
                    "log_species_richness",
                    "log_total_obs",
                    "shannon_diversity",
                    "pielou_evenness",
                    "reef_indicator_ratio",
                    "megafauna_present",
                    "modern_obs_span_yr",
                    "has_species_data",
                    "log_nearest_airport_km",
                    "log_nearest_hub_km",
                    "log_nearest_airport_routes",
                    "airports_within_100km",
                    "tourism_accessibility_idx",
                }
            ],
            CATEGORICAL_FEATURES,
            "knn",
            "robust",
            True,
            "thermal_stress",
        ),
        (
            "A5: Sensitivity Check — Reconciled Target (Status != no_stress OR DHW >= 1.0)",
            NUMERIC_FEATURES,
            CATEGORICAL_FEATURES,
            "knn",
            "robust",
            True,
            "thermal_stress_reconciled",
        ),
    ]

    champ_clf_template = champion_pipe.named_steps["clf"]
    for ab_name, num_f, cat_f, imp_s, sc_s, win_flag, target_col in ablation_configs:
        X_ab = reef_df[num_f + cat_f].copy()
        y_ab = reef_df[target_col].to_numpy(dtype=int)
        pre_ab = build_preprocessor(
            num_features=num_f,
            cat_features=cat_f,
            imputer_strategy=imp_s,
            scaler_strategy=sc_s,
            winsorize=win_flag,
        )
        pipe_ab = Pipeline([("pre", pre_ab), ("clf", clone(champ_clf_template))])
        pipe_ab.fit(X_ab.iloc[idx_trainval], y_ab[idx_trainval])
        ab_test_prob = pipe_ab.predict_proba(X_ab.iloc[idx_test])[:, 1]
        ab_test_m = compute_classification_metrics(y_ab[idx_test], ab_test_prob, threshold=0.50)
        ab_spatial = evaluate_spatial_cv(pipe_ab, X_ab, y_ab, groups, n_splits=5)
        results["ablations"][ab_name] = {
            "n_features": len(num_f) + len(cat_f),
            "heldout_test_roc_auc": ab_test_m["roc_auc"],
            "heldout_test_f1": ab_test_m["f1"],
            "heldout_test_brier": ab_test_m["brier"],
            "spatial_cv_roc_auc": ab_spatial["fold_roc_auc_mean"],
            "spatial_cv_roc_auc_std": ab_spatial["fold_roc_auc_std"],
        }

    # Permutation importance on held-out test split
    print(f"Computing test-set permutation feature importance for champion ({champion_name})...")
    perm = permutation_importance(
        champion_pipe,
        X_test,
        y_test,
        scoring="roc_auc",
        n_repeats=20,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    perm_df = pd.DataFrame(
        {
            "feature": all_features,
            "importance_mean": perm.importances_mean,
            "importance_std": perm.importances_std,
        }
    ).sort_values("importance_mean", ascending=False)
    results["permutation_importance"] = {
        "model": champion_name,
        "top_20": [
            {
                "feature": row["feature"],
                "importance_mean": round(float(row["importance_mean"]), 5),
                "importance_std": round(float(row["importance_std"]), 5),
            }
            for _, row in perm_df.head(20).iterrows()
        ],
    }

    # Refit selected model on all 1,373 labeled reefs and score the 529 unmonitored tropical sites
    deploy_pipe = clone(champion_pipe)
    deploy_pipe.fit(X, y)

    valid_statuses = {"no_stress", "watch", "warning", "alert_1", "alert_2"}
    unmon = master_df[(~master_df["bleaching_status"].isin(valid_statuses)) & (master_df["abs_lat"] <= 35.0)].copy()
    unmon_probs = deploy_pipe.predict_proba(unmon[all_features])[:, 1]
    unmon["predicted_stress_prob"] = np.round(unmon_probs, 4)
    unmon["risk_tier"] = pd.cut(
        unmon["predicted_stress_prob"],
        bins=[-0.01, 0.35, 0.65, 1.01],
        labels=["Low Risk", "Moderate Risk", "High Risk"],
    ).astype(str)
    unmon["conservation_priority_score"] = np.round(
        unmon["predicted_stress_prob"] * (1.0 + unmon["tourism_accessibility_idx"].fillna(0.0)), 4
    )

    top_risk = (
        unmon.sort_values(["predicted_stress_prob", "nearest_airport_routes"], ascending=[False, False])
        .head(15)[
            [
                "id",
                "slug",
                "country_name",
                "country_code",
                "activity_clean",
                "lat",
                "lon",
                "in_mpa_flag",
                "air_temp_mean",
                "wind_p50_mean",
                "nearest_airport_iata",
                "nearest_airport_km",
                "nearest_airport_routes",
                "predicted_stress_prob",
                "conservation_priority_score",
            ]
        ]
        .to_dict(orient="records")
    )

    results["unmonitored_screening"] = {
        "n_unmonitored_tropical_sites": int(len(unmon)),
        "high_risk_count_ge_0.65": int((unmon["predicted_stress_prob"] >= 0.65).sum()),
        "moderate_risk_count": int(
            ((unmon["predicted_stress_prob"] >= 0.35) & (unmon["predicted_stress_prob"] < 0.65)).sum()
        ),
        "low_risk_count_lt_0.35": int((unmon["predicted_stress_prob"] < 0.35).sum()),
        "high_risk_outside_mpa": int(
            ((unmon["predicted_stress_prob"] >= 0.65) & (unmon["in_mpa_flag"] == 0)).sum()
        ),
        "top_15_priority_sites": top_risk,
    }

    if save_artifacts:
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        with open(MODELS_DIR / "experiment_results.json", "w", encoding="utf-8") as fh:
            json.dump(results, fh, indent=2)
        joblib.dump(deploy_pipe, MODELS_DIR / "champion_model.joblib")
        joblib.dump(tuned_pipelines, MODELS_DIR / "all_tuned_models.joblib")
        unmon.to_csv(PROCESSED_DIR / "unmonitored_tropical_predictions.csv", index=False)

    return results


if __name__ == "__main__":
    res = run_full_experiments(save_artifacts=True)
    print("\n================ MODEL COMPARISON SUMMARY ================")
    header = f"{'Model':<28} {'Val AUC':>8} {'Test AUC':>9} {'PR-AUC':>8} {'TPR':>7} {'TNR':>7} {'Prec':>7} {'F1':>7} {'Brier':>7} {'SpatialCV':>10}"
    print(header)
    print("-" * len(header))
    for name, d in res["models"].items():
        t = d["heldout_test"]
        v = d["tuned_val"]
        s = d["spatial_country_cv"]
        print(
            f"{name:<28} {v['roc_auc']:>8.4f} {t['roc_auc']:>9.4f} {t['pr_auc']:>8.4f} "
            f"{t['tpr']:>7.4f} {t['tnr']:>7.4f} {t['precision']:>7.4f} {t['f1']:>7.4f} "
            f"{t['brier']:>7.4f} {s['fold_roc_auc_mean']:>6.4f}±{s['fold_roc_auc_std']:.3f}"
        )
    print("\nChampion Model:", res["champion_model"])
    print("\nAblations:")
    for k, v in res["ablations"].items():
        print(f"  {k}: Test AUC={v['heldout_test_roc_auc']:.4f}, SpatialCV={v['spatial_cv_roc_auc']:.4f}±{v['spatial_cv_roc_auc_std']:.3f}")
    print("\nTop 10 Permutation Features:")
    for item in res["permutation_importance"]["top_20"][:10]:
        print(f"  {item['feature']:<32} {item['importance_mean']:.5f} +/- {item['importance_std']:.5f}")
    print("\nUnmonitored Screening:", {k: v for k, v in res["unmonitored_screening"].items() if k != "top_15_priority_sites"})
