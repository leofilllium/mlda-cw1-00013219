"""Unit tests for the ETL joins, data cleaning, preprocessing, and saved models."""

from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd

from src.data_pipeline import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    PROCESSED_DIR,
    SPARSE_DROP_COLS,
    build_master_dataset,
    haversine_pairwise_km,
)
from src.modeling import MODELS_DIR, build_preprocessor
from src.transformers import IQRWinsorizer


def test_haversine_known_distance() -> None:
    """One degree of longitude at the equator should be about 111.2 km."""
    d = haversine_pairwise_km(np.array([0.0]), np.array([0.0]), np.array([0.0]), np.array([1.0]))
    assert abs(float(d[0]) - 111.195) < 0.25


def test_master_and_reef_etl_integrity() -> None:
    """Check row preservation, join counts, error filters, and sparse drops."""
    master, reef, audit = build_master_dataset(save_outputs=False)

    assert len(master) == 2928
    assert master["id"].nunique() == 2928
    assert audit["join_coverage"]["countries_matched_spots"] == 2928
    assert audit["join_coverage"]["aviation_spatial_join_spots"] == 2928
    assert audit["join_coverage"]["monthly_climate_matched_spots"] == 1726
    assert audit["join_coverage"]["species_matched_spots"] == 1235

    assert audit["errors_detected"]["species_future_year_rows"] == 2
    assert audit["errors_detected"]["species_pre_1950_archival_rows"] > 4000
    assert audit["errors_detected"]["noaa_no_stress_with_residual_dhw_gt_0"] > 50

    valid_spans = master["modern_obs_span_yr"].dropna()
    assert (valid_spans >= 0).all()
    assert (valid_spans <= 76).all()

    for col in SPARSE_DROP_COLS:
        assert col not in master.columns

    assert len(reef) == 1373
    assert set(reef["thermal_stress"].unique()) == {0, 1}
    assert reef["abs_lat"].max() <= 35.5


def test_zero_target_or_spatial_leakage_in_feature_lists() -> None:
    """Make sure direct leaks, IDs, longitude, and country names stay out of the feature list."""
    forbidden = {
        "bleaching_dhw",
        "bleaching_status",
        "thermal_stress",
        "thermal_stress_reconciled",
        "mpa_name",
        "lon",
        "country_code",
        "country_name",
        "id",
        "slug",
        "coord_key",
    }
    used = set(NUMERIC_FEATURES + CATEGORICAL_FEATURES)
    assert forbidden.isdisjoint(used)


def test_iqr_winsorizer_and_preprocessor_no_nans() -> None:
    """Clip continuous outliers without altering binary columns or leaving NaNs."""
    rng = np.random.default_rng(42)
    x_train = np.column_stack([rng.normal(10, 2, size=200), rng.integers(0, 2, size=200)])
    x_test = np.array([[500.0, 1.0], [-500.0, 0.0]])
    win = IQRWinsorizer(factor=3.0).fit(x_train)
    out = win.transform(x_test)
    assert out[0, 0] < 30.0
    assert out[1, 0] > -10.0
    assert out[0, 1] == 1.0 and out[1, 1] == 0.0

    reef = pd.read_csv(PROCESSED_DIR / "reef_modeling_dataset.csv")
    X = reef[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    for imp in ("knn", "median"):
        for sc in ("robust", "standard"):
            pre = build_preprocessor(imputer_strategy=imp, scaler_strategy=sc, winsorize=True)
            Xt = pre.fit_transform(X.iloc[:300])
            Xv = pre.transform(X.iloc[300:400])
            assert np.isfinite(Xt).all()
            assert np.isfinite(Xv).all()


def test_serialized_champion_model_and_results() -> None:
    """Check that the saved model predicts valid probabilities and results JSON has all 5 models."""
    results_path = MODELS_DIR / "experiment_results.json"
    model_path = MODELS_DIR / "champion_model.joblib"
    assert results_path.exists()
    assert model_path.exists()

    with open(results_path, encoding="utf-8") as fh:
        res = json.load(fh)
    assert len(res["models"]) == 5
    assert res["champion_model"]["name"] in res["models"]

    reef = pd.read_csv(PROCESSED_DIR / "reef_modeling_dataset.csv")
    pipe = joblib.load(model_path)
    probs = pipe.predict_proba(reef[NUMERIC_FEATURES + CATEGORICAL_FEATURES].head(25))[:, 1]
    assert probs.shape == (25,)
    assert np.all((probs >= 0.0) & (probs <= 1.0))
