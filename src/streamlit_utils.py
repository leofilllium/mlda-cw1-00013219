"""Shared Streamlit loaders, CSS styles, and sidebar metadata."""

from __future__ import annotations

import json
from typing import Any

import joblib
import pandas as pd
import streamlit as st

from src.data_pipeline import PROCESSED_DIR, RAW_DIR, build_master_dataset, load_raw_tables
from src.modeling import MODELS_DIR, run_full_experiments


def inject_custom_css() -> None:
    """Apply page styling."""
    st.markdown(
        """
        <style>
        .block-container {
            padding-top: 1.6rem;
            padding-bottom: 2.5rem;
            max-width: 1280px;
        }
        [data-testid="stMetric"] {
            background-color: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 10px;
            padding: 0.85rem 1rem;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
        }
        [data-testid="stMetricLabel"] {
            font-size: 0.82rem;
            color: #475569;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.03em;
        }
        [data-testid="stMetricValue"] {
            font-size: 1.55rem;
            color: #0F172A;
            font-weight: 700;
        }
        .section-banner {
            background: linear-gradient(135deg, #0C4A6E 0%, #0E7490 100%);
            color: #F8FAFC;
            padding: 1.35rem 1.6rem;
            border-radius: 12px;
            margin-bottom: 1.25rem;
        }
        .section-banner h1, .section-banner h2 {
            color: #FFFFFF !important;
            margin: 0 0 0.35rem 0;
            font-size: 1.65rem;
        }
        .section-banner p {
            color: #E0F2FE;
            margin: 0;
            font-size: 0.95rem;
            line-height: 1.45;
        }
        .callout-card {
            background-color: #FFFFFF;
            border-left: 4px solid #0E7490;
            border-top: 1px solid #E2E8F0;
            border-right: 1px solid #E2E8F0;
            border-bottom: 1px solid #E2E8F0;
            border-radius: 8px;
            padding: 0.9rem 1.1rem;
            margin-bottom: 0.9rem;
        }
        .callout-warn {
            background-color: #FFFBEB;
            border-left: 4px solid #D97706;
            border-top: 1px solid #FDE68A;
            border-right: 1px solid #FDE68A;
            border-bottom: 1px solid #FDE68A;
            border-radius: 8px;
            padding: 0.9rem 1.1rem;
            margin-bottom: 0.9rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar_footer() -> None:
    """Display anonymous student ID, module code, and dataset citation in sidebar."""
    with st.sidebar:
        st.markdown("---")
        st.markdown(
            """
            **Coursework Metadata**  
            - **Student ID:** `00013219`  
            - **Module:** `6COSC017C-n` ML & Data Analytics  
            - **Source:** OpenWaterAtlas v1.0.0  
            - **DOI:** `10.5281/zenodo.20668393`  
            - **Data Licence:** CC-BY 4.0  
            - **Code Licence:** MIT  
            """
        )


@st.cache_data(show_spinner="Loading raw multi-source tables...")
def get_raw_tables() -> dict[str, pd.DataFrame]:
    return load_raw_tables(RAW_DIR)


@st.cache_data(show_spinner="Loading processed marine & reef datasets...")
def get_processed_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    if not (PROCESSED_DIR / "reef_modeling_dataset.csv").exists():
        build_master_dataset(save_outputs=True)
    if not (PROCESSED_DIR / "unmonitored_tropical_predictions.csv").exists():
        run_full_experiments(save_artifacts=True)
    master = pd.read_csv(PROCESSED_DIR / "master_all_spots.csv")
    reef = pd.read_csv(PROCESSED_DIR / "reef_modeling_dataset.csv")
    unmon = pd.read_csv(PROCESSED_DIR / "unmonitored_tropical_predictions.csv")
    with open(PROCESSED_DIR / "data_audit.json", encoding="utf-8") as fh:
        audit = json.load(fh)
    return master, reef, unmon, audit


@st.cache_data(show_spinner="Loading verified experiment results...")
def get_experiment_results() -> dict[str, Any]:
    if not (MODELS_DIR / "experiment_results.json").exists():
        return run_full_experiments(save_artifacts=True)
    with open(MODELS_DIR / "experiment_results.json", encoding="utf-8") as fh:
        return json.load(fh)


@st.cache_resource(show_spinner="Loading trained ML model pipelines...")
def get_trained_models() -> tuple[Any, dict[str, Any]]:
    if not (MODELS_DIR / "champion_model.joblib").exists():
        run_full_experiments(save_artifacts=True)
    champion = joblib.load(MODELS_DIR / "champion_model.joblib")
    all_models = joblib.load(MODELS_DIR / "all_tuned_models.joblib")
    return champion, all_models
