"""Smoke tests to verify each Streamlit page renders without exceptions."""

from __future__ import annotations

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

PROJECT_ROOT = Path(__file__).resolve().parent.parent

PAGES = [
    "app.py",
    "pages/1_Data_Exploration.py",
    "pages/2_Preprocessing_and_Audit.py",
    "pages/3_Model_Training_and_Evaluation.py",
    "pages/4_Reef_Risk_Simulator_and_Screening.py",
]


@pytest.mark.parametrize("page_path", PAGES)
def test_streamlit_page_renders_without_error(page_path: str) -> None:
    at = AppTest.from_file(str(PROJECT_ROOT / page_path), default_timeout=30)
    at.run()
    assert not at.exception, f"Uncaught Streamlit exception in {page_path}: {at.exception}"
