"""Smoke test: the dashboard runs every tab without an exception on the committed data."""

from pathlib import Path

import pytest

pytest.importorskip("streamlit")
pytest.importorskip("plotly")
from streamlit.testing.v1 import AppTest  # noqa: E402

APP = Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"


def test_dashboard_runs_without_errors():
    at = AppTest.from_file(str(APP), default_timeout=120).run()
    assert not at.exception, [e.message for e in at.exception]
    assert at.title[0].value == "Heat Risk EU"
    # switch to the region-only curves and a single country
    at.sidebar.radio[0].set_value("Region on its own (Sprint 2)").run()
    at.sidebar.selectbox[0].set_value("FR").run()
    assert not at.exception, [e.message for e in at.exception]
