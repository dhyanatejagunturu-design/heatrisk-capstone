"""Checks on the real Sprint 2 outputs. Skipped when they have not been built locally."""

import numpy as np
import pandas as pd
import pytest

from heatrisk.config import data_path

RISK = data_path("processed") / "region_risk.parquet"
PRED = data_path("processed") / "predictions_test.parquet"

pytestmark = pytest.mark.skipif(not (RISK.exists() and PRED.exists()),
                                reason="Sprint 2 outputs not built locally")


@pytest.fixture(scope="module")
def risk() -> pd.DataFrame:
    return pd.read_parquet(RISK)


def test_every_region_has_a_curve(risk):
    assert len(risk) == 330
    assert risk["mmt"].notna().all()


def test_thresholds_are_above_mmt_and_inside_range(risk):
    t = risk.dropna(subset=["heat_threshold"])
    assert (t["heat_threshold"] > t["mmt"]).all()
    assert (t["heat_threshold"] <= t["temp_p99"] + 1e-9).all()
    assert (t["rr_p99_lo"] > 1).all()           # a threshold implies a significant effect


def test_confidence_intervals_bracket_estimate(risk):
    assert (risk["rr_p99_lo"] <= risk["rr_p99"] + 1e-9).all()
    assert (risk["rr_p99"] <= risk["rr_p99_hi"] + 1e-9).all()


def test_predictions_are_positive_and_lgbm_beats_naive():
    p = pd.read_parquet(PRED).dropna(subset=["naive", "seasonal", "glm_temp", "lgbm"])
    assert (p[["seasonal", "glm_temp", "lgbm"]] > 0).all().all()
    s = p[p["test_set"] == "summer_2025"]
    mae = {m: np.mean(np.abs(s[m] - s["deaths"])) for m in ("naive", "lgbm")}
    assert mae["lgbm"] <= mae["naive"]          # success criterion from the proposal
