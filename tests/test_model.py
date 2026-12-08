"""The committed model artifacts load and produce sane predictions."""

from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd
import pytest

from src.data_loader import PROJECT_ROOT
from src.features import DomainFeatureEngineer, apply_calibrator  # noqa: F401  (needed to unpickle)
from src.risk_tiers import TIER_ORDER, assign_risk_tier

MODELS_DIR = PROJECT_ROOT / "models"


@pytest.fixture(scope="module")
def artifacts():
    pipeline = joblib.load(MODELS_DIR / "churn_pipeline.joblib")
    calibrator = joblib.load(MODELS_DIR / "calibrator.joblib")
    metrics = json.loads((MODELS_DIR / "metrics.json").read_text(encoding="utf-8"))
    sample = pd.read_csv(MODELS_DIR / "test_predictions.csv").head(200)
    return pipeline, calibrator, metrics, sample


def test_model_loads_and_predicts(artifacts):
    pipeline, calibrator, metrics, sample = artifacts
    X = sample[metrics["feature_columns"]]

    raw = pipeline.predict_proba(X)[:, 1]
    proba = apply_calibrator(calibrator, raw)

    assert raw.shape == (len(sample),)
    assert np.isfinite(proba).all()
    assert ((proba >= 0) & (proba <= 1)).all()


def test_predictions_match_saved_test_scores(artifacts):
    """Guards against a dependency upgrade silently changing model output."""
    pipeline, calibrator, metrics, sample = artifacts
    raw = pipeline.predict_proba(sample[metrics["feature_columns"]])[:, 1]

    np.testing.assert_allclose(raw, sample["risk_score"], atol=1e-5)
    np.testing.assert_allclose(apply_calibrator(calibrator, raw), sample["churn_probability"], atol=1e-3)


def test_model_handles_unseen_categories(artifacts):
    pipeline, calibrator, metrics, sample = artifacts
    row = sample[metrics["feature_columns"]].head(1).copy()
    row["customer_state"] = "ZZ"
    row["primary_category"] = "category_never_seen"

    proba = apply_calibrator(calibrator, pipeline.predict_proba(row)[:, 1])
    assert 0 <= proba[0] <= 1


def test_scores_map_to_known_tiers(artifacts):
    pipeline, _, metrics, sample = artifacts
    raw = pipeline.predict_proba(sample[metrics["feature_columns"]])[:, 1]
    cutoffs = metrics["tier_cutoffs"]

    tiers = {assign_risk_tier(s, cutoffs)[0] for s in raw}
    assert tiers <= set(TIER_ORDER)
