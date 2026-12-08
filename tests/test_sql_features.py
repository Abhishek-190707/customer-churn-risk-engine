"""Tests for sql/extract_features.sql via src.data_loader.load_churn_dataset."""

from __future__ import annotations

import math

import pandas as pd
import pytest

from src.data_loader import PROJECT_ROOT, get_database_url, load_churn_dataset
from tests.conftest import CUTOFF, base_tables


def by_customer(df: pd.DataFrame) -> pd.DataFrame:
    return df.set_index("customer_unique_id").sort_index()


def test_one_row_per_unique_customer(synthetic_db):
    df = load_churn_dataset(cutoff=CUTOFF)

    assert df["customer_unique_id"].is_unique
    # u3 only bought after the cutoff and u4 only has a canceled order.
    assert sorted(df["customer_unique_id"]) == ["u1", "u2"]


def test_multi_item_and_multi_payment_orders_do_not_inflate_aggregates(synthetic_db):
    df = by_customer(load_churn_dataset(cutoff=CUTOFF))
    u1 = df.loc["u1"]

    assert u1["total_orders"] == 2  # two customer_ids, one human
    assert u1["total_spend"] == pytest.approx(180.0)  # 50 + 30 + 100, each item counted once
    assert u1["total_freight"] == pytest.approx(30.0)
    assert u1["total_sellers_used"] == 2
    assert u1["used_voucher"] == 1
    assert u1["max_installments"] == 6


def test_labels(synthetic_db):
    df = by_customer(load_churn_dataset(cutoff=CUTOFF))

    assert df.loc["u1", "churn"] == 1  # never bought again
    assert df.loc["u2", "churn"] == 0  # bought on 2017-10-01


def test_post_cutoff_events_are_not_features(synthetic_db):
    df = by_customer(load_churn_dataset(cutoff=CUTOFF))
    u2 = df.loc["u2"]

    # o3 was bought before the cutoff but delivered and reviewed after it.
    assert u2["open_orders_at_cutoff"] == 1
    assert math.isnan(u2["avg_delivery_delay_days"])
    assert u2["late_delivery_count"] == 0
    assert math.isnan(u2["avg_review_score"])
    assert u2["bad_review_count"] == 0
    assert u2["has_written_review"] == 0
    # The post-cutoff order o4 must not count as history.
    assert u2["total_orders"] == 1
    assert u2["total_spend"] == pytest.approx(70.0)

    assert (df["recency_days"] >= 0).all()
    assert (df["tenure_days"] >= df["recency_days"]).all()


def test_features_are_invariant_to_post_cutoff_data(synthetic_db):
    """Changing anything that happens on/after the cutoff must leave every feature unchanged."""
    before = by_customer(load_churn_dataset(cutoff=CUTOFF))

    tables = base_tables()
    orders = tables["orders"]
    # Rewrite post-cutoff deliveries and add a burst of new post-cutoff orders for u1.
    orders.loc[orders["order_id"] == "o3", "order_delivered_customer_date"] = "2017-12-31 00:00:00"
    tables["orders"] = pd.concat(
        [
            orders,
            pd.DataFrame(
                {
                    "order_id": ["o7", "o8"],
                    "customer_id": ["c1", "c2"],
                    "order_status": ["delivered", "delivered"],
                    "order_purchase_timestamp": ["2017-09-01 00:00:00", "2018-01-15 00:00:00"],
                    "order_delivered_customer_date": ["2017-09-03 00:00:00", "2018-01-20 00:00:00"],
                    "order_estimated_delivery_date": ["2017-09-10 00:00:00", "2018-01-30 00:00:00"],
                }
            ),
        ],
        ignore_index=True,
    )
    tables["order_items"] = pd.concat(
        [
            tables["order_items"],
            pd.DataFrame(
                {
                    "order_id": ["o7", "o8"],
                    "order_item_id": [1, 1],
                    "product_id": ["p3", "p3"],
                    "seller_id": ["s9", "s9"],
                    "price": [999.0, 999.0],
                    "freight_value": [99.0, 99.0],
                }
            ),
        ],
        ignore_index=True,
    )
    reviews = tables["order_reviews"]
    reviews.loc[reviews["order_id"] == "o3", "review_score"] = 5
    reviews.loc[reviews["order_id"] == "o4", "review_score"] = 1
    synthetic_db(tables, name="mutated.db")

    after = by_customer(load_churn_dataset(cutoff=CUTOFF))

    feature_cols = [c for c in before.columns if c != "churn"]
    pd.testing.assert_frame_equal(before[feature_cols], after[feature_cols])
    # The label is the only thing allowed to move: u1 now returns.
    assert after.loc["u1", "churn"] == 0


@pytest.mark.skipif(
    not (PROJECT_ROOT / "data" / "churn.db").exists(),
    reason="real Olist database not built (run src/setup_db.py)",
)
def test_real_database_returns_unique_customers(monkeypatch):
    monkeypatch.delenv("DATABASE_URL", raising=False)
    assert get_database_url().endswith("data/churn.db")
    df = load_churn_dataset(cutoff=CUTOFF)
    assert len(df) > 0
    assert df["customer_unique_id"].is_unique
    assert set(df["churn"].unique()) <= {0, 1}
