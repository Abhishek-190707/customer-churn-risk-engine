"""Shared fixtures: a tiny synthetic Olist-shaped SQLite database."""

from __future__ import annotations

import pandas as pd
import pytest
from sqlalchemy import create_engine

CUTOFF = "2017-09-01"


def base_tables() -> dict[str, pd.DataFrame]:
    """Synthetic data covering the edge cases the feature SQL has to handle.

    u1  two customer_ids (Olist issues a new id per order), two pre-cutoff orders,
        several items and payments per order, no future purchase -> churn = 1
    u2  one pre-cutoff order delivered AFTER the cutoff and reviewed after it,
        plus a post-cutoff purchase -> churn = 0
    u3  only post-cutoff orders -> must not appear in the feature table
    u4  only a canceled pre-cutoff order -> must not appear
    """
    customers = pd.DataFrame(
        {
            "customer_id": ["c1", "c2", "c3", "c4", "c5", "c6"],
            "customer_unique_id": ["u1", "u1", "u2", "u2", "u3", "u4"],
            "customer_state": ["SP", "SP", "RJ", "RJ", "MG", "BA"],
        }
    )
    orders = pd.DataFrame(
        {
            "order_id": ["o1", "o2", "o3", "o4", "o5", "o6"],
            "customer_id": ["c1", "c2", "c3", "c4", "c5", "c6"],
            "order_status": ["delivered", "delivered", "delivered", "delivered", "delivered", "canceled"],
            "order_purchase_timestamp": [
                "2017-03-01 10:00:00",
                "2017-06-01 10:00:00",
                "2017-08-20 10:00:00",
                "2017-10-01 10:00:00",
                "2017-11-01 10:00:00",
                "2017-05-01 10:00:00",
            ],
            "order_delivered_customer_date": [
                "2017-03-10 10:00:00",
                "2017-06-20 10:00:00",  # 5 days late
                "2017-09-05 10:00:00",  # delivered after the cutoff
                "2017-10-08 10:00:00",
                "2017-11-08 10:00:00",
                None,
            ],
            "order_estimated_delivery_date": [
                "2017-03-15 00:00:00",
                "2017-06-15 10:00:00",
                "2017-09-10 00:00:00",
                "2017-10-15 00:00:00",
                "2017-11-15 00:00:00",
                "2017-05-20 00:00:00",
            ],
        }
    )
    order_items = pd.DataFrame(
        {
            "order_id": ["o1", "o1", "o2", "o3", "o4", "o5", "o6"],
            "order_item_id": [1, 2, 1, 1, 1, 1, 1],
            "product_id": ["p1", "p2", "p1", "p3", "p3", "p2", "p1"],
            "seller_id": ["s1", "s2", "s1", "s3", "s3", "s2", "s1"],
            "price": [50.0, 30.0, 100.0, 70.0, 80.0, 20.0, 10.0],
            "freight_value": [10.0, 5.0, 15.0, 12.0, 9.0, 4.0, 3.0],
        }
    )
    order_payments = pd.DataFrame(
        {
            "order_id": ["o1", "o1", "o2", "o3", "o4", "o5", "o6"],
            "payment_sequential": [1, 2, 1, 1, 1, 1, 1],
            "payment_type": ["credit_card", "voucher", "credit_card", "boleto", "boleto", "boleto", "credit_card"],
            "payment_installments": [3, 1, 6, 1, 1, 1, 2],
        }
    )
    order_reviews = pd.DataFrame(
        {
            "order_id": ["o1", "o2", "o3", "o4"],
            "review_score": [5, 2, 1, 5],
            "review_comment_message": ["great", None, "late!", None],
            "review_creation_date": [
                "2017-03-11 00:00:00",
                "2017-06-21 00:00:00",
                "2017-09-06 00:00:00",  # written after the cutoff
                "2017-10-09 00:00:00",
            ],
        }
    )
    products = pd.DataFrame(
        {
            "product_id": ["p1", "p2", "p3"],
            "product_category_name": ["bebes", "perfumaria", "esporte_lazer"],
            "product_photos_qty": [1, 3, 2],
            "product_weight_g": [400.0, 200.0, 1000.0],
        }
    )
    return {
        "customers": customers,
        "orders": orders,
        "order_items": order_items,
        "order_payments": order_payments,
        "order_reviews": order_reviews,
        "products": products,
    }


def write_db(path, tables: dict[str, pd.DataFrame]) -> str:
    url = f"sqlite:///{path.as_posix()}"
    engine = create_engine(url)
    with engine.begin() as conn:
        for name, df in tables.items():
            df.to_sql(name, conn, if_exists="replace", index=False)
    engine.dispose()
    return url


@pytest.fixture
def synthetic_db(tmp_path, monkeypatch):
    """Points DATABASE_URL at a fresh synthetic database and returns a writer for variants."""

    def make(tables: dict[str, pd.DataFrame], name: str = "churn.db") -> str:
        url = write_db(tmp_path / name, tables)
        monkeypatch.setenv("DATABASE_URL", url)
        return url

    make(base_tables())
    return make
