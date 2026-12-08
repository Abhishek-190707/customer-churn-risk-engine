"""Download the Olist e-commerce dataset and load it into the project SQLite database.

Usage (from anywhere):
    .venv\\Scripts\\python.exe src\\setup_db.py           # reuse cached CSVs if present
    .venv\\Scripts\\python.exe src\\setup_db.py --force   # re-download all CSVs
"""

from __future__ import annotations

import argparse
import os
import sys
import time
import urllib.request
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from sqlalchemy import create_engine, inspect, text

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
BASE_URL = "https://raw.githubusercontent.com/olist/work-at-olist-data/master/datasets/"

# CSV file -> SQLite table
DATASETS: dict[str, str] = {
    "olist_customers_dataset.csv": "customers",
    "olist_orders_dataset.csv": "orders",
    "olist_order_items_dataset.csv": "order_items",
    "olist_order_payments_dataset.csv": "order_payments",
    "olist_order_reviews_dataset.csv": "order_reviews",
    "olist_products_dataset.csv": "products",
}

# Table -> timestamp columns to normalise to ISO 'YYYY-MM-DD HH:MM:SS'
DATETIME_COLUMNS: dict[str, list[str]] = {
    "orders": [
        "order_purchase_timestamp",
        "order_approved_at",
        "order_delivered_carrier_date",
        "order_delivered_customer_date",
        "order_estimated_delivery_date",
    ],
    "order_reviews": ["review_creation_date", "review_answer_timestamp"],
}

INDEX_COLUMNS = ("customer_id", "customer_unique_id", "order_id")


def download(filename: str, force: bool = False, retries: int = 5) -> Path:
    """Download one CSV into data/raw/, keeping a cached copy for re-runs."""
    dest = RAW_DIR / filename
    if dest.exists() and dest.stat().st_size > 0 and not force:
        print(f"  cached      {filename} ({dest.stat().st_size / 1e6:.1f} MB)")
        return dest

    url = BASE_URL + filename
    tmp = dest.with_suffix(".part")
    for attempt in range(1, retries + 1):
        try:
            start = time.time()
            req = urllib.request.Request(url, headers={"User-Agent": "churn-setup-db/1.0"})
            with urllib.request.urlopen(req, timeout=120) as resp, open(tmp, "wb") as fh:
                while chunk := resp.read(1 << 20):
                    fh.write(chunk)
            tmp.replace(dest)
            size_mb = dest.stat().st_size / 1e6
            print(f"  downloaded  {filename} ({size_mb:.1f} MB in {time.time() - start:.0f}s)")
            return dest
        except Exception as exc:  # network hiccups on slow links
            print(f"  attempt {attempt}/{retries} failed for {filename}: {exc}")
            if attempt == retries:
                raise
            time.sleep(5 * attempt)
    raise RuntimeError("unreachable")


def to_iso(series: pd.Series) -> pd.Series:
    """Parse to datetime and format as ISO text; unparseable/missing -> NULL."""
    parsed = pd.to_datetime(series, errors="coerce")
    return parsed.dt.strftime("%Y-%m-%d %H:%M:%S").where(parsed.notna(), None)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="re-download CSVs")
    args = parser.parse_args()

    os.chdir(PROJECT_ROOT)  # so the relative sqlite:///data/churn.db resolves correctly
    load_dotenv(PROJECT_ROOT / ".env")
    db_url = os.getenv("DATABASE_URL", "sqlite:///data/churn.db")
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    print("1) Downloading CSVs")
    files = {name: download(name, force=args.force) for name in DATASETS}

    print(f"\n2) Loading into {db_url}")
    engine = create_engine(db_url)
    with engine.begin() as conn:
        for filename, table in DATASETS.items():
            df = pd.read_csv(files[filename])
            for col in DATETIME_COLUMNS.get(table, []):
                df[col] = to_iso(df[col])
            df.to_sql(table, conn, if_exists="replace", index=False, chunksize=10_000)
            print(f"  {table:<15} {len(df):>8,} rows written")

    print("\n3) Creating indexes")
    with engine.begin() as conn:
        insp = inspect(conn)
        for table in DATASETS.values():
            cols = {c["name"] for c in insp.get_columns(table)}
            for col in INDEX_COLUMNS:
                if col in cols:
                    conn.execute(text(f'CREATE INDEX IF NOT EXISTS "ix_{table}_{col}" ON "{table}" ("{col}")'))
                    print(f"  ix_{table}_{col}")

    print("\n4) Verification")
    with engine.connect() as conn:
        print(f"  {'table':<15} {'rows':>8}")
        for table in DATASETS.values():
            n = conn.execute(text(f'SELECT COUNT(*) FROM "{table}"')).scalar_one()
            print(f"  {table:<15} {n:>8,}")
        lo, hi = conn.execute(
            text("SELECT MIN(order_purchase_timestamp), MAX(order_purchase_timestamp) FROM orders")
        ).one()
        print(f"\n  order_purchase_timestamp range: {lo}  ->  {hi}")
        db_path = PROJECT_ROOT / "data" / "churn.db"
        if db_path.exists():
            print(f"  database file: {db_path} ({db_path.stat().st_size / 1e6:.1f} MB)")

    print("\ndata/churn.db is ready.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
