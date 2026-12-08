import os
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from sqlalchemy import create_engine, text

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

# Point-in-time split: features use data before this date, the label uses data on/after it.
DEFAULT_CUTOFF = "2017-09-01"


def get_database_url() -> str:
    """Returns DATABASE_URL, resolving a relative SQLite path against the project root."""
    raw_db_url = os.getenv("DATABASE_URL", "sqlite:///data/churn.db")
    if raw_db_url.startswith("sqlite:///") and not raw_db_url.startswith("sqlite:////"):
        rel_db_path = raw_db_url.replace("sqlite:///", "", 1)
        if not Path(rel_db_path).is_absolute():
            return f"sqlite:///{(PROJECT_ROOT / rel_db_path).as_posix()}"
    return raw_db_url


def load_churn_dataset(sql_path: str | None = None, cutoff: str = DEFAULT_CUTOFF) -> pd.DataFrame:
    """Runs the feature-extraction SQL for a given cutoff date and validates customer uniqueness."""
    resolved_sql = Path(sql_path) if sql_path else PROJECT_ROOT / "sql" / "extract_features.sql"
    engine = create_engine(get_database_url())

    query = text(resolved_sql.read_text(encoding="utf-8"))
    with engine.connect() as conn:
        df = pd.read_sql(query, conn, params={"cutoff": cutoff})

    if not df["customer_unique_id"].is_unique:
        raise ValueError("Duplicate customer_unique_id rows detected in feature extraction output")
    return df
