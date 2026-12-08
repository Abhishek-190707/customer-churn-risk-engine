import os
from pathlib import Path
import pandas as pd
from dotenv import load_dotenv
from sqlalchemy import create_engine, text

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")


def load_churn_dataset(sql_path: str | None = None) -> pd.DataFrame:
    """Executes the feature-extraction SQL query and validates customer uniqueness."""
    resolved_sql = Path(sql_path) if sql_path else PROJECT_ROOT / "sql" / "extract_features.sql"

    raw_db_url = os.getenv("DATABASE_URL", "sqlite:///data/churn.db")
    if raw_db_url.startswith("sqlite:///") and not raw_db_url.startswith("sqlite:////"):
        rel_db_path = raw_db_url.replace("sqlite:///", "", 1)
        db_url = f"sqlite:///{(PROJECT_ROOT / rel_db_path).as_posix()}"
    else:
        db_url = raw_db_url

    engine = create_engine(db_url)

    with open(resolved_sql, "r", encoding="utf-8") as f:
        query = text(f.read())

    with engine.connect() as conn:
        df = pd.read_sql(query, conn)

    assert df["customer_unique_id"].is_unique, "Duplicate customer_unique_id rows detected!"
    return df