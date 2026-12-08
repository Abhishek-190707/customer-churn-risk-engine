"""TreeSHAP explanations for the trained churn pipeline.

Run from the project root (after `python -m src.train`):
    python -m src.evaluate
"""

import json

import joblib
import numpy as np
import pandas as pd
import shap

from src.data_loader import PROJECT_ROOT
from src.features import DomainFeatureEngineer  # noqa: F401  (needed to unpickle the pipeline)
from src.risk_tiers import assign_risk_tier

MODELS_DIR = PROJECT_ROOT / "models"
TREE_MODELS = {"XGBClassifier", "LGBMClassifier", "RandomForestClassifier"}


def get_clean_feature_names(pipeline) -> list[str]:
    """Extracts human-readable feature names after ColumnTransformer encoding."""
    raw_names = pipeline.named_steps["prep"].get_feature_names_out()
    return [name.split("__", 1)[1] if "__" in name else name for name in raw_names]


def transform_features(pipeline, X_raw: pd.DataFrame) -> pd.DataFrame:
    """Runs DomainFeatureEngineer + ColumnTransformer and returns a named DataFrame."""
    X_eng = pipeline.named_steps["feat_eng"].transform(X_raw)
    X_trans = pipeline.named_steps["prep"].transform(X_eng)
    return pd.DataFrame(X_trans, columns=get_clean_feature_names(pipeline), index=X_raw.index)


def get_explainer(pipeline, background: pd.DataFrame | None = None):
    """Builds a SHAP explainer for the pipeline's model (tree or linear)."""
    model = pipeline.named_steps["model"]
    if model.__class__.__name__ in TREE_MODELS:
        return shap.TreeExplainer(model)
    if background is None:
        raise ValueError("A background sample is required to explain a linear model")
    return shap.LinearExplainer(model, transform_features(pipeline, background))


def compute_shap_explanations(
    pipeline, X_raw: pd.DataFrame, explainer=None
) -> tuple[np.ndarray, pd.DataFrame]:
    """Returns SHAP values for the churn class (1) and the transformed feature frame."""
    X_trans_df = transform_features(pipeline, X_raw)
    explainer = explainer or get_explainer(pipeline, X_raw)
    shap_vals = explainer.shap_values(X_trans_df)

    if isinstance(shap_vals, list):
        churn_shap = np.asarray(shap_vals[1])
    elif getattr(shap_vals, "ndim", 0) == 3:
        churn_shap = shap_vals[:, :, 1]
    else:
        churn_shap = np.asarray(shap_vals)
    return churn_shap, X_trans_df


def get_top_drivers(shap_row: np.ndarray, feature_names: list[str], top_k: int = 3) -> list[str]:
    """Returns the top-k features pushing one customer's risk score up or down."""
    top_indices = np.argsort(np.abs(shap_row))[::-1][:top_k]
    drivers = []
    for idx in top_indices:
        val = shap_row[idx]
        direction = "↑ increases risk" if val > 0 else "↓ lowers risk"
        drivers.append(f"{feature_names[idx]} ({direction}, {val:+.4f})")
    return drivers


def main() -> None:
    print("Loading saved pipeline and test predictions...")
    pipeline = joblib.load(MODELS_DIR / "churn_pipeline.joblib")
    with open(MODELS_DIR / "metrics.json", encoding="utf-8") as f:
        metrics = json.load(f)
    test_df = pd.read_csv(MODELS_DIR / "test_predictions.csv")
    X_sample = test_df[metrics["feature_columns"]].head(500)

    churn_shap, X_trans_df = compute_shap_explanations(pipeline, X_sample)
    feat_names = list(X_trans_df.columns)
    mean_abs_shap = pd.Series(np.abs(churn_shap).mean(axis=0), index=feat_names).sort_values(ascending=False)
    print(f"\nTop 10 global churn drivers (mean |SHAP| on {len(X_sample)} test customers):")
    print(mean_abs_shap.head(10).round(5).to_string())

    row = test_df.iloc[0]
    tier, action = assign_risk_tier(row["risk_score"], metrics["tier_cutoffs"])
    print(f"\nSample customer #0 -> churn probability {row['churn_probability']:.1%} | {tier}")
    print("Action:", action)
    for d in get_top_drivers(churn_shap[0], feat_names, top_k=3):
        print("  -", d)


if __name__ == "__main__":
    main()
