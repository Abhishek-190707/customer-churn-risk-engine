import json
import joblib
import numpy as np
import pandas as pd
import shap

from src.data_loader import PROJECT_ROOT
from src.train import DomainFeatureEngineer  # noqa: F401

MODELS_DIR = PROJECT_ROOT / "models"


def get_clean_feature_names(pipeline) -> list[str]:
    """Extracts human-readable feature names after ColumnTransformer encoding."""
    prep = pipeline.named_steps["prep"]
    raw_names = prep.get_feature_names_out()
    return [name.split("__", 1)[1] if "__" in name else name for name in raw_names]


def transform_features(pipeline, X_raw: pd.DataFrame) -> pd.DataFrame:
    """Runs DomainFeatureEngineer + ColumnTransformer and returns a named DataFrame."""
    X_eng = pipeline.named_steps["feat_eng"].transform(X_raw)
    X_trans = pipeline.named_steps["prep"].transform(X_eng)
    feature_names = get_clean_feature_names(pipeline)
    return pd.DataFrame(X_trans, columns=feature_names, index=X_raw.index)


def compute_tier_cutoffs(probabilities: np.ndarray) -> dict[str, float]:
    """Computes p20, p50, and p80 probability cutoffs for 4-tier risk segmentation."""
    return {
        "p20": float(np.quantile(probabilities, 0.20)),
        "p50": float(np.quantile(probabilities, 0.50)),
        "p80": float(np.quantile(probabilities, 0.80)),
    }


def assign_risk_tier(churn_proba: float, cutoffs: dict[str, float]) -> tuple[str, str]:
    """Segments churn probability into 4 actionable business tiers + retention playbooks."""
    if churn_proba >= cutoffs["p80"]:
        return (
            "Critical Risk",
            "Immediate win-back voucher + personal outreach on delivery/review friction",
        )
    elif churn_proba >= cutoffs["p50"]:
        return (
            "High Risk",
            "Targeted category replenishment reminder + free-freight threshold nudge",
        )
    elif churn_proba >= cutoffs["p20"]:
        return (
            "Moderate Risk",
            "Automated cross-sell digest based on primary product category",
        )
    else:
        return (
            "Low Risk (Likely Repeat)",
            "VIP loyalty points & early-access catalog (avoid unnecessary discounting)",
        )


def compute_shap_explanations(pipeline, X_raw: pd.DataFrame) -> tuple[np.ndarray, pd.DataFrame]:
    """Computes SHAP values for class 1 (Churn) across tree or linear models."""
    X_trans_df = transform_features(pipeline, X_raw)
    model = pipeline.named_steps["model"]

    if hasattr(model, "estimators_") or model.__class__.__name__ in {
        "XGBClassifier",
        "LGBMClassifier",
        "RandomForestClassifier",
    }:
        explainer = shap.TreeExplainer(model)
        shap_vals = explainer.shap_values(X_trans_df)

        if isinstance(shap_vals, list):
            churn_shap = np.asarray(shap_vals[1])
        elif getattr(shap_vals, "ndim", 0) == 3:
            churn_shap = shap_vals[:, :, 1]
        else:
            churn_shap = np.asarray(shap_vals)
    else:
        explainer = shap.LinearExplainer(model, X_trans_df)
        churn_shap = np.asarray(explainer.shap_values(X_trans_df))

    return churn_shap, X_trans_df


def get_top_drivers(shap_row: np.ndarray, feature_names: list[str], top_k: int = 3) -> list[str]:
    """Returns top-k features pushing a specific customer's churn risk up or down."""
    top_indices = np.argsort(np.abs(shap_row))[::-1][:top_k]
    drivers = []
    for idx in top_indices:
        val = shap_row[idx]
        direction = "↑ increases risk" if val > 0 else "↓ lowers risk"
        drivers.append(f"{feature_names[idx]} ({direction}, {val:+.4f})")
    return drivers


if __name__ == "__main__":
    print("Loading saved pipeline and test predictions...")
    pipeline = joblib.load(MODELS_DIR / "churn_pipeline.joblib")
    test_df = pd.read_csv(MODELS_DIR / "test_predictions.csv")

    feature_cols = [
        c
        for c in test_df.columns
        if c not in {"customer_unique_id", "actual_churn", "churn_probability"}
    ]
    X_sample = test_df[feature_cols].head(250).copy()
    probs = test_df["churn_probability"].to_numpy()

    cutoffs = compute_tier_cutoffs(probs)
    print("Risk Tier Probability Cutoffs:", {k: round(v, 4) for k, v in cutoffs.items()})

    # Save cutoffs into metrics.json so app.py uses the exact same thresholds
    metrics_path = MODELS_DIR / "metrics.json"
    if metrics_path.exists():
        with open(metrics_path, "r", encoding="utf-8") as f:
            metrics = json.load(f)
        metrics["tier_cutoffs"] = {k: round(v, 4) for k, v in cutoffs.items()}
        with open(metrics_path, "w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2)

    churn_shap, X_trans_df = compute_shap_explanations(pipeline, X_sample)
    feat_names = list(X_trans_df.columns)

    mean_abs_shap = pd.Series(np.abs(churn_shap).mean(axis=0), index=feat_names).sort_values(
        ascending=False
    )
    print("\nTop 10 Global Churn Drivers (Mean |SHAP|):")
    print(mean_abs_shap.head(10).round(5))

    sample_prob = float(probs[0])
    tier, action = assign_risk_tier(sample_prob, cutoffs)
    drivers = get_top_drivers(churn_shap[0], feat_names, top_k=3)
    print(f"\nSample Customer #0 -> Churn Prob: {sample_prob:.4f} | Tier: {tier}")
    print("Action:", action)
    for d in drivers:
        print("  -", d)