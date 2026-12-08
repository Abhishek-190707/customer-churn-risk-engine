"""Percentile-based risk tiers and their retention playbooks."""

import numpy as np

TIER_ORDER = ["Critical Risk", "High Risk", "Moderate Risk", "Low Risk (Likely Repeat)"]

PLAYBOOKS = {
    "Critical Risk": "Immediate win-back voucher + personal outreach on delivery/review friction",
    "High Risk": "Targeted category replenishment reminder + free-freight threshold nudge",
    "Moderate Risk": "Automated cross-sell digest based on primary product category",
    "Low Risk (Likely Repeat)": "VIP loyalty points & early-access catalog (avoid unnecessary discounting)",
}


def compute_tier_cutoffs(scores: np.ndarray) -> dict[str, float]:
    """Computes p20 / p50 / p80 risk-score cutoffs for 4-tier segmentation."""
    return {
        "p20": float(np.quantile(scores, 0.20)),
        "p50": float(np.quantile(scores, 0.50)),
        "p80": float(np.quantile(scores, 0.80)),
    }


def assign_risk_tier(score: float, cutoffs: dict[str, float]) -> tuple[str, str]:
    """Maps a risk score to (tier name, recommended retention playbook)."""
    if score >= cutoffs["p80"]:
        tier = "Critical Risk"
    elif score >= cutoffs["p50"]:
        tier = "High Risk"
    elif score >= cutoffs["p20"]:
        tier = "Moderate Risk"
    else:
        tier = "Low Risk (Likely Repeat)"
    return tier, PLAYBOOKS[tier]
