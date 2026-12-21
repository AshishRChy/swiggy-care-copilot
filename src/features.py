"""Part A: Feature engineering for Swiggy Care Copilot."""

import os
import pandas as pd

MEMBERSHIP_MAP = {"Basic": 0, "Silver": 1, "Gold": 2}
DISTANCE_BINS = [0.0, 2.5, 5.0, 8.0, 15.0]
DISTANCE_LABELS = ["Short", "Medium", "Long", "Very Long"]

NOMINAL_CATEGORIES = {
    "city_tier": ["Metro", "Tier-2"],
    "cuisine_category": [
        "Biryani",
        "Chinese",
        "Desserts",
        "Fast Food",
        "North Indian",
        "South Indian",
    ],
    "payment_mode": ["Card", "Cash on Delivery", "UPI", "Wallet"],
    "weather": ["Clear", "Rain"],
}

def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Build engineered features from cleaned orders DataFrame without scaling."""
    feat = df.copy()

    order_dt = pd.to_datetime(feat["order_date"])
    feat["order_month"] = order_dt.dt.month
    feat["order_dayofweek"] = order_dt.dt.dayofweek
    feat["is_weekend"] = (feat["order_dayofweek"] >= 5).astype(int)

    feat["delay_min"] = feat["actual_delivery_min"] - feat["promised_eta_min"]
    feat["delay_ratio"] = feat["delay_min"] / feat["promised_eta_min"]
    feat["value_per_item"] = feat["order_value_inr"] / feat["items_count"]

    feat["distance_band"] = pd.cut(
        feat["delivery_distance_km"],
        bins=DISTANCE_BINS,
        labels=DISTANCE_LABELS,
        include_lowest=True,
    ).astype(str)

    feat["membership_level_code"] = feat["membership_level"].map(MEMBERSHIP_MAP).astype(int)

    if "is_high_value_order" in feat.columns:
        feat["is_high_value_order"] = feat["is_high_value_order"].astype(int)

    for col, cats in NOMINAL_CATEGORIES.items():
        feat[col] = pd.Categorical(feat[col], categories=cats)

    feat = pd.get_dummies(
        feat,
        columns=list(NOMINAL_CATEGORIES.keys()),
        dtype=int,
    )

    cols_to_drop = ["order_date", "city", "membership_level"]
    feat = feat.drop(columns=[c for c in cols_to_drop if c in feat.columns])

    return feat

if __name__ == "__main__":
    clean_df = pd.read_csv("data/processed/orders_clean.csv")
    features_df = build_features(clean_df)
    assert features_df["distance_band"].isna().sum() == 0, "Missing values in distance_band"
    os.makedirs("data/processed", exist_ok=True)
    features_df.to_csv("data/processed/orders_features.csv", index=False)
    print(f"Saved data/processed/orders_features.csv with shape {features_df.shape}")
