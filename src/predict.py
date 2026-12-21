"""Parts B & F: Refund-risk model loading and inference helpers."""

import os
import joblib
import pandas as pd
from src.features import build_features

RISK_THRESHOLD = 0.2

SEGMENT_CATEGORIES = [
    "Frequent Loyalists",
    "High-Value Occasional",
    "New / Low-Frequency",
]
DISTANCE_BAND_CATEGORIES = ["Long", "Medium", "Short", "Very Long"]


def load_model(version: str = "v2") -> dict:
    """Load serialized model artifact ('v1' or 'v2') via joblib."""
    path = os.path.join("models", f"model_{version}.pkl")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Model artifact not found at {path}")
    return joblib.load(path)


def prepare_model_matrix(df: pd.DataFrame, feature_columns: list[str]) -> pd.DataFrame:
    """Align engineered order features + segment one-hot columns to exact training schema."""
    X = df.copy()
    if "segment" in X.columns:
        X["segment"] = pd.Categorical(X["segment"], categories=SEGMENT_CATEGORIES)
        X = pd.get_dummies(X, columns=["segment"], dtype=int)
    if "distance_band" in X.columns:
        X["distance_band"] = pd.Categorical(
            X["distance_band"], categories=DISTANCE_BAND_CATEGORIES
        )
        X = pd.get_dummies(X, columns=["distance_band"], dtype=int)

    for col in feature_columns:
        if col not in X.columns:
            X[col] = 0
    return X[feature_columns]


def predict_one(order_dict: dict, version: str = "v2") -> float:
    """Predict refund probability for a single cleaned order dictionary."""
    artifact = load_model(version)
    model = artifact["model"]
    scaler = artifact.get("scaler")
    feature_cols = artifact["feature_columns"]

    row_df = pd.DataFrame([order_dict])
    if "is_high_value_order" not in row_df.columns:
        row_df["is_high_value_order"] = 0

    feat_df = build_features(row_df)

    seg_path = "data/processed/customer_segments.csv"
    cust_id = order_dict.get("customer_id")
    segment_val = None
    if os.path.exists(seg_path) and cust_id is not None:
        seg_df = pd.read_csv(seg_path)
        match = seg_df.loc[seg_df["customer_id"] == cust_id, "segment"]
        if not match.empty:
            segment_val = match.iloc[0]

    if segment_val is None and os.path.exists("models/segmenter.pkl"):
        seg_art = joblib.load("models/segmenter.pkl")
        vals = seg_art["scaler"].transform(row_df[seg_art["cols"]])
        cid = int(seg_art["kmeans"].predict(vals)[0])
        segment_val = seg_art["name_map"][cid]

    feat_df["segment"] = segment_val
    X = prepare_model_matrix(feat_df, feature_cols)
    if scaler is not None:
        X_in = scaler.transform(X)
    else:
        X_in = X

    prob = float(model.predict_proba(X_in)[0, 1])
    return prob


def predict_batch(input_csv: str, output_csv: str, version: str = "v2") -> pd.DataFrame:
    """Score a CSV of cleaned orders and write predictions to output_csv."""
    df = pd.read_csv(input_csv)
    probs = [predict_one(row.to_dict(), version=version) for _, row in df.iterrows()]
    out = df.copy()
    out["refund_probability"] = probs
    out["high_risk"] = (out["refund_probability"] >= RISK_THRESHOLD).astype(int)
    os.makedirs(os.path.dirname(output_csv) or ".", exist_ok=True)
    out.to_csv(output_csv, index=False)
    return out
