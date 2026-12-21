"""Part E: Agent tools wrapping order lookup, P01 compensation, refund risk, and policy RAG."""

import re
import pandas as pd
from src.predict import RISK_THRESHOLD, predict_one
from src.rag import retrieve

ORDER_ID_PATTERN = re.compile(r"^ORD\d{6}$")
CLEAN_ORDERS_PATH = "data/processed/orders_clean.csv"


def _load_clean_orders() -> pd.DataFrame:
    return pd.read_csv(CLEAN_ORDERS_PATH)


def get_order_details(order_id: str) -> dict:
    """Look up an order in data/processed/orders_clean.csv and return key fields."""
    oid = str(order_id).strip().upper()
    if not ORDER_ID_PATTERN.match(oid):
        return {"error": f"Malformed order ID '{order_id}'. Expected format ORD followed by 6 digits."}

    df = _load_clean_orders()
    match = df[df["order_id"] == oid]
    if match.empty:
        return {"error": f"Order '{oid}' was not found in our records."}

    row = match.iloc[0]
    delay_min = int(row["actual_delivery_min"] - row["promised_eta_min"])
    return {
        "order_id": oid,
        "customer_id": str(row["customer_id"]),
        "city": str(row["city"]),
        "payment_mode": str(row["payment_mode"]),
        "promised_eta_min": int(row["promised_eta_min"]),
        "actual_delivery_min": int(row["actual_delivery_min"]),
        "delay_min": delay_min,
        "order_value_inr": int(row["order_value_inr"]),
        "membership_level": str(row["membership_level"]),
    }


def check_delay_compensation(order_id: str) -> dict:
    """Apply Policy P01 compensation rules based on delivery delay minutes."""
    details = get_order_details(order_id)
    if "error" in details:
        return details

    delay = details["delay_min"]
    if delay >= 60:
        comp_inr = 100
    elif delay >= 30:
        comp_inr = 50
    else:
        comp_inr = 0

    return {
        "order_id": details["order_id"],
        "delay_min": delay,
        "compensation_inr": comp_inr,
        "policy_id": "P01",
    }


def predict_refund_risk(order_id: str) -> dict:
    """Build features for order_id and predict refund risk using models/model_v2.pkl."""
    oid = str(order_id).strip().upper()
    if not ORDER_ID_PATTERN.match(oid):
        return {"error": f"Malformed order ID '{order_id}'. Expected format ORD followed by 6 digits."}

    df = _load_clean_orders()
    match = df[df["order_id"] == oid]
    if match.empty:
        return {"error": f"Order '{oid}' was not found in our records."}

    order_dict = match.drop(columns=["refund_requested"]).iloc[0].to_dict()
    prob = predict_one(order_dict, version="v2")
    return {
        "order_id": oid,
        "refund_probability": round(float(prob), 4),
        "risk_threshold": float(RISK_THRESHOLD),
        "is_high_risk": bool(prob >= RISK_THRESHOLD),
    }


def search_policy(query: str) -> dict:
    """Retrieve top-3 matching care policy sections using Part D semantic retrieval."""
    results = retrieve(query, k=3)
    return {
        "query": query,
        "results": results,
    }
