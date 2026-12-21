"""Part F: Local FastAPI service exposing refund-risk prediction, ticket triage, and the Care Agent."""

from fastapi import FastAPI
from pydantic import BaseModel

from src.agent import run_agent
from src.memory import Memory
from src.predict import RISK_THRESHOLD, predict_one
from src.text import classify_ticket

app = FastAPI(title="Swiggy Care Copilot API", version="1.0.0")
SESSIONS: dict[str, Memory] = {}

class OrderInput(BaseModel):
    order_id: str
    customer_id: str
    order_date: str
    order_hour: int
    city: str
    city_tier: str
    cuisine_category: str
    membership_level: str
    payment_mode: str
    weather: str
    items_count: int
    order_value_inr: int
    delivery_distance_km: float
    promised_eta_min: int
    actual_delivery_min: int
    restaurant_rating: float
    customer_age: float
    customer_tenure_days: int
    orders_last_90d: int
    avg_order_value_inr: int

class TicketInput(BaseModel):
    ticket_text: str

class AskInput(BaseModel):
    message: str
    session_id: str = "default"

@app.get("/health")
def health() -> dict:
    """Health check endpoint confirming service readiness."""
    return {"status": "ok", "model_version": "v2", "risk_threshold": RISK_THRESHOLD}

@app.post("/predict")
def predict_endpoint(payload: OrderInput) -> dict:
    """Predict refund probability and high-risk flag for a single cleaned order."""
    order_dict = payload.model_dump()
    prob = predict_one(order_dict, version="v2")
    return {
        "order_id": payload.order_id,
        "refund_probability": round(prob, 4),
        "risk_threshold": RISK_THRESHOLD,
        "is_high_risk": bool(prob >= RISK_THRESHOLD),
    }

@app.post("/triage")
def triage_endpoint(payload: TicketInput) -> dict:
    """Classify incoming ticket text into its support queue category."""
    category, confidence = classify_ticket(payload.ticket_text)
    return {
        "category": category,
        "confidence": round(confidence, 4),
    }

@app.post("/ask")
def ask_endpoint(payload: AskInput) -> dict:
    """Run the stateful Care Agent on a customer message."""
    if payload.session_id not in SESSIONS:
        SESSIONS[payload.session_id] = Memory()
    result = run_agent(payload.message, SESSIONS[payload.session_id])
    return {
        "session_id": payload.session_id,
        "answer": result["answer"],
        "trace": result["trace"],
    }
