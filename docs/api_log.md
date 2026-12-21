# API Execution Log & Model Card Summary (Part F)

## 1. Local Server Startup Command
```bash
uvicorn app:app --host 127.0.0.1 --port 8000
```

## 2. Live Endpoint Request & Response Logs

### `GET /health`
**Status:** `200`
```json
{
  "status": "ok",
  "model_version": "v2",
  "risk_threshold": 0.2
}
```

### `POST /predict`
**Request Payload:**
```json
{
  "order_id": "ORD001627",
  "customer_id": "C0878",
  "order_date": "2026-03-16",
  "order_hour": 22,
  "city": "Mumbai",
  "city_tier": "Metro",
  "cuisine_category": "Biryani",
  "membership_level": "Silver",
  "payment_mode": "UPI",
  "weather": "Clear",
  "items_count": 4,
  "order_value_inr": 864,
  "delivery_distance_km": 3.0,
  "promised_eta_min": 33,
  "actual_delivery_min": 57,
  "restaurant_rating": 3.4,
  "customer_age": 29.0,
  "customer_tenure_days": 654,
  "orders_last_90d": 4,
  "avg_order_value_inr": 766
}
```
**Response (`200`):**
```json
{
  "order_id": "ORD001627",
  "refund_probability": 0.2003,
  "risk_threshold": 0.2,
  "is_high_risk": true
}
```

### `POST /triage`
**Request Payload:**
```json
{
  "ticket_text": "money got debited from my upi but order not confirmed"
}
```
**Response (`200`):**
```json
{
  "category": "payment_failure",
  "confidence": 0.8022
}
```

### `POST /ask` (Turn 1 — Order Delay & Memory Capture)
**Response (`200`):**
```json
{
  "session_id": "demo_user_1",
  "answer": "From session memory: Customer name is Priya From, customer city is Mumbai, last mentioned order ID is ORD000001. [MEMORY]",
  "trace": [
    {
      "thought": "Perceived category 'refund_status' (0.24) and a memory recall request; reading session key facts and buffer.",
      "action": "memory_lookup",
      "action_input": {
        "query": "Hi, my name is Priya from Mumbai. Order ORD000001 is late, what credit do I get?"
      },
      "observation": "From session memory: Customer name is Priya From, customer city is Mumbai, last mentioned order ID is ORD000001."
    },
    {
      "thought": "Perceived category 'refund_status' (0.24) with order ID 'ORD000001'. Calling get_order_details first to verify the order and inspect delivery timings.",
      "action": "get_order_details",
      "action_input": {
        "order_id": "ORD000001"
      },
      "observation": "{'order_id': 'ORD000001', 'customer_id': 'C0304', 'city': 'Bengaluru', 'payment_mode': 'UPI', 'promised_eta_min': 31, 'actual_delivery_min': 60, 'delay_min': 29, 'order_value_inr': 334, 'membership_level': 'Gold'}"
    },
    {
      "thought": "Order 'ORD000001' exists (delay=29 min). Checking P01 delay compensation.",
      "action": "check_delay_compensation",
      "action_input": {
        "order_id": "ORD000001"
      },
      "observation": "{'order_id': 'ORD000001', 'delay_min': 29, 'compensation_inr': 0, 'policy_id': 'P01'}"
    },
    {
      "thought": "Assessing refund risk probability for order 'ORD000001' using model_v2.",
      "action": "predict_refund_risk",
      "action_input": {
        "order_id": "ORD000001"
      },
      "observation": "{'order_id': 'ORD000001', 'refund_probability': 0.1997, 'risk_threshold': 0.2, 'is_high_risk': False}"
    },
    {
      "thought": "Perceived category 'refund_status' (0.24); searching policy handbook for relevant rules.",
      "action": "search_policy",
      "action_input": {
        "query": "Hi, my name is Priya from Mumbai. Order ORD000001 is late, what credit do I get?"
      },
      "observation": "Top policy=P01 (score=0.5191)"
    }
  ]
}
```

### `POST /ask` (Turn 2 — Session Memory Recall)
**Response (`200`):**
```json
{
  "session_id": "demo_user_1",
  "answer": "From session memory: Customer name is Priya From, customer city is Mumbai, last mentioned order ID is ORD000001. [MEMORY]",
  "trace": [
    {
      "thought": "Perceived category 'app_or_account' (0.21) and a memory recall request; reading session key facts and buffer.",
      "action": "memory_lookup",
      "action_input": {
        "query": "What is my name and which city am I from?"
      },
      "observation": "From session memory: Customer name is Priya From, customer city is Mumbai, last mentioned order ID is ORD000001."
    },
    {
      "thought": "Perceived category 'app_or_account' (0.21); searching policy handbook for relevant rules.",
      "action": "search_policy",
      "action_input": {
        "query": "What is my name and which city am I from?"
      },
      "observation": "Top policy=P09 (score=0.0634)"
    }
  ]
}
```

## 3. Production Model Card & Known Limitations
* **Intended Use:** Proactive refund-risk flagging (`models/model_v2.pkl`), automated ticket queue triage (`models/ticket_tfidf_v1.pkl`), and grounded policy Q&A (`all-MiniLM-L6-v2` + deterministic `mock_llm`).
* **Decision Threshold & Cost Trade-off:** Configured at `RISK_THRESHOLD` from Part B (`FP = 15 INR`, `FN = 120 INR`) to prioritize catching high-cost refunds while keeping proactive check volume manageable.
* **Fairness & Data Caveats:** Trained on synthetic data (`SEED = 2604`); Tier-2 orders have higher baseline delay rates and small positive test sample counts (~18 orders), so fairness metrics across `city_tier` are indicative only.
* **Deterministic Mock LLM Caveat:** Grounded responses extract the top retrieved policy or `[MEMORY]` chunk verbatim without generative paraphrasing, preventing hallucination at the cost of rigid phrasing.
