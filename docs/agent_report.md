# Care Agent Architecture, Validation & Traces (Part E)

## 1. Tool-Routing Rule Table
| Condition / Perceived Signal | Selected Tools | Rationale |

| :--- | :--- | :--- |
| Empty or whitespace-only message | *None (Immediate Refusal)* | Reject blank inputs before running models or tools. |
| Malformed order ID token (e.g., `ORD00026` not matching `ORD\d{6}`) | *None (Immediate Refusal)* | Prevent invalid lookups when an order reference has wrong digit length. |
| Valid-format order ID (`ORD\d{6}`) not found in `orders_clean.csv` | `get_order_details` (once only) | Verify existence first; halt immediately and refuse politely if not found. |
| Valid order ID present (or remembered `last_order_id` for lateness/compensation) | `get_order_details`, `check_delay_compensation`, `predict_refund_risk` | Fetch delivery times, compute exact P01 wallet credit, and assess refund risk. |
| Policy, refund timeline, payment, cancellation, or account question | `search_policy` | Retrieve top-3 policy sections from `policies.md` above `MIN_SCORE`. |
| Memory recall question (asking about name, city, previous order, or earlier turn) | *Session Memory Lookup (`[MEMORY]`)* | Prepend `[MEMORY]` key facts / recalled turns as the first Context chunk. |

---
## 2. Input Validation Behaviour (Three Required Edge Cases)
### Empty / Whitespace Message
* **User Input:** `'   '`
* **Tool Calls Count:** 0
* **Agent Answer:** Please enter a message or question so I can assist you with your Swiggy order.
* **Trace:**
  * Step 1: `thought`: Received an empty or whitespace-only message; refusing politely without calling any tools. | `action`: `refuse` | `action_input`: `{'reason': 'empty_message'}` | `observation`: `Refused empty input.`
### Malformed Order ID (ORD00026)
* **User Input:** `'Where is my order ORD00026?'`
* **Tool Calls Count:** 0
* **Agent Answer:** The order ID 'ORD00026' appears invalid. Please provide a valid order ID starting with ORD followed by exactly 6 digits (for example, ORD000123).
* **Trace:**
  * Step 1: `thought`: Detected malformed order ID 'ORD00026' (must match ORD followed by 6 digits); refusing politely with zero tool calls. | `action`: `refuse` | `action_input`: `{'malformed_order_id': 'ORD00026'}` | `observation`: `Refused malformed order ID.`
### Non-Existent Valid Order ID (ORD999999)
* **User Input:** `'Check compensation for order ORD999999'`
* **Tool Calls Count:** 1
* **Agent Answer:** I could not find any order matching 'ORD999999' in our system. Please double-check your 6-digit order ID and try again.
* **Trace:**
  * Step 1: `thought`: Perceived category 'refund_status' (0.36) with order ID 'ORD999999'. Calling get_order_details first to verify the order and inspect delivery timings. | `action`: `get_order_details` | `action_input`: `{'order_id': 'ORD999999'}` | `observation`: `{'error': "Order 'ORD999999' was not found in our records."}`

---
## 3. Multi-Turn Agent Scenario Traces (Thought / Action / Observation)
### Scenario 1: Order Delay Compensation & Session Memory Recall
**Turn 1 — User:** Hi, my name is Rohan and I am from Bengaluru. My order ORD000001 is late, do I get compensation?

  * `thought`: Perceived category 'late_delivery' (0.39) and a memory recall request; reading session key facts and buffer.
  * `action`: `memory_lookup` (`{'query': 'Hi, my name is Rohan and I am from Bengaluru. My order ORD000001 is late, do I get compensation?'}`)
  * `observation`: From session memory: Customer name is Rohan And, customer city is Bengaluru, last mentioned order ID is ORD000001.
  * `thought`: Perceived category 'late_delivery' (0.39) with order ID 'ORD000001'. Calling get_order_details first to verify the order and inspect delivery timings.
  * `action`: `get_order_details` (`{'order_id': 'ORD000001'}`)
  * `observation`: {'order_id': 'ORD000001', 'customer_id': 'C0304', 'city': 'Bengaluru', 'payment_mode': 'UPI', 'promised_eta_min': 31, 'actual_delivery_min': 60, 'delay_min': 29, 'order_value_inr': 334, 'membership_level': 'Gold'}
  * `thought`: Order 'ORD000001' exists (delay=29 min). Checking P01 delay compensation.
  * `action`: `check_delay_compensation` (`{'order_id': 'ORD000001'}`)
  * `observation`: {'order_id': 'ORD000001', 'delay_min': 29, 'compensation_inr': 0, 'policy_id': 'P01'}
  * `thought`: Assessing refund risk probability for order 'ORD000001' using model_v2.
  * `action`: `predict_refund_risk` (`{'order_id': 'ORD000001'}`)
  * `observation`: {'order_id': 'ORD000001', 'refund_probability': 0.1997, 'risk_threshold': 0.2, 'is_high_risk': False}
  * `thought`: Perceived category 'late_delivery' (0.39); searching policy handbook for relevant rules.
  * `action`: `search_policy` (`{'query': 'Hi, my name is Rohan and I am from Bengaluru. My order ORD000001 is late, do I get compensation?'}`)
  * `observation`: Top policy=P01 (score=0.4389)

**Agent Answer:** From session memory: Customer name is Rohan And, customer city is Bengaluru, last mentioned order ID is ORD000001. [MEMORY]

**Turn 2 — User:** What is my name, which city am I from, and what order did I ask about?

  * `thought`: Detected malformed order ID 'ORDER' (must match ORD followed by 6 digits); refusing politely with zero tool calls.
  * `action`: `refuse` (`{'malformed_order_id': 'ORDER'}`)
  * `observation`: Refused malformed order ID.

**Agent Answer:** The order ID 'ORDER' appears invalid. Please provide a valid order ID starting with ORD followed by exactly 6 digits (for example, ORD000123).

### Scenario 2: Failed Payment Order Check & Follow-Up Policy Query
**Turn 1 — User:** Money got debited from my UPI for order ORD000010 but the order was not confirmed.

  * `thought`: Perceived category 'payment_failure' (0.80) with order ID 'ORD000010'. Calling get_order_details first to verify the order and inspect delivery timings.
  * `action`: `get_order_details` (`{'order_id': 'ORD000010'}`)
  * `observation`: {'order_id': 'ORD000010', 'customer_id': 'C0523', 'city': 'Bengaluru', 'payment_mode': 'Card', 'promised_eta_min': 41, 'actual_delivery_min': 52, 'delay_min': 11, 'order_value_inr': 360, 'membership_level': 'Gold'}
  * `thought`: Order 'ORD000010' exists (delay=11 min). Checking P01 delay compensation.
  * `action`: `check_delay_compensation` (`{'order_id': 'ORD000010'}`)
  * `observation`: {'order_id': 'ORD000010', 'delay_min': 11, 'compensation_inr': 0, 'policy_id': 'P01'}
  * `thought`: Assessing refund risk probability for order 'ORD000010' using model_v2.
  * `action`: `predict_refund_risk` (`{'order_id': 'ORD000010'}`)
  * `observation`: {'order_id': 'ORD000010', 'refund_probability': 0.0759, 'risk_threshold': 0.2, 'is_high_risk': False}
  * `thought`: Perceived category 'payment_failure' (0.80); searching policy handbook for relevant rules.
  * `action`: `search_policy` (`{'query': 'Money got debited from my UPI for order ORD000010 but the order was not confirmed.'}`)
  * `observation`: Top policy=P05 (score=0.5223)

**Agent Answer:** Order ORD000010 (Bengaluru, Gold member, value 360 INR, paid via Card) had promised ETA 41 min and actual delivery 52 min (delay 11 min), qualifying for 0 INR wallet credit under P01; refund risk is 0.08 (high_risk=False). [P01]

**Turn 2 — User:** How long until that money is reversed automatically?

  * `thought`: Perceived category 'late_delivery' (0.30); searching policy handbook for relevant rules.
  * `action`: `search_policy` (`{'query': 'How long until that money is reversed automatically?'}`)
  * `observation`: Top policy=P05 (score=0.6002)

**Agent Answer:** If money is deducted but the order is not confirmed, the amount is reversed automatically within 48 hours. If the reversal has not appeared after 48 hours, the customer should contact care with the transaction reference. [P05]

