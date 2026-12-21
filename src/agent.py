"""Part E: Tool-using Swiggy Care Copilot agent with validation and session memory."""

import os
import re
from src.llm import build_prompt, mock_llm
from src.memory import Memory
from src.rag import MIN_SCORE
from src.text import classify_ticket
from src.tools import (
    check_delay_compensation,
    get_order_details,
    predict_refund_risk,
    search_policy,
)

RULE_TABLE_MD = """| Condition / Perceived Signal | Selected Tools | Rationale |

| :--- | :--- | :--- |
| Empty or whitespace-only message | *None (Immediate Refusal)* | Reject blank inputs before running models or tools. |
| Malformed order ID token (e.g., `ORD00026` not matching `ORD\\d{6}`) | *None (Immediate Refusal)* | Prevent invalid lookups when an order reference has wrong digit length. |
| Valid-format order ID (`ORD\\d{6}`) not found in `orders_clean.csv` | `get_order_details` (once only) | Verify existence first; halt immediately and refuse politely if not found. |
| Valid order ID present (or remembered `last_order_id` for lateness/compensation) | `get_order_details`, `check_delay_compensation`, `predict_refund_risk` | Fetch delivery times, compute exact P01 wallet credit, and assess refund risk. |
| Policy, refund timeline, payment, cancellation, or account question | `search_policy` | Retrieve top-3 policy sections from `policies.md` above `MIN_SCORE`. |
| Memory recall question (asking about name, city, previous order, or earlier turn) | *Session Memory Lookup (`[MEMORY]`)* | Prepend `[MEMORY]` key facts / recalled turns as the first Context chunk. |"""


def _extract_order_tokens(text: str) -> tuple[str | None, str | None]:
    """Return (valid_order_id, malformed_order_id) detected in text."""
    # Match any ORD-prefixed alphanumeric token
    tokens = re.findall(r"\bORD[A-Z0-9]*\b", text.upper())
    valid_id = None
    malformed_id = None
    for tok in tokens:
        if re.match(r"^ORD\d{6}$", tok):
            valid_id = tok
        else:
            malformed_id = tok
    return valid_id, malformed_id


def _is_memory_query(text: str) -> bool:
    low = text.lower()
    patterns = [
        r"\bmy name\b",
        r"\bwho am i\b",
        r"\bwhich city\b",
        r"\bwhere am i from\b",
        r"\bwhat city\b",
        r"\bwhat order\b",
        r"\bwhich order\b",
        r"\bearlier\b",
        r"\bremember\b",
        r"\blast order\b",
        r"\bprevious\b",
    ]
    return any(re.search(p, low) for p in patterns)


def _needs_policy_search(text: str, category: str) -> bool:
    low = text.lower()
    policy_cues = [
        "policy",
        "rule",
        "how long",
        "days",
        "timeline",
        "cancel",
        "cash",
        "cod",
        "coupon",
        "promo",
        "gold",
        "membership",
        "escalat",
        "change",
        "number",
        "sim",
        "app",
        "freeze",
        "crash",
        "debited",
        "deducted",
        "missing",
        "cold",
        "stale",
        "compensation",
        "credit",
        "refund",
        "fee",
        "charge",
    ]
    if any(cue in low for cue in policy_cues):
        return True
    return category in {
        "payment_failure",
        "refund_status",
        "wrong_or_missing_item",
        "food_quality",
        "app_or_account",
    }


def run_agent(message: str, session: Memory | None = None) -> dict:
    """Execute Perceive -> Reason -> Act -> Observe and return {'answer': str, 'trace': list}."""
    if session is None:
        session = Memory()

    trace: list[dict] = []

    raw_text = "" if message is None else str(message)
    stripped = raw_text.strip()
    if not stripped:
        trace.append(
            {
                "thought": "Received an empty or whitespace-only message; refusing politely without calling any tools.",
                "action": "refuse",
                "action_input": {"reason": "empty_message"},
                "observation": "Refused empty input.",
            }
        )
        ans = "Please enter a message or question so I can assist you with your Swiggy order."
        return {"answer": ans, "trace": trace}

    valid_oid, malformed_oid = _extract_order_tokens(stripped)
    category, confidence = classify_ticket(stripped)

    session.add_turn("user", stripped)

    if malformed_oid is not None and valid_oid is None:
        trace.append(
            {
                "thought": f"Detected malformed order ID '{malformed_oid}' (must match ORD followed by 6 digits); refusing politely with zero tool calls.",
                "action": "refuse",
                "action_input": {"malformed_order_id": malformed_oid},
                "observation": "Refused malformed order ID.",
            }
        )
        ans = (
            f"The order ID '{malformed_oid}' appears invalid. Please provide a valid order ID "
            "starting with ORD followed by exactly 6 digits (for example, ORD000123)."
        )
        session.add_turn("AI", ans)
        return {"answer": ans, "trace": trace}

    remembered_oid = session.get_fact("last_order_id")
    low_msg = stripped.lower()
    lateness_or_order_cue = any(
        w in low_msg for w in ["late", "delay", "compensation", "credit", "eta", "my order", "that order", "risk", "status"]
    )
    target_oid = valid_oid if valid_oid else (remembered_oid if lateness_or_order_cue else None)
    memory_query = _is_memory_query(stripped)
    policy_needed = _needs_policy_search(stripped, category)

    context_chunks: list[dict] = []

    if memory_query:
        name = session.get_fact("name")
        city = session.get_fact("city")
        last_o = session.get_fact("last_order_id")
        recalled = session.recall(stripped, k=2)
        fact_parts = []
        if name:
            fact_parts.append(f"Customer name is {name}")
        if city:
            fact_parts.append(f"customer city is {city}")
        if last_o:
            fact_parts.append(f"last mentioned order ID is {last_o}")

        if fact_parts:
            mem_summary = "From session memory: " + ", ".join(fact_parts) + "."
        elif len(recalled) > 1:
            mem_summary = f"Earlier in this conversation: {recalled[1]['text']}"
        else:
            mem_summary = "No prior personal details have been shared yet in this session."

        trace.append(
            {
                "thought": f"Perceived category '{category}' ({confidence:.2f}) and a memory recall request; reading session key facts and buffer.",
                "action": "memory_lookup",
                "action_input": {"query": stripped},
                "observation": mem_summary,
            }
        )
        context_chunks.append({"id": "MEMORY", "text": mem_summary})

    if target_oid:
        thought_1 = (
            f"Perceived category '{category}' ({confidence:.2f}) with order ID '{target_oid}'. "
            "Calling get_order_details first to verify the order and inspect delivery timings."
        )
        order_obs = get_order_details(target_oid)
        trace.append(
            {
                "thought": thought_1,
                "action": "get_order_details",
                "action_input": {"order_id": target_oid},
                "observation": str(order_obs),
            }
        )

        if "error" in order_obs:
            ans = (
                f"I could not find any order matching '{target_oid}' in our system. "
                "Please double-check your 6-digit order ID and try again."
            )
            session.add_turn("AI", ans)
            return {"answer": ans, "trace": trace}

        comp_obs = check_delay_compensation(target_oid)
        trace.append(
            {
                "thought": f"Order '{target_oid}' exists (delay={order_obs['delay_min']} min). Checking P01 delay compensation.",
                "action": "check_delay_compensation",
                "action_input": {"order_id": target_oid},
                "observation": str(comp_obs),
            }
        )

        risk_obs = predict_refund_risk(target_oid)
        trace.append(
            {
                "thought": f"Assessing refund risk probability for order '{target_oid}' using model_v2.",
                "action": "predict_refund_risk",
                "action_input": {"order_id": target_oid},
                "observation": str(risk_obs),
            }
        )

        order_summary = (
            f"Order {target_oid} ({order_obs['city']}, {order_obs['membership_level']} member, "
            f"value {order_obs['order_value_inr']} INR, paid via {order_obs['payment_mode']}) "
            f"had promised ETA {order_obs['promised_eta_min']} min and actual delivery {order_obs['actual_delivery_min']} min "
            f"(delay {order_obs['delay_min']} min), qualifying for {comp_obs['compensation_inr']} INR wallet credit under P01; "
            f"refund risk is {risk_obs['refund_probability']:.2f} (high_risk={risk_obs['is_high_risk']})."
        )
        context_chunks.append({"id": "P01", "text": order_summary})

    if policy_needed or not context_chunks:
        pol_obs = search_policy(stripped)
        top_hits = pol_obs.get("results", [])
        top_score = top_hits[0]["score"] if top_hits else 0.0
        trace.append(
            {
                "thought": f"Perceived category '{category}' ({confidence:.2f}); searching policy handbook for relevant rules.",
                "action": "search_policy",
                "action_input": {"query": stripped},
                "observation": f"Top policy={top_hits[0]['id'] if top_hits else 'NONE'} (score={top_score:.4f})",
            }
        )
        if top_hits and top_score >= MIN_SCORE:
            for item in top_hits:
                context_chunks.append({"id": item["id"], "text": item["text"]})

    prompt = build_prompt(stripped, context_chunks, history=session.buffer[:-1])
    final_answer = mock_llm(prompt)
    session.add_turn("AI", final_answer)
    return {"answer": final_answer, "trace": trace}


def generate_agent_report() -> None:
    """Run validation tests and multi-turn scenarios and write docs/agent_report.md."""
    val_cases = [
        ("Empty / Whitespace Message", "   "),
        ("Malformed Order ID (ORD00026)", "Where is my order ORD00026?"),
        ("Non-Existent Valid Order ID (ORD999999)", "Check compensation for order ORD999999"),
    ]
    val_sections = []
    for title, msg in val_cases:
        res = run_agent(msg, Memory())
        trace_lines = [
            f"  * Step {i+1}: `thought`: {t['thought']} | `action`: `{t['action']}` | `action_input`: `{t['action_input']}` | `observation`: `{t['observation']}`"
            for i, t in enumerate(res["trace"])
        ]
        val_sections.append(
            f"### {title}\n* **User Input:** `{repr(msg)}`\n* **Tool Calls Count:** {sum(1 for t in res['trace'] if t['action'] != 'refuse')}\n* **Agent Answer:** {res['answer']}\n* **Trace:**\n"
            + "\n".join(trace_lines)
        )

    mem1 = Memory()
    s1_turns = [
        "Hi, my name is Rohan and I am from Bengaluru. My order ORD000001 is late, do I get compensation?",
        "What is my name, which city am I from, and what order did I ask about?",
    ]
    s1_md = []
    for idx, u_msg in enumerate(s1_turns, start=1):
        out = run_agent(u_msg, mem1)
        t_lines = [
            f"  * `thought`: {t['thought']}\n  * `action`: `{t['action']}` (`{t['action_input']}`)\n  * `observation`: {t['observation']}"
            for t in out["trace"]
        ]
        s1_md.append(
            f"**Turn {idx} — User:** {u_msg}\n\n"
            + "\n".join(t_lines)
            + f"\n\n**Agent Answer:** {out['answer']}\n"
        )

    mem2 = Memory()
    s2_turns = [
        "Money got debited from my UPI for order ORD000010 but the order was not confirmed.",
        "How long until that money is reversed automatically?",
    ]
    s2_md = []
    for idx, u_msg in enumerate(s2_turns, start=1):
        out = run_agent(u_msg, mem2)
        t_lines = [
            f"  * `thought`: {t['thought']}\n  * `action`: `{t['action']}` (`{t['action_input']}`)\n  * `observation`: {t['observation']}"
            for t in out["trace"]
        ]
        s2_md.append(
            f"**Turn {idx} — User:** {u_msg}\n\n"
            + "\n".join(t_lines)
            + f"\n\n**Agent Answer:** {out['answer']}\n"
        )

    report_lines = [
        "# Care Agent Architecture, Validation & Traces (Part E)",
        "",
        "## 1. Tool-Routing Rule Table",
        RULE_TABLE_MD,
        "",
        "---",
        "## 2. Input Validation Behaviour (Three Required Edge Cases)",
        *val_sections,
        "",
        "---",
        "## 3. Multi-Turn Agent Scenario Traces (Thought / Action / Observation)",
        "### Scenario 1: Order Delay Compensation & Session Memory Recall",
        *s1_md,
        "### Scenario 2: Failed Payment Order Check & Follow-Up Policy Query",
        *s2_md,
    ]

    os.makedirs("docs", exist_ok=True)
    with open("docs/agent_report.md", "w", encoding="utf-8") as f:
        f.write("\n".join(report_lines) + "\n")
    print("Part E complete! Saved docs/agent_report.md")


if __name__ == "__main__":
    generate_agent_report()
