"""Part D: Prompt builder and deterministic mock LLM for grounded care answers."""

import os
import re

STATIC_SYSTEM_PROMPT = """Goal:
Answer the customer's Swiggy care question accurately, concisely, and politely using only the provided Context.

Constraint:
- Answer ONLY from the facts present in the Context section; never invent rules, numbers, or timelines.
- Cite the exact source tag in square brackets at the end of the answer (for example [P01] or [MEMORY]).
- When the Context does not contain enough information to answer the question, reply with exactly: No policy found for this question.
- Keep every answer under 80 words.

Format:
<Concise grounded answer under 80 words> [<SOURCE_TAG>]

Example:
Example 1 (Grounded Policy Answer):
Context:
[P01] ## P01 - Late Delivery Compensation: When an order arrives 30 minutes or more after the promised ETA, the customer receives a 50 INR wallet credit.
Question: My order is 35 minutes late, what compensation do I get?
Answer: You receive a 50 INR wallet credit when your order arrives 30 minutes or more past the promised ETA [P01].

Example 2 (Out-of-Scope Refusal):
Context:
INSUFFICIENT_CONTEXT
Question: What is the capital of Australia?
Answer: No policy found for this question.
"""


def ensure_system_prompt_file(path: str = "prompts/system_prompt.md") -> None:
    """Persist the static system prompt template to prompts/system_prompt.md."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(STATIC_SYSTEM_PROMPT.strip() + "\n")


def build_prompt(query: str, chunks: list[dict], history: list[dict] | None = None) -> str:
    """Build a structured prompt with Goal, Context, Constraint, Format, and Example sections."""
    ensure_system_prompt_file()

    if not chunks:
        context_block = "INSUFFICIENT_CONTEXT"
    else:
        ctx_lines = []
        for ch in chunks:
            tag = ch.get("id", "UNKNOWN")
            if not tag.startswith("["):
                tag = f"[{tag}]"
            ctx_lines.append(f"{tag} {ch.get('text', '').strip()}")
        context_block = "\n".join(ctx_lines)

    hist_note = ""
    if history:
        recent = history[-4:]
        hist_str = " | ".join(f"{t.get('role', 'user')}: {t.get('text', '')}" for t in recent)
        hist_note = f"\nConversation History: {hist_str}"

    prompt = (
        "Goal:\n"
        "Answer the customer's Swiggy care question accurately and concisely using only the provided Context.\n\n"
        "Context:\n"
        f"{context_block}\n\n"
        "Constraint:\n"
        "- Answer only from the Context above; never invent rules or policies.\n"
        "- Cite the source tag in square brackets at the end of your answer (for example [P05] or [MEMORY]).\n"
        "- Say 'No policy found for this question.' plainly when the Context is marked INSUFFICIENT_CONTEXT.\n"
        "- Keep the answer strictly under 80 words.\n\n"
        "Format:\n"
        "<Grounded response under 80 words> [<SOURCE_TAG>]\n\n"
        "Example:\n"
        "Example 1:\n"
        "Context: [P01] When an order arrives 30 minutes or more after the promised ETA, the customer receives a 50 INR wallet credit.\n"
        "Question: How much credit for a 35 minute delay?\n"
        "Answer: You receive a 50 INR wallet credit when your order arrives 30 minutes or more after the promised ETA [P01].\n\n"
        "Example 2:\n"
        "Context: INSUFFICIENT_CONTEXT\n"
        "Question: What is the capital of Australia?\n"
        "Answer: No policy found for this question.\n\n"
        f"Question: {query}{hist_note}\n"
        "Answer:"
    )
    return prompt


def mock_llm(prompt: str) -> str:
    """Deterministic local LLM that extracts the first Context chunk and cites its tag."""
    m = re.search(r"Context:\n(.*?)\n\nConstraint:", prompt, flags=re.DOTALL)
    if not m:
        return "No policy found for this question."

    context_text = m.group(1).strip()
    if not context_text or "INSUFFICIENT_CONTEXT" in context_text:
        return "No policy found for this question."

    first_line = context_text.splitlines()[0].strip()
    tag_match = re.match(r"^\[([^\]]+)\]\s*(.*)$", first_line)
    if not tag_match:
        return "No policy found for this question."

    tag = tag_match.group(1).strip()
    body = tag_match.group(2).strip()

    body = re.sub(r"^#+\s*P\d+\s*-\s*[^:]+:\s*", "", body)
    body = re.sub(r"^#+\s*P\d+\s*-\s*", "", body)

    words = body.split()
    if len(words) > 65:
        body = " ".join(words[:65]).rstrip(".,;:") + "."
    elif not body.endswith((".", "!", "?")):
        body = body + "."

    return f"{body} [{tag}]"
