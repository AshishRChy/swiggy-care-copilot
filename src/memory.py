"""Part E: Session memory with conversation buffer, extracted key facts, and semantic turn recall."""

import re
import numpy as np
from src.rag import cosine_sim, get_embedder


class Memory:
    """Stateful session memory for the Swiggy Care Copilot agent."""

    def __init__(self) -> None:
        self.buffer: list[dict] = []
        self.key_facts: dict = {}
        self._turn_vectors: list[np.ndarray] = []

    def add_turn(self, role: str, text: str) -> None:
        """Append a turn ('user' or 'AI') to the buffer, embed it, and extract key facts."""
        clean = text.strip()
        self.buffer.append({"role": role, "text": clean})

        embedder = get_embedder()
        vec = embedder.encode([clean], convert_to_numpy=True)[0]
        self._turn_vectors.append(vec)

        if role == "user":
            self._extract_facts(clean)

    def _extract_facts(self, text: str) -> None:
        name_match = re.search(
            r"\b(?:my name is|i am)\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)\b",
            text,
            flags=re.IGNORECASE,
        )
        if name_match:
            candidate = name_match.group(1).strip().title()
            if candidate.lower() not in {"from", "waiting", "calling", "writing", "asking", "very", "so"}:
                self.key_facts["name"] = candidate

        city_match = re.search(
            r"\bfrom\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)\b",
            text,
            flags=re.IGNORECASE,
        )
        if city_match:
            city_cand = city_match.group(1).strip().title()
            if city_cand.lower() not in {"my", "the", "a", "an", "swiggy", "yesterday", "last"}:
                self.key_facts["city"] = city_cand

        oid_matches = re.findall(r"\bORD\d{6}\b", text.upper())
        if oid_matches:
            self.key_facts["last_order_id"] = oid_matches[-1]

    def get_fact(self, key: str, default=None):
        """Safe dictionary lookup for key facts."""
        return self.key_facts.get(key, default)

    def recall(self, query: str, k: int = 2) -> list[dict]:
        """Retrieve top-k semantically similar past turns from the conversation buffer."""
        if not self.buffer:
            return []
        embedder = get_embedder()
        q_vec = embedder.encode([query], convert_to_numpy=True)[0]
        scored = []
        for turn, vec in zip(self.buffer, self._turn_vectors):
            sc = cosine_sim(q_vec, vec)
            scored.append({"role": turn["role"], "text": turn["text"], "score": sc})
        scored.sort(key=lambda x: x["score"], reverse=True)
        return scored[:k]
