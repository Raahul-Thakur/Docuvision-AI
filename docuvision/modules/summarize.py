from __future__ import annotations

from collections import Counter
import re


def summarize_document(text: str, key_fields: dict, entities: dict, object_labels: list[str]) -> str:
    cleaned = [ln.strip() for ln in text.splitlines() if ln.strip()]
    first_line = cleaned[0] if cleaned else "No visible title"
    token_counts = Counter(re.findall(r"[A-Za-z]{4,}", text.lower()))
    common = ", ".join(word for word, _ in token_counts.most_common(5))

    parts = [f"Document hint: {first_line}."]
    if key_fields:
        kv = ", ".join(f"{k}={v}" for k, v in key_fields.items())
        parts.append(f"Extracted key fields: {kv}.")
    if entities:
        ent_count = sum(len(v) for v in entities.values())
        parts.append(f"Named entities detected: {ent_count}.")
    if object_labels:
        parts.append(f"Visual tags: {', '.join(sorted(set(object_labels)))}.")
    if common:
        parts.append(f"Frequent terms: {common}.")
    return " ".join(parts)
