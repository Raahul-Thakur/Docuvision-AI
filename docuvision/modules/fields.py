from __future__ import annotations

import re
from dateutil.parser import parse as parse_date


def extract_key_fields(text: str) -> dict:
    fields: dict[str, str] = {}
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]

    for ln in lines:
        lower = ln.lower()
        if "invoice" in lower and "number" in lower and "invoice_number" not in fields:
            fields["invoice_number"] = _post_colon_value(ln)
        if ("date" in lower or "issued" in lower) and "date" not in fields:
            maybe = _extract_date(ln)
            if maybe:
                fields["date"] = maybe
        if any(k in lower for k in ("total", "amount due", "grand total")) and "total_amount" not in fields:
            amount = _extract_amount(ln)
            if amount:
                fields["total_amount"] = amount
        if any(k in lower for k in ("name", "customer", "bill to")) and "name" not in fields:
            fields["name"] = _post_colon_value(ln)

    return fields


def _post_colon_value(line: str) -> str:
    if ":" in line:
        return line.split(":", 1)[1].strip()
    return line.strip()


def _extract_amount(line: str) -> str | None:
    m = re.search(r"([₹$€]?\s?\d[\d,]*(?:\.\d{1,2})?)", line)
    return m.group(1).replace(" ", "") if m else None


def _extract_date(line: str) -> str | None:
    m = re.search(
        r"(\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|\d{4}[/-]\d{1,2}[/-]\d{1,2}|[A-Za-z]{3,9}\s+\d{1,2},?\s+\d{2,4})",
        line,
    )
    if not m:
        return None
    raw = m.group(1)
    try:
        return parse_date(raw, dayfirst=False, fuzzy=True).date().isoformat()
    except Exception:
        return raw
