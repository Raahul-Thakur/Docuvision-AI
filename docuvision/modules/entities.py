from __future__ import annotations

import re


def extract_entities(text: str) -> dict[str, list[str]]:
    try:
        import spacy

        nlp = spacy.load("en_core_web_sm")
        doc = nlp(text)
        buckets: dict[str, set[str]] = {}
        for ent in doc.ents:
            buckets.setdefault(ent.label_, set()).add(ent.text.strip())
        return {k: sorted(v) for k, v in buckets.items() if v}
    except Exception:
        return _regex_entities(text)


def _regex_entities(text: str) -> dict[str, list[str]]:
    emails = sorted(set(re.findall(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", text)))
    phones = sorted(set(re.findall(r"(?:\+?\d{1,3}[-.\s]?)?(?:\(?\d{2,4}\)?[-.\s]?){2,4}\d{2,4}", text)))
    urls = sorted(set(re.findall(r"https?://[^\s]+", text)))
    org_like = sorted(set(re.findall(r"\b[A-Z][A-Za-z0-9&]+\s(?:Ltd|LLP|Inc|Corp|Company)\b", text)))
    out = {
        "EMAIL": emails,
        "PHONE": phones[:10],
        "URL": urls,
        "ORG": org_like,
    }
    return {k: v for k, v in out.items() if v}
