from __future__ import annotations

import hashlib
from datetime import datetime, timezone

import numpy as np

from docuvision.modules.entities import extract_entities
from docuvision.modules.fields import extract_key_fields
from docuvision.modules.layout import detect_tables, infer_layout
from docuvision.modules.objects import detect_object_tags
from docuvision.modules.ocr import merge_text, run_ocr
from docuvision.modules.preprocess import load_image, preprocess_image
from docuvision.modules.summarize import summarize_document
from docuvision.types import DocumentResult


def analyze_document(file_bytes: bytes, filename: str) -> tuple[DocumentResult, np.ndarray]:
    raw = load_image(file_bytes=file_bytes, filename=filename)
    pre = preprocess_image(raw)

    # OCR on denoised grayscale representation.
    ocr_blocks = run_ocr(pre)
    full_text = merge_text(ocr_blocks)

    layout = infer_layout(ocr_blocks, height=raw.shape[0])
    tables = detect_tables(ocr_blocks)
    key_fields = extract_key_fields(full_text)
    entities = extract_entities(full_text)
    tags = detect_object_tags(raw)
    summary = summarize_document(
        text=full_text,
        key_fields=key_fields,
        entities=entities,
        object_labels=[t.label for t in tags],
    )
    metadata = {
        "filename": filename,
        "processed_at_utc": datetime.now(timezone.utc).isoformat(),
        "sha1": hashlib.sha1(file_bytes).hexdigest(),
        "image_width": int(raw.shape[1]),
        "image_height": int(raw.shape[0]),
    }

    result = DocumentResult(
        text=full_text,
        ocr_blocks=ocr_blocks,
        layout=layout,
        key_fields=key_fields,
        named_entities=entities,
        tables=tables,
        object_tags=tags,
        visual_summary=summary,
        metadata=metadata,
    )
    return result, raw
