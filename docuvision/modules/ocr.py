from __future__ import annotations

from typing import Iterable

import cv2
import numpy as np

from docuvision.types import OCRBlock


def _ocr_easyocr(image_bgr: np.ndarray) -> list[OCRBlock]:
    import easyocr

    reader = easyocr.Reader(["en"], gpu=False)
    results = reader.readtext(image_bgr)
    blocks: list[OCRBlock] = []
    for idx, (pts, text, conf) in enumerate(results):
        xs = [int(p[0]) for p in pts]
        ys = [int(p[1]) for p in pts]
        bbox = [min(xs), min(ys), max(xs), max(ys)]
        blocks.append(OCRBlock(text=text.strip(), confidence=float(conf), bbox=bbox, line_no=idx))
    return [b for b in blocks if b.text]


def _ocr_tesseract(image_bgr: np.ndarray) -> list[OCRBlock]:
    import pytesseract

    data = pytesseract.image_to_data(image_bgr, output_type=pytesseract.Output.DICT)
    blocks: list[OCRBlock] = []
    n = len(data["text"])
    for i in range(n):
        text = (data["text"][i] or "").strip()
        if not text:
            continue
        x, y, w, h = (
            int(data["left"][i]),
            int(data["top"][i]),
            int(data["width"][i]),
            int(data["height"][i]),
        )
        conf_raw = data["conf"][i]
        try:
            conf = max(0.0, min(1.0, float(conf_raw) / 100.0))
        except Exception:
            conf = 0.0
        blocks.append(OCRBlock(text=text, confidence=conf, bbox=[x, y, x + w, y + h], line_no=i))
    return blocks


def run_ocr(image_bgr: np.ndarray) -> list[OCRBlock]:
    errors: list[str] = []
    for runner in (_ocr_easyocr, _ocr_tesseract):
        try:
            blocks = runner(image_bgr)
            if blocks:
                return blocks
        except Exception as exc:  # pragma: no cover
            errors.append(f"{runner.__name__}: {exc}")
    raise RuntimeError(f"OCR failed. Attempts: {' | '.join(errors) if errors else 'none'}")


def merge_text(blocks: Iterable[OCRBlock]) -> str:
    lines = sorted(blocks, key=lambda b: (b.bbox[1], b.bbox[0]))
    return "\n".join(block.text for block in lines if block.text)


def draw_ocr_boxes(image_bgr: np.ndarray, blocks: list[OCRBlock]) -> np.ndarray:
    canvas = image_bgr.copy()
    for b in blocks:
        x1, y1, x2, y2 = b.bbox
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 180, 0), 2)
    return canvas
