from __future__ import annotations

import cv2
import numpy as np

from docuvision.types import ObjectTag


def detect_object_tags(image_bgr: np.ndarray) -> list[ObjectTag]:
    tags: list[ObjectTag] = []
    h, w = image_bgr.shape[:2]

    # Heuristic printed/handwritten estimate from stroke variance.
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    lap_var = cv2.Laplacian(gray, cv2.CV_64F).var()
    if lap_var > 120:
        tags.append(ObjectTag(label="handwritten_area_likely", confidence=0.55, bbox=None, source="heuristic"))
    else:
        tags.append(ObjectTag(label="printed_text_likely", confidence=0.55, bbox=None, source="heuristic"))

    # Face estimate using OpenCV built-in cascade.
    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    face_cascade = cv2.CascadeClassifier(cascade_path)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4, minSize=(30, 30))
    for (x, y, fw, fh) in faces:
        tags.append(
            ObjectTag(
                label="face",
                confidence=0.72,
                bbox=[int(x), int(y), int(x + fw), int(y + fh)],
                source="opencv-haar",
            )
        )

    # Signature-like zones near bottom with long horizontal connected components.
    thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for c in contours:
        x, y, cw, ch = cv2.boundingRect(c)
        if y > h * 0.62 and cw > 120 and 10 < ch < 80 and cw / max(ch, 1) > 4.0:
            tags.append(
                ObjectTag(
                    label="signature_or_stamp_area",
                    confidence=0.6,
                    bbox=[x, y, x + cw, y + ch],
                    source="heuristic",
                )
            )

    if not any(t.label.startswith("signature") for t in tags):
        tags.append(ObjectTag(label="logo_or_stamp_unknown", confidence=0.3, bbox=[0, 0, w // 5, h // 7], source="placeholder"))
    return tags
