# Docuvision AI

Docuvision AI is a modular document analysis app that accepts images or PDFs and returns:

- OCR text
- Estimated layout sections (header/body/footer)
- Table-like structure
- Key fields (name/date/amount/invoice number)
- Named entities
- Object tags (face/signature/stamp-like regions)
- Visual summary

## Quick Start

1. Create and activate a virtual environment.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Run the app:

```bash
streamlit run app.py
```

4. Upload a document in the browser UI.

## Pipeline Design

`docuvision/pipeline.py` orchestrates the modular steps:

1. `modules/preprocess.py`
2. `modules/ocr.py`
3. `modules/layout.py`
4. `modules/fields.py`
5. `modules/entities.py`
6. `modules/objects.py`
7. `modules/summarize.py`

Each module can be replaced with stronger models:

- Object detection: YOLOv8 / Faster R-CNN
- OCR: TrOCR / PaddleOCR
- Layout parsing: LayoutLM / Donut / PubLayNet
- Document VQA/Summary: Donut / BLIP / Pix2Struct

## Notes

- OCR tries EasyOCR first, then Tesseract fallback.
- For PDF, first page is converted to image using `pdf2image`.
- If `spacy` model `en_core_web_sm` is unavailable, entity extraction falls back to regex.
- Current table detection is heuristic and works best on regular text grids.

## Suggested Next Upgrades

- Add model selectors in UI (EasyOCR/TrOCR/PaddleOCR).
- Integrate YOLO weights for robust stamp/signature/logo detection.
- Add export to Excel/PDF and a batch-processing mode.
