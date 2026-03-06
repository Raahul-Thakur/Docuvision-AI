from __future__ import annotations

import json

import pandas as pd
import streamlit as st

from docuvision.modules.ocr import draw_ocr_boxes
from docuvision.modules.preprocess import to_pil
from docuvision.pipeline import analyze_document


st.set_page_config(page_title="Docuvision AI", page_icon="📄", layout="wide")
st.title("Docuvision AI")
st.caption("OCR + layout + table + key field + entity + object-tag extraction")

uploaded = st.file_uploader(
    "Upload image or PDF",
    type=["png", "jpg", "jpeg", "webp", "bmp", "tif", "tiff", "pdf"],
)

if uploaded:
    with st.spinner("Analyzing document..."):
        data = uploaded.read()
        result, raw_image = analyze_document(data, uploaded.name)
        payload = result.to_dict()

    left, right = st.columns([1.1, 1.0])
    with left:
        st.subheader("Detected Regions")
        boxed = draw_ocr_boxes(raw_image, result.ocr_blocks)
        st.image(to_pil(boxed), use_container_width=True)

    with right:
        st.subheader("Visual Summary")
        st.write(result.visual_summary)
        st.subheader("Key Fields")
        st.json(result.key_fields)
        st.subheader("Object Tags")
        st.json([t.__dict__ for t in result.object_tags])

    tabs = st.tabs(["Text", "Layout", "Tables", "Entities", "Raw JSON"])
    with tabs[0]:
        st.text_area("OCR Text", result.text, height=260)
    with tabs[1]:
        st.json(result.layout)
    with tabs[2]:
        if result.tables:
            for idx, table in enumerate(result.tables, start=1):
                st.markdown(f"**Table {idx}** ({table.rows} x {table.cols})")
                frame = pd.DataFrame("", index=range(table.rows), columns=range(table.cols))
                for cell in table.cells:
                    frame.iat[cell.row, cell.col] = cell.text
                st.dataframe(frame, use_container_width=True)
        else:
            st.info("No table patterns detected.")
    with tabs[3]:
        st.json(result.named_entities)
    with tabs[4]:
        st.json(payload)

    st.download_button(
        "Download JSON",
        data=json.dumps(payload, indent=2),
        file_name=f"{uploaded.name}.analysis.json",
        mime="application/json",
    )
