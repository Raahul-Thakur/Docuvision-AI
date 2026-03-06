from __future__ import annotations

import statistics

from docuvision.types import OCRBlock, TableCell, TableData


def infer_layout(blocks: list[OCRBlock], height: int) -> dict:
    if not blocks:
        return {"headers": [], "paragraphs": [], "footers": []}

    sorted_blocks = sorted(blocks, key=lambda b: (b.bbox[1], b.bbox[0]))
    headers: list[str] = []
    paragraphs: list[str] = []
    footers: list[str] = []

    for block in sorted_blocks:
        y_mid = (block.bbox[1] + block.bbox[3]) / 2.0
        if y_mid < height * 0.18:
            headers.append(block.text)
        elif y_mid > height * 0.86:
            footers.append(block.text)
        else:
            paragraphs.append(block.text)

    return {"headers": headers, "paragraphs": paragraphs, "footers": footers}


def detect_tables(blocks: list[OCRBlock]) -> list[TableData]:
    if len(blocks) < 6:
        return []

    row_tolerance = 18
    rows: list[list[OCRBlock]] = []
    for b in sorted(blocks, key=lambda x: (x.bbox[1], x.bbox[0])):
        y = (b.bbox[1] + b.bbox[3]) // 2
        placed = False
        for row in rows:
            y_row = statistics.mean([(r.bbox[1] + r.bbox[3]) // 2 for r in row])
            if abs(y - y_row) <= row_tolerance:
                row.append(b)
                placed = True
                break
        if not placed:
            rows.append([b])

    aligned_rows = [sorted(r, key=lambda x: x.bbox[0]) for r in rows if len(r) >= 3]
    if len(aligned_rows) < 2:
        return []

    col_count = min(len(r) for r in aligned_rows)
    table = TableData(rows=len(aligned_rows), cols=col_count)
    for r_idx, row in enumerate(aligned_rows):
        for c_idx, cell_block in enumerate(row[:col_count]):
            table.cells.append(TableCell(row=r_idx, col=c_idx, text=cell_block.text))
    return [table]
