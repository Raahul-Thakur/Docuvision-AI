from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class OCRBlock:
    text: str
    confidence: float
    bbox: list[int]
    line_no: int | None = None


@dataclass
class ObjectTag:
    label: str
    confidence: float
    bbox: list[int] | None = None
    source: str = "heuristic"


@dataclass
class TableCell:
    row: int
    col: int
    text: str


@dataclass
class TableData:
    rows: int
    cols: int
    cells: list[TableCell] = field(default_factory=list)


@dataclass
class DocumentResult:
    text: str
    ocr_blocks: list[OCRBlock]
    layout: dict[str, Any]
    key_fields: dict[str, Any]
    named_entities: dict[str, list[str]]
    tables: list[TableData]
    object_tags: list[ObjectTag]
    visual_summary: str
    metadata: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["tables"] = [
            {
                "rows": t.rows,
                "cols": t.cols,
                "cells": [asdict(c) for c in t.cells],
            }
            for t in self.tables
        ]
        return payload
