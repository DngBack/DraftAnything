"""Hợp đồng ra ngoài: tầng Knowledge Access trả cho agent platform.

Khớp External Knowledge API của Dify: response {"records": [{content, score, title, metadata}]}
(xem dify/api/services/knowledge/external/service.py). Trích dẫn đi trong metadata.
"""
from __future__ import annotations

from pydantic import Field

from .common import Strict
from .raw import BBox, CanonicalRecord, Element
from .semantic import Chunk


class Citation(Strict):
    doc_id: str
    version: int
    chunk_id: str
    page_span: tuple[int, int]
    bboxes: list[tuple[int, BBox]] = Field(default_factory=list, description="(trang, bbox) của các element trong chunk.")
    section_path: list[str] = Field(default_factory=list)
    so_ky_hieu: str | None = None
    ngay_ban_hanh: str | None = None


class RetrievalRecord(Strict):
    content: str
    score: float
    title: str
    metadata: Citation


class RetrievalResponse(Strict):
    records: list[RetrievalRecord]


def to_record(chunk: Chunk, score: float, canonical: CanonicalRecord, elements: dict[str, Element]) -> RetrievalRecord:
    """Chiếu Chunk (tầng 2) + CanonicalRecord (tầng 1) thành record mỏng cho Dify/MCP.

    Lưu ý: hàm này chỉ gọi SAU khi Retrieval Service đã lọc quyền và kiểm muộn.
    """
    so = canonical.field("so_ky_hieu")
    ngay = canonical.field("ngay_ban_hanh")
    boxes = [(elements[e].page, elements[e].bbox) for e in chunk.element_ids if e in elements and elements[e].bbox]
    return RetrievalRecord(
        content=chunk.text,
        score=score,
        title=canonical.title or chunk.doc_id,
        metadata=Citation(
            doc_id=chunk.doc_id,
            version=chunk.version,
            chunk_id=chunk.chunk_id,
            page_span=chunk.page_span,
            bboxes=boxes,
            section_path=chunk.section_path,
            so_ky_hieu=str(so.value) if so and so.value is not None else None,
            ngay_ban_hanh=str(ngay.value) if ngay and ngay.value is not None else None,
        ),
    )
