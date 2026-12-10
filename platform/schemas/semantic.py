"""Tầng 2 - Semantic: chunk (nguồn sự thật, PostgreSQL + snapshot Parquet) và tham chiếu vector.

Vector không nằm trong Chunk: nó nằm trong hybrid index (OpenSearch), khoá theo (chunk_id, model_version).
Đổi model embedding -> chỉ re-embed sang index mới, không parse/chunk lại.
"""
from __future__ import annotations

from pydantic import Field, model_validator

from .common import AccessControl, Lineage, Status, Strict, stable_id


class Chunk(Strict):
    chunk_id: str = Field(description="stable_id('ch', parse_id, chunker, chunker_version, ordinal)")
    doc_id: str
    version: int
    parse_id: str
    ordinal: int = Field(ge=0, description="Thứ tự chunk trong văn bản.")
    element_ids: list[str] = Field(min_length=1, description="Chunk ghép từ các element nào (phả hệ về tầng Raw).")
    parent_chunk_id: str | None = Field(default=None, description="Chunk cha (mô hình parent-child như Dify).")
    section_path: list[str] = Field(default_factory=list)
    page_span: tuple[int, int]
    text: str = Field(description="Văn bản NFC, dùng để hiển thị và đưa LLM.")
    text_vi_seg: str | None = Field(default=None, description="Đã tách từ tiếng Việt (an_toàn ...), dùng cho BM25.")
    context_header: str | None = Field(default=None, description="Tiền tố ngữ cảnh khi embed: số hiệu + trích yếu + mục.")
    token_count: int = Field(ge=0)
    access: AccessControl = Field(description="Kế thừa nguyên từ CanonicalRecord.")
    status: Status = Status.active
    lineage: Lineage

    @staticmethod
    def make_id(parse_id: str, chunker: str, chunker_version: str, ordinal: int) -> str:
        return stable_id("ch", parse_id, chunker, chunker_version, ordinal)

    @model_validator(mode="after")
    def _page_span_order(self) -> "Chunk":
        if self.page_span[0] > self.page_span[1]:
            raise ValueError("page_span phải tăng dần")
        return self


class EmbeddingSet(Strict):
    """Một bộ index theo một phiên bản model. Ứng dụng truy vấn qua alias, không qua tên index."""
    model: str = Field(examples=["BAAI/bge-m3"])
    model_version: str
    dense_dim: int
    has_sparse: bool
    index_name: str = Field(examples=["chunks__bge-m3__v1"])
    alias: str = Field(examples=["chunks"])


class IndexedChunk(Strict):
    """Bản ghi đẩy vào hybrid index: phép chiếu của Chunk, dựng lại được bất cứ lúc nào."""
    chunk_id: str
    doc_id: str
    version: int
    text_vi_seg: str
    dense: list[float] | None = None
    sparse: dict[str, float] | None = None
    principals: list[str]
    classification: str
    acl_version: int
    filters: dict[str, str | int | None] = Field(
        default_factory=dict, description="Vài trường canonical để lọc: ngay_ban_hanh, co_quan, loai_van_ban."
    )
