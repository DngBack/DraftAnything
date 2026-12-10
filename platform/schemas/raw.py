"""Tầng 1 - Raw: file gốc, lần parse, element layout/OCR, bản ghi canonical, nhãn.

File gốc và DoclingDocument JSON nằm ở object store (MinIO); các object dưới đây nằm ở PostgreSQL.
"""
from __future__ import annotations

from datetime import date, datetime
from enum import Enum

from pydantic import Field

from .common import AccessControl, Status, Strict, stable_id


class SourceDocument(Strict):
    """Văn bản logic ở hệ thống nguồn (một văn bản có nhiều phiên bản)."""
    doc_id: str = Field(description="stable_id('doc', source_system, source_ref)")
    source_system: str = Field(examples=["qlvb"])
    source_ref: str = Field(description="Khoá của văn bản trong hệ thống nguồn.")
    doc_type: str | None = Field(default=None, examples=["cong_van_den"])

    @staticmethod
    def make_id(source_system: str, source_ref: str) -> str:
        return stable_id("doc", source_system, source_ref)


class DocumentVersion(Strict):
    """Một phiên bản file cụ thể. Khoá tự nhiên (doc_id, version); content_sha256 để dedup."""
    doc_id: str
    version: int = Field(ge=1)
    content_sha256: str
    mime_type: str
    file_uri: str = Field(description="Đường dẫn object store, đặt tên theo sha256, bất biến.")
    page_count: int | None = None
    access: AccessControl
    status: Status = Status.active
    ingested_at: datetime


class ParseRun(Strict):
    """Một lần parse một phiên bản. Đổi parser/config -> parse_id mới, phiên bản cũ vẫn giữ."""
    parse_id: str = Field(description="stable_id('parse', doc_id, version, parser, parser_version, config_hash)")
    doc_id: str
    version: int
    parser: str = Field(examples=["docling"])
    parser_version: str
    config_hash: str
    docling_uri: str = Field(description="DoclingDocument JSON đầy đủ trên object store.")
    pages_ocr: int = Field(ge=0, description="Số trang phải OCR (ảnh quét).")
    avg_ocr_conf: float | None = Field(default=None, ge=0, le=1)
    valid_diacritic_ratio: float | None = Field(default=None, ge=0, le=1, description="Tỷ lệ âm tiết tiếng Việt có dấu hợp lệ.")

    @staticmethod
    def make_id(doc_id: str, version: int, parser: str, parser_version: str, config_hash: str) -> str:
        return stable_id("parse", doc_id, version, parser, parser_version, config_hash)


class ElementType(str, Enum):
    title = "title"
    heading = "heading"
    paragraph = "paragraph"
    list_item = "list_item"
    table = "table"
    figure = "figure"
    caption = "caption"
    page_header = "page_header"
    page_footer = "page_footer"
    signature = "signature"
    stamp = "stamp"   # con dấu - đặc thù văn bản hành chính


class BBox(Strict):
    """Toạ độ trên trang, gốc trên-trái, đơn vị point."""
    x0: float
    y0: float
    x1: float
    y1: float


class Element(Strict):
    """Khối layout - đơn vị nhỏ nhất của tầng Raw. Chunk ở tầng 2 được ghép từ element."""
    element_id: str = Field(description="stable_id('el', parse_id, page, reading_order)")
    parse_id: str
    doc_id: str
    version: int
    type: ElementType
    page: int = Field(ge=1)
    bbox: BBox | None = None
    reading_order: int = Field(ge=0)
    parent_id: str | None = Field(default=None, description="Element cha (heading chứa đoạn này).")
    section_path: list[str] = Field(default_factory=list, description="Đường mục từ gốc, ví dụ ['Điều 2', 'Khoản 1'].")
    text: str
    ocr_conf: float | None = Field(default=None, ge=0, le=1, description="None nếu text lấy từ lớp text số, không OCR.")

    @staticmethod
    def make_id(parse_id: str, page: int, reading_order: int) -> str:
        return stable_id("el", parse_id, page, reading_order)


class CanonicalField(Strict):
    """Một trường trích xuất (KIE), luôn kèm bằng chứng và kết quả đối chiếu nguồn."""
    name: str = Field(examples=["so_ky_hieu", "ngay_ban_hanh", "co_quan_ban_hanh", "trich_yeu"])
    value: str | int | float | date | None
    source_element_ids: list[str] = Field(default_factory=list)
    confidence: float = Field(ge=0, le=1)
    extractor: str
    extractor_version: str
    validated_against_source: bool | None = Field(
        default=None, description="True khớp CSDL nguồn; False lệch -> hàng đợi rà soát, không đi tiếp; None chưa đối chiếu."
    )


class CanonicalRecord(Strict):
    """Bản ghi chuẩn của một phiên bản văn bản: metadata nghiệp vụ + quyền."""
    doc_id: str
    version: int
    parse_id: str
    title: str | None = None
    fields: list[CanonicalField]
    access: AccessControl
    status: Status = Status.active
    extra: dict[str, str | int | float | bool | None] = Field(
        default_factory=dict, description="Metadata riêng của ứng dụng; trường duy nhất được phép tự do."
    )

    def field(self, name: str) -> CanonicalField | None:
        return next((f for f in self.fields if f.name == name), None)


class LabelSource(str, Enum):
    source_system = "source_system"
    human = "human"
    model = "model"


class Label(Strict):
    """Nhãn gán cho văn bản (chủ đề, độ khẩn, loại...). Nhãn mật nằm ở AccessControl, không ở đây."""
    doc_id: str
    version: int
    label_type: str = Field(examples=["chu_de", "do_khan"])
    value: str
    source: LabelSource
    by: str | None = None
    confidence: float | None = Field(default=None, ge=0, le=1)
    at: datetime
