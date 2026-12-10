"""Tầng 3 - Knowledge Graph: entity, mention, relation (Apache AGE hoặc bảng PostgreSQL).

Nguyên tắc:
- Mọi relation/mention có bằng chứng (chunk_id) -> dựng lại được, và cắt quyền được:
  người dùng chỉ thấy entity/cạnh nếu được xem ít nhất một bằng chứng của nó.
- Relation có thời gian hiệu lực (kiểu Graphiti): văn bản thay thế/sửa đổi/hết hiệu lực
  thì đóng valid_to, không xoá cạnh.
"""
from __future__ import annotations

from datetime import date
from enum import Enum

from pydantic import Field

from .common import Lineage, Status, Strict, nfc, stable_id


class EntityType(str, Enum):
    co_quan = "co_quan"          # cơ quan, đơn vị
    nguoi = "nguoi"
    van_ban = "van_ban"          # chính văn bản (nút neo nối graph với tầng Raw)
    dieu_khoan = "dieu_khoan"
    dia_danh = "dia_danh"
    su_viec = "su_viec"


class Entity(Strict):
    entity_id: str = Field(description="stable_id('ent', type, canonical_key)")
    type: EntityType
    canonical_name: str
    canonical_key: str = Field(description="Khoá chuẩn hoá để gộp (entity resolution), ví dụ mã cơ quan hoặc tên NFC viết thường.")
    aliases: list[str] = Field(default_factory=list, examples=[["UBND tỉnh", "Ủy ban nhân dân tỉnh"]])
    external_ref: str | None = Field(default=None, description="Mã ở danh mục chuẩn nếu có (mã cơ quan, doc_id).")
    status: Status = Status.active

    @staticmethod
    def make_key(name: str) -> str:
        return " ".join(nfc(name).lower().split())

    @staticmethod
    def make_id(type_: EntityType, canonical_key: str) -> str:
        return stable_id("ent", type_.value, canonical_key)


class Mention(Strict):
    """Entity xuất hiện ở đâu: nối graph về chunk/element."""
    mention_id: str
    entity_id: str
    chunk_id: str
    element_id: str | None = None
    span: tuple[int, int] | None = Field(default=None, description="Vị trí ký tự trong chunk.text.")
    surface: str = Field(description="Chuỗi gốc trong văn bản.")
    confidence: float = Field(ge=0, le=1)
    lineage: Lineage


class RelationMethod(str, Enum):
    deterministic = "deterministic"   # từ trường canonical / CSDL nguồn - làm trước
    llm = "llm"                       # LLM trích - để sau, tập giới hạn


class RelationType(str, Enum):
    ban_hanh = "ban_hanh"             # co_quan -> van_ban
    gui_den = "gui_den"               # van_ban -> co_quan
    can_cu = "can_cu"                 # van_ban -> van_ban
    thay_the = "thay_the"             # van_ban -> van_ban
    sua_doi = "sua_doi"
    giao_xu_ly = "giao_xu_ly"         # van_ban -> co_quan/nguoi
    ky = "ky"                         # nguoi -> van_ban
    de_cap = "de_cap"                 # van_ban -> entity bất kỳ


class Relation(Strict):
    relation_id: str = Field(description="stable_id('rel', src, type, dst)")
    src: str
    type: RelationType
    dst: str
    evidence_chunk_ids: list[str] = Field(min_length=1, description="Bắt buộc có bằng chứng.")
    method: RelationMethod
    confidence: float = Field(ge=0, le=1)
    valid_from: date | None = Field(default=None, description="Thời gian hiệu lực ngoài đời (valid time).")
    valid_to: date | None = None
    status: Status = Status.active
    lineage: Lineage

    @staticmethod
    def make_id(src: str, type_: RelationType, dst: str) -> str:
        return stable_id("rel", src, type_.value, dst)
