"""Kiểu dùng chung cho cả 3 tầng: ID tất định, phân loại, ACL, phả hệ."""
from __future__ import annotations

import hashlib
import unicodedata
from datetime import datetime
from enum import Enum

from pydantic import BaseModel, ConfigDict, Field

SCHEMA_VERSION = "0.1.0"


def stable_id(prefix: str, *parts: object) -> str:
    """ID tất định: cùng khoá cha -> cùng ID. Chạy lại pipeline thì upsert đè, không đẻ bản trùng.

    Khác Dify (chunk id = uuid4 ngẫu nhiên).
    """
    raw = "\x1f".join(str(p) for p in parts)
    return f"{prefix}_{hashlib.sha256(raw.encode('utf-8')).hexdigest()[:24]}"


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def nfc(text: str) -> str:
    """Chuẩn hoá Unicode NFC cho tiếng Việt (dấu dựng sẵn) trước khi hash/index."""
    return unicodedata.normalize("NFC", text)


class Strict(BaseModel):
    """Lớp gốc: cấm trường lạ, để lược đồ thực sự là hợp đồng."""
    model_config = ConfigDict(extra="forbid", frozen=False, str_strip_whitespace=True)


class Classification(str, Enum):
    """Nhãn phân loại. Không có giá trị mặc định: thiếu nhãn là lỗi (fail closed)."""
    public = "public"            # công khai
    internal = "internal"        # nội bộ
    restricted = "restricted"    # hạn chế
    forbidden = "forbidden"      # bị cấm nạp (ví dụ tài liệu mật) - Classification Gate chặn


class AccessControl(Strict):
    """Phép chiếu quyền, chép xuống MỌI object ở mọi tầng. Làn quyền chỉ sửa khối này."""
    classification: Classification
    principals: list[str] = Field(
        description="Chủ thể được xem, có không gian tên: u:<id>, unit:<id>, role:<id>. Rỗng = không ai xem được.",
        examples=[["unit:vp", "role:lanh_dao"]],
    )
    acl_version: int = Field(ge=0, description="Tăng dần theo nguồn; dùng phát hiện bản quyền cũ.")


class Lineage(Strict):
    """Phả hệ: object này được sinh từ đâu, bằng công cụ phiên bản nào."""
    doc_id: str
    version: int = Field(ge=1)
    content_sha256: str
    producer: str = Field(description="Công cụ sinh ra object, ví dụ docling, chunker-structural, bge-m3.")
    producer_version: str
    run_id: str | None = Field(default=None, description="ID lần chạy pipeline (OpenLineage run).")
    created_at: datetime


class Status(str, Enum):
    active = "active"
    tombstoned = "tombstoned"   # thu hồi/xoá: lan xuống mọi tầng dẫn xuất
