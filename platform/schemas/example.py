"""Ví dụ: một công văn đến đi qua cả 3 tầng rồi ra hợp đồng cho Dify.

Chạy từ thư mục platform/:  python -m schemas.example
Kết quả ghi vào schemas/examples/cong_van_den.json
"""
from __future__ import annotations

import json
from datetime import date, datetime, timezone
from pathlib import Path

from . import (
    AccessControl, BBox, CanonicalField, CanonicalRecord, Chunk, Classification, DocumentVersion,
    Element, ElementType, Entity, EntityType, IndexedChunk, Lineage, Mention, ParseRun, Relation,
    RelationMethod, RelationType, RetrievalResponse, SourceDocument, stable_id, to_record,
)
from .common import nfc, sha256_bytes

NOW = datetime(2026, 11, 30, 9, 0, tzinfo=timezone.utc)

# ---- Tầng 1: nguồn ---------------------------------------------------------------
file_bytes = b"%PDF-1.7 ... (cong van 1234/UBND-VP) ..."
sha = sha256_bytes(file_bytes)
doc = SourceDocument(doc_id=SourceDocument.make_id("qlvb", "VBD-2026-001234"),
                     source_system="qlvb", source_ref="VBD-2026-001234", doc_type="cong_van_den")
access = AccessControl(classification=Classification.internal,
                       principals=["unit:van_phong", "role:lanh_dao", "u:nguyenvana"], acl_version=3)
ver = DocumentVersion(doc_id=doc.doc_id, version=1, content_sha256=sha, mime_type="application/pdf",
                      file_uri=f"s3://raw/{sha}.pdf", page_count=2, access=access, ingested_at=NOW)

# ---- Tầng 1: parse + element ------------------------------------------------------
pid = ParseRun.make_id(doc.doc_id, 1, "docling", "2.60.0", "cfg-a1")
parse = ParseRun(parse_id=pid, doc_id=doc.doc_id, version=1, parser="docling", parser_version="2.60.0",
                 config_hash="cfg-a1", docling_uri=f"s3://parse/{doc.doc_id}/1/{pid}.json",
                 pages_ocr=2, avg_ocr_conf=0.93, valid_diacritic_ratio=0.991)

def el(order, type_, page, text, box, parent=None, path=()):
    return Element(element_id=Element.make_id(pid, page, order), parse_id=pid, doc_id=doc.doc_id, version=1,
                   type=type_, page=page, bbox=BBox(x0=box[0], y0=box[1], x1=box[2], y1=box[3]),
                   reading_order=order, parent_id=parent, section_path=list(path), text=nfc(text), ocr_conf=0.94)

e_so = el(0, ElementType.paragraph, 1, "Số: 1234/UBND-VP", (60, 80, 220, 96))
e_ty = el(1, ElementType.title, 1, "V/v triển khai kế hoạch chuyển đổi số năm 2027", (60, 110, 400, 128))
e_d1 = el(2, ElementType.heading, 1, "1. Nhiệm vụ trọng tâm", (60, 160, 300, 176), parent=e_ty.element_id)
e_p1 = el(3, ElementType.paragraph, 1,
          "Sở Thông tin và Truyền thông chủ trì, phối hợp các sở, ngành triển khai nền tảng AI dùng chung, "
          "hoàn thành trước ngày 30/6/2027.", (60, 180, 540, 230), parent=e_d1.element_id, path=["1. Nhiệm vụ trọng tâm"])
e_p2 = el(4, ElementType.paragraph, 2,
          "Căn cứ Quyết định số 2847/QĐ-BKHCN, các đơn vị bảo đảm dữ liệu không rời khỏi hạ tầng nội bộ.",
          (60, 80, 540, 120), parent=e_d1.element_id, path=["1. Nhiệm vụ trọng tâm"])
elements = {e.element_id: e for e in (e_so, e_ty, e_d1, e_p1, e_p2)}

canon = CanonicalRecord(
    doc_id=doc.doc_id, version=1, parse_id=pid, title=e_ty.text, access=access,
    fields=[
        CanonicalField(name="so_ky_hieu", value="1234/UBND-VP", source_element_ids=[e_so.element_id],
                       confidence=0.98, extractor="kie-qwen-small", extractor_version="0.3", validated_against_source=True),
        CanonicalField(name="ngay_ban_hanh", value=date(2026, 11, 25), source_element_ids=[],
                       confidence=1.0, extractor="source_db", extractor_version="-", validated_against_source=True),
        CanonicalField(name="co_quan_ban_hanh", value="UBND tỉnh", source_element_ids=[e_so.element_id],
                       confidence=0.9, extractor="kie-qwen-small", extractor_version="0.3", validated_against_source=True),
        CanonicalField(name="trich_yeu", value=e_ty.text, source_element_ids=[e_ty.element_id],
                       confidence=0.97, extractor="kie-qwen-small", extractor_version="0.3", validated_against_source=None),
    ],
)

# ---- Tầng 2: chunk ------------------------------------------------------------------
def lineage(producer, pv):
    return Lineage(doc_id=doc.doc_id, version=1, content_sha256=sha, producer=producer,
                   producer_version=pv, run_id="run-2026-11-30-001", created_at=NOW)

ch_text = nfc(e_p1.text + "\n" + e_p2.text)
chunk = Chunk(
    chunk_id=Chunk.make_id(pid, "structural", "1.0", 0), doc_id=doc.doc_id, version=1, parse_id=pid, ordinal=0,
    element_ids=[e_p1.element_id, e_p2.element_id], section_path=["1. Nhiệm vụ trọng tâm"], page_span=(1, 2),
    text=ch_text,
    text_vi_seg="Sở Thông_tin và Truyền_thông chủ_trì , phối_hợp các sở , ngành triển_khai nền_tảng AI dùng_chung ...",
    context_header=f"1234/UBND-VP | {e_ty.text} | 1. Nhiệm vụ trọng tâm",
    token_count=58, access=access, lineage=lineage("chunker-structural", "1.0"),
)
indexed = IndexedChunk(
    chunk_id=chunk.chunk_id, doc_id=doc.doc_id, version=1, text_vi_seg=chunk.text_vi_seg or "",
    dense=[0.012, -0.044, 0.087], sparse={"chuyển_đổi_số": 0.41, "nền_tảng": 0.33},  # rút gọn cho ví dụ
    principals=access.principals, classification=access.classification.value, acl_version=access.acl_version,
    filters={"ngay_ban_hanh": "2026-11-25", "co_quan": "UBND tỉnh", "loai_van_ban": "cong_van_den"},
)

# ---- Tầng 3: graph ----------------------------------------------------------------
def entity(t, name, ref=None, aliases=()):
    k = ref or Entity.make_key(name)
    return Entity(entity_id=Entity.make_id(t, k), type=t, canonical_name=name, canonical_key=k,
                  aliases=list(aliases), external_ref=ref)

n_doc = entity(EntityType.van_ban, "Công văn 1234/UBND-VP", ref=doc.doc_id)
n_ubnd = entity(EntityType.co_quan, "Ủy ban nhân dân tỉnh", aliases=["UBND tỉnh"])
n_stt = entity(EntityType.co_quan, "Sở Thông tin và Truyền thông", aliases=["Sở TT&TT"])
n_qd = entity(EntityType.van_ban, "Quyết định 2847/QĐ-BKHCN")

mention = Mention(mention_id=stable_id("men", n_stt.entity_id, chunk.chunk_id, 0), entity_id=n_stt.entity_id,
                  chunk_id=chunk.chunk_id, element_id=e_p1.element_id, span=(0, 28),
                  surface="Sở Thông tin và Truyền thông", confidence=0.95, lineage=lineage("ner-vi", "0.2"))

def rel(src, t, dst, method, conf, valid_from=None):
    return Relation(relation_id=Relation.make_id(src.entity_id, t, dst.entity_id), src=src.entity_id, type=t,
                    dst=dst.entity_id, evidence_chunk_ids=[chunk.chunk_id], method=method, confidence=conf,
                    valid_from=valid_from, lineage=lineage("graph-builder", "0.1"))

relations = [
    rel(n_ubnd, RelationType.ban_hanh, n_doc, RelationMethod.deterministic, 1.0, date(2026, 11, 25)),
    rel(n_doc, RelationType.giao_xu_ly, n_stt, RelationMethod.llm, 0.88),
    rel(n_doc, RelationType.can_cu, n_qd, RelationMethod.deterministic, 0.97),
]

# ---- Hợp đồng ra: cho Dify External Knowledge / MCP ------------------------------
response = RetrievalResponse(records=[to_record(chunk, 0.83, canon, elements)])

if __name__ == "__main__":
    out = {
        "tang_1_raw": {
            "source_document": doc.model_dump(mode="json"),
            "document_version": ver.model_dump(mode="json"),
            "parse_run": parse.model_dump(mode="json"),
            "elements": [e.model_dump(mode="json") for e in elements.values()],
            "canonical_record": canon.model_dump(mode="json"),
        },
        "tang_2_semantic": {"chunk": chunk.model_dump(mode="json"), "indexed_chunk": indexed.model_dump(mode="json")},
        "tang_3_graph": {
            "entities": [e.model_dump(mode="json") for e in (n_doc, n_ubnd, n_stt, n_qd)],
            "mentions": [mention.model_dump(mode="json")],
            "relations": [r.model_dump(mode="json") for r in relations],
        },
        "hop_dong_ra_dify": response.model_dump(mode="json"),
    }
    path = Path(__file__).parent / "examples" / "cong_van_den.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"OK -> {path}")
