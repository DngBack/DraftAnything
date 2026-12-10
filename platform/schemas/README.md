# Lược đồ metadata 3 tầng (v0.1.0)

| File | Tầng | Object |
|---|---|---|
| `common.py` | chung | `stable_id`, `AccessControl` (nhãn mật + principals + acl_version), `Lineage`, `Status` |
| `raw.py` | 1 Raw | `SourceDocument`, `DocumentVersion`, `ParseRun`, `Element`, `CanonicalRecord`, `Label` |
| `semantic.py` | 2 Semantic | `Chunk`, `EmbeddingSet`, `IndexedChunk` |
| `graph.py` | 3 Graph | `Entity`, `Mention`, `Relation` (có `valid_from`/`valid_to`) |
| `contract.py` | ra ngoài | `RetrievalResponse` khớp External Knowledge API của Dify |

Chuỗi khoá: `doc_id → (doc_id, version) → parse_id → element_id → chunk_id → mention/relation`, tất cả là ID tất định.

Quy tắc: không trường lạ (`extra="forbid"`, trừ `CanonicalRecord.extra`); `classification` không có mặc định (fail closed);
`Relation` bắt buộc có `evidence_chunk_ids`; `AccessControl` chép xuống mọi tầng.

```bash
cd platform
python -m schemas.example            # -> schemas/examples/cong_van_den.json
python -m schemas.export_jsonschema  # -> schemas/jsonschema/*.json
```
