"""Xuất JSON Schema cho mọi model (để nhóm dùng ngôn ngữ khác hoặc validate ở biên).

Chạy từ thư mục platform/:  python -m schemas.export_jsonschema
"""
import json
from pathlib import Path

from . import ALL_MODELS, SCHEMA_VERSION

out = Path(__file__).parent / "jsonschema"
out.mkdir(exist_ok=True)
for m in ALL_MODELS:
    s = m.model_json_schema()
    s["$id"] = f"urn:aiplatform:schema:{m.__name__}:{SCHEMA_VERSION}"
    (out / f"{m.__name__}.json").write_text(json.dumps(s, ensure_ascii=False, indent=2), encoding="utf-8")
print(f"OK -> {out} ({len(ALL_MODELS)} schema, v{SCHEMA_VERSION})")
