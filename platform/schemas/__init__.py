"""Lược đồ metadata 3 tầng của AI Agent Platform (tầng 2-3 trong kiến trúc 7 tầng)."""
from .common import SCHEMA_VERSION, AccessControl, Classification, Lineage, Status, stable_id
from .contract import Citation, RetrievalRecord, RetrievalResponse, to_record
from .graph import Entity, EntityType, Mention, Relation, RelationMethod, RelationType
from .raw import (
    BBox, CanonicalField, CanonicalRecord, DocumentVersion, Element, ElementType,
    Label, LabelSource, ParseRun, SourceDocument,
)
from .semantic import Chunk, EmbeddingSet, IndexedChunk

ALL_MODELS = [
    SourceDocument, DocumentVersion, ParseRun, Element, CanonicalRecord, Label,
    Chunk, EmbeddingSet, IndexedChunk,
    Entity, Mention, Relation,
    RetrievalResponse,
]
