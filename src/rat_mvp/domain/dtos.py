from dataclasses import dataclass


@dataclass(frozen=True)
class ParsedDocument:
    document_id: str
    source_path: str
    text: str


@dataclass(frozen=True)
class TextChunk:
    chunk_id: str
    document_id: str
    source_path: str
    position: int
    content: str


@dataclass(frozen=True)
class RetrievedChunk:
    chunk_id: str
    source_path: str
    position: int
    content: str
    score: float

