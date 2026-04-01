from pathlib import Path
from typing import Protocol

from rat_mvp.domain.dtos import ParsedDocument, RetrievedChunk, TextChunk


class DocumentParser(Protocol):
    def parse(self, source_path: Path) -> ParsedDocument:
        ...


class TextChunker(Protocol):
    def chunk(self, parsed_document: ParsedDocument) -> list[TextChunk]:
        ...


class EmbeddingProvider(Protocol):
    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        ...


class ChunkRepository(Protocol):
    def add_chunks(self, chunks: list[TextChunk], vectors: list[list[float]]) -> None:
        ...

    def search(self, query_vector: list[float], top_k: int) -> list[RetrievedChunk]:
        ...


class LLMGateway(Protocol):
    def generate_answer(self, question: str, contexts: list[RetrievedChunk]) -> str:
        ...

