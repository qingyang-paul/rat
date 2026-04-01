import logging
from pathlib import Path

from rat_mvp.application.rag_service import RagApplicationService
from rat_mvp.domain.dtos import ParsedDocument, TextChunk


class FakeDocumentParser:
    def parse(self, source_path: Path) -> ParsedDocument:
        return ParsedDocument(document_id="doc-1", source_path=str(source_path), text="content")


class FakeTextChunker:
    def chunk(self, parsed_document: ParsedDocument) -> list[TextChunk]:
        return [
            TextChunk(
                chunk_id="doc-1:0",
                document_id=parsed_document.document_id,
                source_path=parsed_document.source_path,
                position=0,
                content=parsed_document.text,
            )
        ]


class FakeEmbeddingProvider:
    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return [[0.1, 0.2, 0.3]]


class FakeChunkRepository:
    def __init__(self) -> None:
        self.saved_chunks: list[TextChunk] = []
        self.saved_vectors: list[list[float]] = []

    def add_chunks(self, chunks: list[TextChunk], vectors: list[list[float]]) -> None:
        self.saved_chunks = chunks
        self.saved_vectors = vectors

    def search(self, query_vector: list[float], top_k: int):
        return []


class FakeLLMGateway:
    def generate_answer(self, question: str, contexts):
        return "unused"


def test_rag_application_service_ingest_flow_saves_chunks_with_vectors() -> None:
    repository = FakeChunkRepository()
    service = RagApplicationService(
        document_parser=FakeDocumentParser(),
        text_chunker=FakeTextChunker(),
        embedding_provider=FakeEmbeddingProvider(),
        chunk_repository=repository,
        llm_gateway=FakeLLMGateway(),
        logger=logging.getLogger("test"),
    )

    chunk_count = service.ingest_document(source_path=Path("/tmp/mock.md"))

    assert chunk_count == 1
    assert len(repository.saved_chunks) == 1
    assert repository.saved_vectors == [[0.1, 0.2, 0.3]]

