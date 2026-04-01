import logging

from rat_mvp.domain.dtos import ParsedDocument
from rat_mvp.infrastructure.semchunk_text_chunker import SemchunkTextChunker


def test_semchunk_text_chunker_generates_multiple_chunks() -> None:
    chunker = SemchunkTextChunker(chunk_size=40, overlap=10, logger=logging.getLogger("test"))
    parsed_document = ParsedDocument(
        document_id="doc-1",
        source_path="/tmp/mock.txt",
        text="Chunking is critical for retrieval quality. " * 10,
    )

    chunks = chunker.chunk(parsed_document=parsed_document)

    assert len(chunks) > 1
    assert chunks[0].chunk_id.startswith("doc-1:")
    assert all(chunk.content.strip() for chunk in chunks)

