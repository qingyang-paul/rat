import logging
from pathlib import Path
from uuid import uuid4

from rat_mvp.domain.dtos import TextChunk
from rat_mvp.infrastructure.lancedb_chunk_repository import LanceDbChunkRepository


def test_lancedb_chunk_repository_roundtrip() -> None:
    db_path = Path(f".tmp/lancedb_test_{uuid4().hex}")
    db_path.mkdir(parents=True, exist_ok=True)

    repository = LanceDbChunkRepository(
        db_uri=str(db_path),
        table_name="chunks",
        embedding_dimension=4,
        logger=logging.getLogger("test"),
    )
    chunks = [
        TextChunk(
            chunk_id="doc:0",
            document_id="doc",
            source_path="/tmp/mock.md",
            position=0,
            content="hello world",
        )
    ]
    vectors = [[0.1, 0.2, 0.3, 0.4]]

    repository.add_chunks(chunks=chunks, vectors=vectors)
    retrieved = repository.search(query_vector=[0.1, 0.2, 0.3, 0.4], top_k=1)

    assert len(retrieved) == 1
    assert retrieved[0].chunk_id == "doc:0"
