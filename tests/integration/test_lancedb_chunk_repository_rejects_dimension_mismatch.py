import logging
from pathlib import Path
from uuid import uuid4

import pytest

from rat_mvp.infrastructure.lancedb_chunk_repository import LanceDbChunkRepository


def test_lancedb_chunk_repository_rejects_dimension_mismatch() -> None:
    db_path = Path(f".tmp/lancedb_dim_mismatch_{uuid4().hex}")
    db_path.mkdir(parents=True, exist_ok=True)

    LanceDbChunkRepository(
        db_uri=str(db_path),
        table_name="chunks",
        embedding_dimension=4,
        logger=logging.getLogger("test"),
    )

    with pytest.raises(ValueError) as exc_info:
        LanceDbChunkRepository(
            db_uri=str(db_path),
            table_name="chunks",
            embedding_dimension=8,
            logger=logging.getLogger("test"),
        )

    assert "RAT_EMBEDDING_DIM" in str(exc_info.value)
    assert "table_dim=4" in str(exc_info.value)
    assert "configured_dim=8" in str(exc_info.value)

