import logging
from pathlib import Path

import lancedb
import pyarrow as pa

from rat_mvp.domain.dtos import RetrievedChunk, TextChunk
from rat_mvp.domain.interfaces import ChunkRepository


class LanceDbChunkRepository(ChunkRepository):
    def __init__(
        self,
        db_uri: str,
        table_name: str,
        embedding_dimension: int,
        logger: logging.Logger,
    ) -> None:
        self._logger = logger
        self._embedding_dimension = embedding_dimension
        self._db_uri = db_uri
        self._db = lancedb.connect(db_uri)
        self._table_name = table_name
        self._table = self._open_or_create_table(table_name=table_name)

    def _open_or_create_table(self, table_name: str):
        list_response = self._db.list_tables()
        table_names = list_response.tables
        if table_name in table_names:
            self._logger.info("Open existing LanceDB table=%s", table_name)
            table = self._db.open_table(table_name)
            self._validate_table_embedding_dimension(table_name=table_name, table=table)
            return table

        self._logger.info("Create LanceDB table=%s", table_name)
        schema = pa.schema(
            [
                pa.field("chunk_id", pa.string()),
                pa.field("document_id", pa.string()),
                pa.field("source_path", pa.string()),
                pa.field("position", pa.int64()),
                pa.field("content", pa.string()),
                pa.field("vector", pa.list_(pa.float32(), self._embedding_dimension)),
            ]
        )
        return self._db.create_table(name=table_name, schema=schema, mode="create")

    def _validate_table_embedding_dimension(self, table_name: str, table) -> None:
        vector_type = table.schema.field("vector").type
        table_dimension = getattr(vector_type, "list_size", None)
        if table_dimension is None:
            raise ValueError(
                f"LanceDB vector column type is invalid for table={table_name}. "
                f"column_type={vector_type}"
            )
        if int(table_dimension) != self._embedding_dimension:
            expected_table_path = Path(self._db_uri) / f"{self._table_name}.lance"
            raise ValueError(
                "LanceDB table embedding dimension mismatch. "
                f"table={table_name} table_dim={table_dimension} configured_dim={self._embedding_dimension}. "
                "Fix by either setting RAT_EMBEDDING_DIM to table_dim, or removing the old table and re-ingesting. "
                f"expected_table_path={expected_table_path}"
            )

    def add_chunks(self, chunks: list[TextChunk], vectors: list[list[float]]) -> None:
        if len(chunks) != len(vectors):
            raise ValueError(
                f"Chunks and vectors length mismatch. chunks={len(chunks)} vectors={len(vectors)}"
            )

        rows: list[dict[str, object]] = []
        for index, chunk in enumerate(chunks):
            vector = vectors[index]
            if len(vector) != self._embedding_dimension:
                raise ValueError(
                    f"Vector dimension mismatch chunk_id={chunk.chunk_id} "
                    f"expected={self._embedding_dimension} actual={len(vector)}. "
                    "Please check RAT_EMBEDDING_DIM and embedding model output dimension."
                )
            rows.append(
                {
                    "chunk_id": chunk.chunk_id,
                    "document_id": chunk.document_id,
                    "source_path": chunk.source_path,
                    "position": chunk.position,
                    "content": chunk.content,
                    "vector": vector,
                }
            )

        self._table.add(rows)
        self._logger.info("Chunks added to LanceDB rows=%s", len(rows))

    def search(self, query_vector: list[float], top_k: int) -> list[RetrievedChunk]:
        if len(query_vector) != self._embedding_dimension:
            raise ValueError(
                f"Query vector dimension mismatch expected={self._embedding_dimension} actual={len(query_vector)}"
            )
        results = self._table.search(query_vector).limit(top_k).to_list()
        retrieved: list[RetrievedChunk] = []
        for row in results:
            distance = float(row.get("_distance", 0.0))
            retrieved.append(
                RetrievedChunk(
                    chunk_id=str(row["chunk_id"]),
                    source_path=str(row["source_path"]),
                    position=int(row["position"]),
                    content=str(row["content"]),
                    score=1.0 / (1.0 + distance),
                )
            )
        self._logger.info("LanceDB search completed top_k=%s hits=%s", top_k, len(retrieved))
        return retrieved
