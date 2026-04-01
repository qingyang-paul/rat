import logging
from pathlib import Path

from rat_mvp.domain.dtos import RetrievedChunk
from rat_mvp.domain.interfaces import (
    ChunkRepository,
    DocumentParser,
    EmbeddingProvider,
    LLMGateway,
    TextChunker,
)


class RagApplicationService:
    def __init__(
        self,
        document_parser: DocumentParser,
        text_chunker: TextChunker,
        embedding_provider: EmbeddingProvider,
        chunk_repository: ChunkRepository,
        llm_gateway: LLMGateway,
        logger: logging.Logger,
    ) -> None:
        self._document_parser = document_parser
        self._text_chunker = text_chunker
        self._embedding_provider = embedding_provider
        self._chunk_repository = chunk_repository
        self._llm_gateway = llm_gateway
        self._logger = logger

    def ingest_document(self, source_path: Path) -> int:
        self._logger.info("Start ingesting source=%s", source_path)
        parsed_document = self._document_parser.parse(source_path=source_path)
        chunks = self._text_chunker.chunk(parsed_document=parsed_document)
        if not chunks:
            raise ValueError(f"No chunks produced from source: {source_path}")

        chunk_texts = [chunk.content for chunk in chunks]
        vectors = self._embedding_provider.embed_texts(texts=chunk_texts)
        self._chunk_repository.add_chunks(chunks=chunks, vectors=vectors)
        self._logger.info(
            "Ingest completed source=%s document_id=%s chunks=%s",
            source_path,
            parsed_document.document_id,
            len(chunks),
        )
        return len(chunks)

    def answer_question(self, question: str, top_k: int) -> tuple[str, list[RetrievedChunk]]:
        self._logger.info("Start answering question with top_k=%s", top_k)
        query_vector = self._embedding_provider.embed_texts(texts=[question])[0]
        retrieved_chunks = self._chunk_repository.search(query_vector=query_vector, top_k=top_k)
        if not retrieved_chunks:
            raise ValueError("No contexts retrieved from vector store.")

        answer = self._llm_gateway.generate_answer(question=question, contexts=retrieved_chunks)
        self._logger.info("Answer generated with contexts=%s", len(retrieved_chunks))
        return answer, retrieved_chunks

