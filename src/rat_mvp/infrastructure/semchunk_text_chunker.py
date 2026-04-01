import logging

import semchunk

from rat_mvp.domain.dtos import ParsedDocument, TextChunk
from rat_mvp.domain.interfaces import TextChunker


def _character_token_counter(text: str) -> int:
    return len(text)


class SemchunkTextChunker(TextChunker):
    def __init__(self, chunk_size: int, overlap: int, logger: logging.Logger) -> None:
        if overlap >= chunk_size:
            raise ValueError(f"chunk_overlap must be smaller than chunk_size. got {overlap} >= {chunk_size}")
        self._chunk_size = chunk_size
        self._overlap = overlap
        self._logger = logger

    def chunk(self, parsed_document: ParsedDocument) -> list[TextChunk]:
        self._logger.info(
            "Start semchunk chunking document_id=%s chunk_size=%s overlap=%s",
            parsed_document.document_id,
            self._chunk_size,
            self._overlap,
        )
        raw_chunks = semchunk.chunk(
            text=parsed_document.text,
            chunk_size=self._chunk_size,
            token_counter=_character_token_counter,
            memoize=False,
            overlap=self._overlap,
        )
        chunks: list[TextChunk] = []
        for position, raw_chunk in enumerate(raw_chunks):
            chunk_text = raw_chunk.strip()
            if chunk_text == "":
                continue
            chunks.append(
                TextChunk(
                    chunk_id=f"{parsed_document.document_id}:{position}",
                    document_id=parsed_document.document_id,
                    source_path=parsed_document.source_path,
                    position=position,
                    content=chunk_text,
                )
            )
        self._logger.info("Semchunk completed document_id=%s chunks=%s", parsed_document.document_id, len(chunks))
        return chunks

