import hashlib
import logging
from pathlib import Path

from docling.document_converter import DocumentConverter

from rat_mvp.domain.dtos import ParsedDocument
from rat_mvp.domain.interfaces import DocumentParser


class DoclingDocumentParser(DocumentParser):
    def __init__(self, converter: DocumentConverter, logger: logging.Logger) -> None:
        self._converter = converter
        self._logger = logger

    def parse(self, source_path: Path) -> ParsedDocument:
        if not source_path.exists():
            raise FileNotFoundError(f"Source file not found: {source_path}")

        self._logger.info("Docling convert start source=%s", source_path)
        conversion_result = self._converter.convert(source=source_path)
        content = conversion_result.document.export_to_markdown().strip()
        if not content:
            content = conversion_result.document.export_to_text().strip()
        if not content:
            raise ValueError(f"Empty content extracted from source: {source_path}")

        digest_source = f"{source_path.resolve()}::{content}".encode("utf-8")
        document_id = hashlib.sha1(digest_source).hexdigest()
        self._logger.info("Docling convert completed source=%s document_id=%s", source_path, document_id)
        return ParsedDocument(
            document_id=document_id,
            source_path=str(source_path.resolve()),
            text=content,
        )

