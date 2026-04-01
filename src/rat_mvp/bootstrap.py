import logging
from pathlib import Path

from docling.document_converter import DocumentConverter

from rat_mvp.application.rag_service import RagApplicationService
from rat_mvp.infrastructure.config import EnvironmentConfigLoader
from rat_mvp.infrastructure.docling_document_parser import DoclingDocumentParser
from rat_mvp.infrastructure.lancedb_chunk_repository import LanceDbChunkRepository
from rat_mvp.infrastructure.openai_compatible_clients import (
    OpenAICompatibleEmbeddingProvider,
    OpenAICompatibleLLMGateway,
)
from rat_mvp.infrastructure.semchunk_text_chunker import SemchunkTextChunker


def configure_logging(level: str) -> logging.Logger:
    logging.basicConfig(
        level=getattr(logging, level.upper()),
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )
    return logging.getLogger("rat_mvp")


def build_rag_service(dotenv_path: Path, logger: logging.Logger) -> RagApplicationService:
    config_loader = EnvironmentConfigLoader(dotenv_path=dotenv_path)
    app_config = config_loader.load()

    parser = DoclingDocumentParser(converter=DocumentConverter(), logger=logger)
    chunker = SemchunkTextChunker(
        chunk_size=app_config.chunking.chunk_size,
        overlap=app_config.chunking.chunk_overlap,
        logger=logger,
    )
    embedding_provider = OpenAICompatibleEmbeddingProvider(
        api_key=app_config.model.api_key,
        base_url=app_config.model.base_url,
        embedding_model_id=app_config.model.embedding_model_id,
        logger=logger,
    )
    repository = LanceDbChunkRepository(
        db_uri=app_config.vector_store.uri,
        table_name=app_config.vector_store.table_name,
        embedding_dimension=app_config.vector_store.embedding_dimension,
        logger=logger,
    )
    llm_gateway = OpenAICompatibleLLMGateway(
        api_key=app_config.model.api_key,
        base_url=app_config.model.base_url,
        chat_model_id=app_config.model.chat_model_id,
        logger=logger,
    )
    return RagApplicationService(
        document_parser=parser,
        text_chunker=chunker,
        embedding_provider=embedding_provider,
        chunk_repository=repository,
        llm_gateway=llm_gateway,
        logger=logger,
    )

