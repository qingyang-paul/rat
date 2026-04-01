import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

from rat_mvp.domain.exceptions import ConfigError


@dataclass(frozen=True)
class VectorStoreConfig:
    uri: str
    table_name: str
    embedding_dimension: int


@dataclass(frozen=True)
class ChunkingConfig:
    chunk_size: int
    chunk_overlap: int


@dataclass(frozen=True)
class ModelConfig:
    api_key: str
    base_url: str
    chat_model_id: str
    embedding_model_id: str


@dataclass(frozen=True)
class AppConfig:
    vector_store: VectorStoreConfig
    chunking: ChunkingConfig
    model: ModelConfig


class EnvironmentConfigLoader:
    def __init__(self, dotenv_path: Path) -> None:
        self._dotenv_path = dotenv_path

    def load(self) -> AppConfig:
        if not self._dotenv_path.exists():
            raise ConfigError(f"Environment file not found: {self._dotenv_path}")

        load_dotenv(dotenv_path=self._dotenv_path, override=False)
        vector_store = VectorStoreConfig(
            uri=self._require_str(key="RAT_LANCEDB_URI"),
            table_name=self._require_str(key="RAT_LANCEDB_TABLE"),
            embedding_dimension=self._require_int(key="RAT_EMBEDDING_DIM"),
        )
        chunking = ChunkingConfig(
            chunk_size=self._require_int(key="RAT_CHUNK_SIZE"),
            chunk_overlap=self._require_int(key="RAT_CHUNK_OVERLAP"),
        )
        model = ModelConfig(
            api_key=self._require_str(key="RAT_OPENAI_API_KEY"),
            base_url=self._require_str(key="RAT_OPENAI_BASE_URL"),
            chat_model_id=self._require_str(key="RAT_OPENAI_CHAT_MODEL"),
            embedding_model_id=self._require_str(key="RAT_OPENAI_EMBEDDING_MODEL"),
        )
        return AppConfig(vector_store=vector_store, chunking=chunking, model=model)

    @staticmethod
    def _require_str(key: str) -> str:
        value = os.getenv(key)
        if value is None or value.strip() == "":
            raise ConfigError(f"Missing required environment variable: {key}")
        return value

    @staticmethod
    def _require_int(key: str) -> int:
        raw_value = EnvironmentConfigLoader._require_str(key=key)
        try:
            value = int(raw_value)
        except ValueError as exc:
            raise ConfigError(f"Environment variable {key} must be int, got {raw_value}") from exc
        if value <= 0:
            raise ConfigError(f"Environment variable {key} must be positive, got {value}")
        return value

