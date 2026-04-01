from pathlib import Path

import pytest

from rat_mvp.domain.exceptions import ConfigError
from rat_mvp.infrastructure.config import EnvironmentConfigLoader


def test_environment_config_loader_requires_all_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in [
        "RAT_LANCEDB_URI",
        "RAT_LANCEDB_TABLE",
        "RAT_EMBEDDING_DIM",
        "RAT_CHUNK_SIZE",
        "RAT_CHUNK_OVERLAP",
        "RAT_OPENAI_API_KEY",
        "RAT_OPENAI_BASE_URL",
        "RAT_OPENAI_CHAT_MODEL",
        "RAT_OPENAI_EMBEDDING_MODEL",
    ]:
        monkeypatch.delenv(key, raising=False)

    env_path = Path(".tmp/test_missing_config.env")
    env_path.parent.mkdir(parents=True, exist_ok=True)
    env_path.write_text("RAT_LANCEDB_URI=.tmp/lancedb\n", encoding="utf-8")

    loader = EnvironmentConfigLoader(dotenv_path=env_path)

    with pytest.raises(ConfigError) as exc_info:
        loader.load()

    assert "Missing required environment variable" in str(exc_info.value)
