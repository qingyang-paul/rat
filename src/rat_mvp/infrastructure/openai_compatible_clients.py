import logging

import openai

from rat_mvp.domain.dtos import RetrievedChunk
from rat_mvp.domain.interfaces import EmbeddingProvider, LLMGateway


class OpenAICompatibleEmbeddingProvider(EmbeddingProvider):
    def __init__(
        self,
        api_key: str,
        base_url: str,
        embedding_model_id: str,
        logger: logging.Logger,
    ) -> None:
        self._client = openai.OpenAI(api_key=api_key, base_url=base_url)
        self._embedding_model_id = embedding_model_id
        self._logger = logger

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        self._logger.info("Request embeddings for texts=%s", len(texts))
        response = self._client.embeddings.create(
            model=self._embedding_model_id,
            input=texts,
        )
        sorted_rows = sorted(response.data, key=lambda row: row.index)
        return [list(row.embedding) for row in sorted_rows]


class OpenAICompatibleLLMGateway(LLMGateway):
    def __init__(self, api_key: str, base_url: str, chat_model_id: str, logger: logging.Logger) -> None:
        self._client = openai.OpenAI(api_key=api_key, base_url=base_url)
        self._chat_model_id = chat_model_id
        self._logger = logger

    def generate_answer(self, question: str, contexts: list[RetrievedChunk]) -> str:
        self._logger.info("Call chat completion with contexts=%s", len(contexts))
        context_lines = [
            f"[{index}] source={chunk.source_path} position={chunk.position}\n{chunk.content}"
            for index, chunk in enumerate(contexts, start=1)
        ]
        context_block = "\n\n".join(context_lines)
        user_prompt = (
            "Answer the question based on contexts. If context is insufficient, say it directly.\n\n"
            f"Question:\n{question}\n\n"
            f"Contexts:\n{context_block}"
        )
        response = self._client.chat.completions.create(
            model=self._chat_model_id,
            messages=[
                {"role": "system", "content": "You are a precise RAG assistant."},
                {"role": "user", "content": user_prompt},
            ],
        )
        message_content = response.choices[0].message.content
        if message_content is None or message_content.strip() == "":
            raise ValueError("Empty response from chat completion API.")
        return message_content

