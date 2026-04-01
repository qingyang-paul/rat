# RAT MVP (English)

## Background and Goal
RAT is a minimal RAG implementation to quickly ship:

1. Document parsing with `docling`
2. Semantic chunking with `semchunk`
3. Vector storage and retrieval with `lancedb`
4. OpenAI-compatible external LLM/Embedding integration

## Quick Start
### 1) Install dependencies
```bash
uv sync
```

### 2) Configure environment
Copy `.env.example` to `.env` and fill all required values:

```bash
cp .env.example .env
```

### 3) Ingest documents
```bash
uv run rat --env-file .env --log-level INFO ingest --file README.md
```

### 4) Ask questions
```bash
uv run rat --env-file .env --log-level INFO ask --question "What is this project for?" --top-k 3
```

## Required Environment Variables
All settings are mandatory and must be explicitly configured:

- `RAT_LANCEDB_URI`: LanceDB directory, e.g. `.tmp/lancedb`
- `RAT_LANCEDB_TABLE`: Table name, e.g. `chunks`
- `RAT_EMBEDDING_DIM`: Embedding dimension (must match your embedding model)
- `RAT_CHUNK_SIZE`: Chunk size (character-based token counter)
- `RAT_CHUNK_OVERLAP`: Chunk overlap
- `RAT_OPENAI_API_KEY`: API key for your provider
- `RAT_OPENAI_BASE_URL`: OpenAI-compatible base URL (example: `https://your-base-url/v1/`)
- `RAT_OPENAI_CHAT_MODEL`: Chat model ID
- `RAT_OPENAI_EMBEDDING_MODEL`: Embedding model ID

## Example OpenAI-Compatible API
```python
import openai
client = openai.OpenAI(api_key="<$API_KEY>", base_url="https://$BASE_URL/v1/")

response = client.chat.completions.create(
    model="$MODEL_ID",
    messages=[
        {"role": "user", "content": "Hello world"}
    ]
)
print(response)
```

## Docker Port Mapping
When adding Docker setup, bind ports to localhost (`127.0.0.1`) instead of public interfaces.

