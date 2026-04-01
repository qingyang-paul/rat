# RAT MVP Architecture

## Layered Design (DDD style)
- Domain (`src/rat_mvp/domain`)
- Owns DTOs (`ParsedDocument`, `TextChunk`, `RetrievedChunk`) and protocol interfaces.
- No external SDK dependency in this layer.
- Application (`src/rat_mvp/application`)
- `RagApplicationService` orchestrates ingest/query workflows.
- Only depends on domain interfaces.
- Infrastructure (`src/rat_mvp/infrastructure`)
- Implements concrete adapters for:
- `docling` parser
- `semchunk` chunker
- `lancedb` repository
- OpenAI-compatible LLM/Embedding clients
- Bootstrap/CLI (`src/rat_mvp/bootstrap.py`, `src/rat_mvp/cli.py`)
- Wires environment config and adapters.

## Data Flow
### Ingest
1. `DoclingDocumentParser` converts a source file into unified markdown/text.
2. `SemchunkTextChunker` splits parsed text into semantic chunks.
3. `OpenAICompatibleEmbeddingProvider` generates vectors for chunks.
4. `LanceDbChunkRepository` persists chunk text + vectors.

### Ask
1. Embed user question into query vector.
2. Retrieve top-K nearest chunks from LanceDB.
3. Build grounded context prompt.
4. Call `OpenAICompatibleLLMGateway` to generate final answer.

## Configuration
All runtime configs are loaded from `.env` by `EnvironmentConfigLoader`.
Missing or malformed configs fail fast with explicit errors.

