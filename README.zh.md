# RAT MVP（中文）

## 背景与目标
RAT 是一个最小可用的 RAG 工程实现，目标是让你可以快速完成：

1. 文档解析（`docling`）
2. 语义切块（`semchunk`）
3. 向量存储与检索（`lancedb`）
4. 对接 OpenAI 兼容第三方平台（预留 LLM/Embedding 接口）

## 快速开始
### 1) 安装依赖
```bash
uv sync
```

### 2) 配置环境变量
复制 `.env.example` 为 `.env`，并填写真实值：

```bash
cp .env.example .env
```

### 3) 文档入库
```bash
uv run rat --env-file .env --log-level INFO ingest --file README.md
```

### 4) 提问
```bash
uv run rat --env-file .env --log-level INFO ask --question "这个项目做什么？" --top-k 3
```

## 环境变量说明
所有配置都必须显式提供，不设置默认值：

- `RAT_LANCEDB_URI`: LanceDB 数据目录，例如 `.tmp/lancedb`
- `RAT_LANCEDB_TABLE`: 表名，例如 `chunks`
- `RAT_EMBEDDING_DIM`: 向量维度，需与 embedding 模型一致
- `RAT_CHUNK_SIZE`: 切块大小（按字符 token 计数）
- `RAT_CHUNK_OVERLAP`: 切块重叠
- `RAT_OPENAI_API_KEY`: 第三方平台 API Key
- `RAT_OPENAI_BASE_URL`: 第三方平台 OpenAI 兼容地址（示例：`https://your-base-url/v1/`）
- `RAT_OPENAI_CHAT_MODEL`: 对话模型 ID
- `RAT_OPENAI_EMBEDDING_MODEL`: Embedding 模型 ID

## 示例第三方接口（与你提供的一致）
```python
import openai
client = openai.OpenAI(api_key="<$API_KEY>", base_url="https://$BASE_URL/v1/")

response = client.chat.completions.create(
    model="$模型ID",
    messages=[
        {"role": "user", "content": "Hello world"}
    ]
)
print(response)
```

## Docker 端口建议
如果你要补 docker-compose，请使用 `127.0.0.1:PORT:PORT` 做端口映射，避免暴露到公网。

