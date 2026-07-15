# Multi-Modal Research RAG Assistant

基于 LangChain + LangGraph 的多模态研究论文 RAG 智能助手。支持搜索论文、本地存储、向量检索、多模态（文本+图表）问答。

## 功能概览

- **论文搜索与摄入**：通过 Arxiv API 搜索论文，一键下载 PDF 并自动解析入库
- **多模态向量检索**：文本（1536-d）+ 图像（512-d CLIP）双通道 Embedding，ChromaDB 持久化
- **RAG 问答**：LangGraph 编排的检索增强生成管线，支持多 LLM 切换
- **论文库管理**：浏览、筛选、管理已摄入论文，查看提取的图表
- **多轮对话**：会话持久化到 SQLite，支持对话历史上下文

## 技术架构

```
搜索论文(Arxiv) → 下载PDF → 解析(文字+图表)
                              ↓
文本 → text-embedding-3-small → ChromaDB text_collection
图表 → CLIP ViT-B/32          → ChromaDB image_collection
                              ↓
用户提问 → classify → retrieve → build_context → LLM生成 → 带引用回答
```

## 项目结构

```
Multi-Modal Research RAG Assistant/
├── main.py                          # CLI 入口
├── requirements.txt                 # Python 依赖
├── .env.example                     # 环境变量模板
│
├── src/
│   ├── config/                      # 配置管理
│   │   ├── settings.py              # Pydantic BaseSettings
│   │   └── llm_registry.py          # LLM Provider 注册表
│   │
│   ├── database/                    # 数据持久层
│   │   ├── models.py                # ORM: Paper, Chunk, ImageRecord, Conversation, Message
│   │   ├── connection.py            # SQLAlchemy 引擎
│   │   └── repository.py            # CRUD 函数
│   │
│   ├── ingestion/                   # 论文摄入管线
│   │   ├── arxiv_client.py          # Arxiv API 搜索 + PDF 下载
│   │   ├── semantic_scholar.py      # Semantic Scholar 元数据补充
│   │   ├── pdf_parser.py            # PDF 文本 + 图表提取 (PyMuPDF)
│   │   └── chunker.py               # 文本分段 (RecursiveCharacterTextSplitter)
│   │
│   ├── embeddings/                  # 向量化
│   │   ├── text_embedder.py         # text-embedding-3-small
│   │   ├── image_embedder.py        # CLIP ViT-B/32
│   │   └── embed_pipeline.py        # 编排: chunk → embed → store
│   │
│   ├── retrieval/                   # 检索层
│   │   ├── vector_store.py          # ChromaDB 双集合管理
│   │   ├── searcher.py              # 多模态检索
│   │   └── reranker.py              # Cross-encoder 重排序
│   │
│   ├── generation/                  # LLM 层
│   │   ├── llm_factory.py           # 多 Provider 工厂
│   │   └── prompts.py               # RAG Prompt 模板
│   │
│   ├── graph/                       # LangGraph 管线
│   │   ├── state.py                 # RAGState 定义
│   │   ├── nodes.py                 # 图节点函数
│   │   └── builder.py               # StateGraph 构建
│   │
│   └── ui/                          # Streamlit 界面
│       ├── app.py                   # 入口 + 导航
│       ├── pages/
│       │   ├── search_ingest.py     # 搜索与摄入
│       │   ├── library.py           # 论文库管理
│       │   └── chat.py              # RAG 对话
│       └── components/
│           ├── paper_card.py        # 论文卡片
│           ├── chat_renderer.py     # 消息渲染
│           └── settings_panel.py    # LLM 设置面板
│
├── data/                            # 向量数据库
│   ├── chroma_text/                 # 文本向量持久化
│   └── chroma_images/               # 图像向量持久化
│
├── storage/                         # 文件存储
│   ├── papers/                      # 下载的 PDF
│   └── images/                      # 提取的图表
│
└── tests/                           # 测试
```

## 快速开始

### 1. 环境要求

- Python 3.11+
- Windows / macOS / Linux
- 至少一个 LLM API Key（OpenAI / Anthropic / DeepSeek）
- 多模态功能需要 PyTorch ~2GB（可选）

### 2. 安装

```bash
# 克隆项目后进入目录
cd "Multi-Modal Research RAG Assistant"

# 创建虚拟环境 (推荐)
python -m venv .venv
source .venv/bin/activate   # Linux/macOS
# 或
.venv\Scripts\activate       # Windows

# 安装依赖
pip install -r requirements.txt
```

### 3. 配置

```bash
# 复制环境变量模板
cp .env.example .env

# 编辑 .env，填入至少一个 API Key
# 支持三种 LLM Provider，按需填写：

OPENAI_API_KEY=sk-...           # OpenAI (推荐，Embeding 必须)
ANTHROPIC_API_KEY=sk-ant-...    # Claude (可选)
DEEPSEEK_API_KEY=sk-...         # DeepSeek (可选)
```

> **注意**：文本 Embedding 使用 OpenAI 的 `text-embedding-3-small`，因此 **必须配置 OPENAI_API_KEY**。如果只用 DeepSeek 做生成，Embedding 仍需要 OpenAI Key。

> 本地模型权重、向量索引、已下载论文、提取图片和 SQLite 数据不会提交到 GitHub。安装依赖后运行 `python main.py init`，再摄入论文即可重建运行数据；使用本地嵌入模型时，请在 `.env` 中配置本地模型路径。

### 4. 初始化

```bash
# 初始化数据库（自动创建 SQLite 表）
python main.py init
```

### 5. 启动

```bash
# 方式一：通过 main.py 启动
python main.py ui

# 方式二：直接启动 Streamlit
streamlit run src/ui/app.py
```

浏览器打开 `http://localhost:8501` 即可使用。

## 使用指南

### 界面一：Search & Ingest（论文搜索与摄入）

1. 在搜索框输入关键词，如 `attention mechanism`、`RAG retrieval augmented generation`、`CLIP multimodal`
2. 调整 `Max results` 控制返回数量
3. 点击 **Search** 搜索 Arxiv
4. 浏览搜索结果卡片，点击 **Ingest** 摄入感兴趣的论文
5. 摄入过程自动执行：下载 PDF → 提取文字 → 分段 → Embedding → 存入向量库
6. 进度提示会显示提取了多少文本块和图表

### 界面二：Library（论文库管理）

- 查看所有已摄入论文，支持按标题/摘要筛选
- 点击论文展开详情：摘要、引用数、提取的图表缩略图
- 可执行 **Delete** 删除论文（级联删除向量、PDF、图片）
- 查看每篇论文的文本块数量和图表数量

### 界面三：Chat（RAG 对话）

1. 左侧边栏选择 LLM Provider 和 Model：
   - **OpenAI**：gpt-4o / gpt-4o-mini / gpt-4-turbo
   - **Claude**：claude-sonnet-4 / claude-3-5-sonnet / claude-3-opus
   - **DeepSeek**：deepseek-chat / deepseek-reasoner
2. 选择检索模式：
   - **Text Only**：仅检索文本块（所有模型支持）
   - **Multimodal**：同时检索图表（仅 vision 模型，DeepSeek 不支持）
3. 调整 Temperature 控制回答创造性
4. 底部输入框提问，回答会附带 **Sources** 引用来源

### CLI 模式

Streamlit 之外也支持命令行操作：

```bash
# 搜索论文
python main.py search "transformer architecture" --max-results 5

# 摄入指定论文
python main.py ingest 1706.03762

# 初始化数据库
python main.py init
```

## 数据模型

### SQLite 数据库

| 表 | 用途 | 关键字段 |
|---|---|---|
| `papers` | 论文元数据 | arxiv_id(唯一), title, authors(JSON), abstract, pdf_path, citation_count |
| `chunks` | 文本分段 | paper_id(FK), chunk_index, content, chunk_type, embedding_id |
| `images` | 提取的图表 | paper_id(FK), image_path, caption, figure_number, embedding_id |
| `conversations` | 对话会话 | title, llm_provider, llm_model |
| `messages` | 对话消息 | conversation_id(FK), role, content, cited_paper_ids(JSON) |

### ChromaDB 向量库

| Collection | 维度 | 用途 |
|---|---|---|
| `text_chunks` | 1536-d | 论文文本块向量 |
| `image_chunks` | 512-d | 图表图像向量 (CLIP) |

## RAG 管线详解

```
用户提问
    │
    ▼
[classify_query]    ← 关键词匹配判断检索模式 (text_only / multimodal)
    │
    ├── text_only ────────────────────┐
    │                                  │
    └── multimodal ── [retrieve_images]│
         (CLIP text→image检索)         │
                       │               │
                       └───────────────┤
                                       ▼
                               [retrieve_text]
                              (text-embedding检索)
                                       │
                                       ▼
                               [build_context]
                           (组装文本引用 + 图片引用)
                                       │
                                       ▼
                              [generate_answer]
                                (LLM 流式生成)
                                       │
                                       ▼
                              [format_output]
                            (提取引用，格式化输出)
```

## 配置参考

`.env` 完整配置项说明：

| 变量 | 说明 | 默认值 |
|---|---|---|
| `OPENAI_API_KEY` | OpenAI API Key（必须） | - |
| `ANTHROPIC_API_KEY` | Anthropic API Key | - |
| `DEEPSEEK_API_KEY` | DeepSeek API Key | - |
| `DEFAULT_LLM_PROVIDER` | 默认 LLM 提供商 | `openai` |
| `DEFAULT_LLM_MODEL` | 默认模型 | `gpt-4o` |
| `CHROMA_TEXT_PERSIST_DIR` | 文本向量存储路径 | `./data/chroma_text` |
| `CHROMA_IMAGE_PERSIST_DIR` | 图像向量存储路径 | `./data/chroma_images` |
| `SQLITE_DB_PATH` | SQLite 数据库路径 | `./research_rag.db` |
| `PDF_STORAGE_DIR` | PDF 存储路径 | `./storage/papers` |
| `IMAGE_STORAGE_DIR` | 图片存储路径 | `./storage/images` |
| `EMBEDDING_MODEL` | 文本 Embedding 模型 | `text-embedding-3-small` |
| `CLIP_MODEL_NAME` | CLIP 模型名称 | `openai/clip-vit-base-patch32` |

## 多模态 vs 纯文本模式

| 特性 | 纯文本模式 | 多模态模式 |
|---|---|---|
| 回答问题 | 基于论文文本 | 基于文本 + 图表 |
| Embedding | text-embedding-3-small | text-embedding-3-small + CLIP |
| LLM 要求 | 任意模型 | vision 模型 (GPT-4o / Claude 3.5+) |
| 回答含图 | 否 | 是（图片 base64 内联） |
| 依赖 | 基础依赖 | + torch + transformers |
| 触发词 | - | "figure", "diagram", "chart", "show me"... |

## 运行测试

```bash
pip install pytest
python -m pytest tests/ -v
```

## 注意事项

1. **API 费用**：摄入论文时会调用 OpenAI Embedding API，每篇论文约产生数百次 Embedding 请求
2. **Arxiv 限速**：搜索间隔 0.5 秒，大量搜索需耐心等待
3. **PDF 图表提取**：矢量图（非嵌入图片）提取精度有限，PyMuPDF 用光栅化方案处理
4. **DeepSeek 限制**：不支持多模态（vision），仅可用于纯文本模式
5. **torch 体积**：首次安装约 2GB，仅 CPU 推理可接受；若不需要多模态可跳过安装
6. **ChromaDB**：使用本地持久化模式，数据存储在 `data/` 目录

## 常见问题

**Q: 摄入论文时报错 "Failed to connect to github.com"？**
A: 这是 `arxiv` 包首次运行拉取 taxonomy 文件，需要能访问 GitHub。如网络受限，可设置代理或手动下载。

**Q: 多模态模式为什么不可选？**
A: 需要满足两个条件：1) 安装了 `torch` + `transformers`；2) 选择了支持 vision 的模型（GPT-4o 或 Claude 3+）

**Q: 如何只使用本地模型？**
A: 目前不支持纯本地部署。如需本地 Embedding，可修改 `text_embedder.py` 和 `image_embedder.py` 使用对应本地模型。

**Q: 数据如何迁移？**
A: 复制 `research_rag.db` + `data/` + `storage/` 三个目录即可完整迁移。
