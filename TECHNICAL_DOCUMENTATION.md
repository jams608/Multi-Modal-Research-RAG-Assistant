# Multi-Modal Research RAG Assistant — 完整技术文档

> 基于 LangChain + LangGraph 的多模态研究论文 RAG 智能助手

---

## 目录

1. [项目概述](#1-项目概述)
2. [技术栈全景图](#2-技术栈全景图)
3. [核心架构设计](#3-核心架构设计)
4. [数据模型与持久化](#4-数据模型与持久化)
5. [模块深度解析](#5-模块深度解析)
   - [5.1 配置层 (config)](#51-配置层-config)
   - [5.2 数据库层 (database)](#52-数据库层-database)
   - [5.3 摄入层 (ingestion)](#53-摄入层-ingestion)
   - [5.4 嵌入层 (embeddings)](#54-嵌入层-embeddings)
   - [5.5 检索层 (retrieval)](#55-检索层-retrieval)
   - [5.6 生成层 (generation)](#56-生成层-generation)
   - [5.7 图编排层 (graph)](#57-图编排层-graph)
   - [5.8 UI 层 (ui)](#58-ui-层-ui)
6. [RAG 管线完整数据流](#6-rag-管线完整数据流)
7. [设计模式与工程实践](#7-设计模式与工程实践)
8. [关键技术决策](#8-关键技术决策)
9. [技术路线与演进规划](#9-技术路线与演进规划)
10. [部署与运维](#10-部署与运维)
11. [扩展与定制指南](#11-扩展与定制指南)

---

## 1. 项目概述

### 1.1 项目定位

Multi-Modal Research RAG Assistant 是一个 **面向学术研究场景的多模态检索增强生成 (RAG) 系统**。它的核心能力是：

- **搜索**：通过 Arxiv API 搜索学术论文
- **摄入**：下载 PDF → 解析文本与图表 → 向量化 → 持久化存储
- **检索**：基于语义相似度检索相关文本块和图表（跨模态）
- **生成**：将检索结果作为上下文，由 LLM 生成带引用的回答
- **交互**：通过 Streamlit Web UI 或 CLI 与系统交互

### 1.2 核心特性

| 特性 | 说明 |
|------|------|
| **多模态向量检索** | 文本用 OpenAI text-embedding-3-small (1536维)，图像用 CLIP ViT-B/32 (512维)，双通道检索 |
| **多 LLM 支持** | 可切换 OpenAI (GPT-4o)、Anthropic (Claude)、DeepSeek 三种提供商 |
| **图编排引擎** | 基于 LangGraph StateGraph 构建的 RAG 管线，支持条件路由 |
| **重排序优化** | Cross-encoder (ms-marco-MiniLM-L-6-v2) 对检索结果重排序 |
| **会话持久化** | 对话历史、论文元数据、向量索引全部本地持久化 |
| **级联管理** | 删除论文时自动清理关联的向量、文件、数据库记录 |

### 1.3 应用场景

- 研究人员快速构建个人论文知识库，进行跨论文的语义问答
- 对比多篇论文的方法论、实验结果
- 检索论文中的图表，进行可视化对比分析
- 作为学术写作的辅助工具，快速定位相关文献

---

## 2. 技术栈全景图

### 2.1 核心技术栈分层

```
┌────────────────────────────────────────────────────────────┐
│                      展示层 (Presentation)                  │
│  Streamlit 1.36+  │  st.chat_message  │  st.navigation     │
└────────────────────────────────────────────────────────────┘
                              │
┌────────────────────────────────────────────────────────────┐
│                    编排层 (Orchestration)                   │
│  LangGraph 0.2+  │  StateGraph  │  MemorySaver  │  条件路由  │
└────────────────────────────────────────────────────────────┘
                              │
┌────────────────────────────────────────────────────────────┐
│                     LLM 层 (Generation)                     │
│  LangChain OpenAI  │  LangChain Anthropic  │  Prompt 模板   │
└────────────────────────────────────────────────────────────┘
                              │
┌────────────────────────────────────────────────────────────┐
│                     检索层 (Retrieval)                      │
│  ChromaDB 0.5+  │  Cross-encoder  │  CLIP Embedding        │
└────────────────────────────────────────────────────────────┘
                              │
┌────────────────────────────────────────────────────────────┐
│                    数据层 (Data & Storage)                   │
│  SQLAlchemy 2.0+  │  SQLite  │  文件系统 (PDF/Images)       │
└────────────────────────────────────────────────────────────┘
                              │
┌────────────────────────────────────────────────────────────┐
│                    摄入层 (Ingestion)                        │
│  PyMuPDF  │  Arxiv API  │  Semantic Scholar API  │  httpx  │
└────────────────────────────────────────────────────────────┘
```

### 2.2 依赖清单与用途

#### 核心框架
| 包名 | 版本 | 用途 |
|------|------|------|
| `langchain` | >=0.3.0 | RAG 核心抽象（链、提示、文档加载） |
| `langchain-core` | >=0.3.0 | LangChain 基础类型和接口 |
| `langchain-text-splitters` | >=0.3.0 | 文本分割器（RecursiveCharacterTextSplitter） |
| `langchain-community` | >=0.3.0 | 社区集成组件 |
| `langgraph` | >=0.2.0 | 有状态图编排引擎，构建 RAG 管线 |
| `langchain-openai` | >=0.2.0 | OpenAI LLM + Embedding 集成 |
| `langchain-anthropic` | >=0.2.0 | Anthropic Claude 集成 |

#### 向量数据库
| 包名 | 版本 | 用途 |
|------|------|------|
| `chromadb` | >=0.5.0 | 向量存储与语义检索，持久化模式 |

#### 数据库
| 包名 | 版本 | 用途 |
|------|------|------|
| `sqlalchemy` | >=2.0.30 | ORM，管理论文元数据和对话历史 |

#### 配置管理
| 包名 | 版本 | 用途 |
|------|------|------|
| `pydantic` | >=2.0.0 | 数据验证 |
| `pydantic-settings` | >=2.0.0 | 从 .env 文件加载配置 |
| `python-dotenv` | >=1.0.0 | 环境变量管理 |

#### PDF 处理
| 包名 | 版本 | 用途 |
|------|------|------|
| `pymupdf` | >=1.24.0 | PDF 文本提取 + 图表提取 + 矢量图光栅化 |
| `pymupdf4llm` | >=0.0.20 | PDF 转 Markdown 辅助 |

#### 图像与多模态
| 包名 | 版本 | 用途 |
|------|------|------|
| `Pillow` | >=10.0.0 | 图像 I/O 和处理 |
| `torch` | >=2.1.0 | PyTorch 深度学习框架 |
| `transformers` | >=4.40.0 | HuggingFace CLIP 模型加载与推理 |
| `tiktoken` | >=0.7.0 | OpenAI token 计数 |

#### 外部 API 与网络
| 包名 | 版本 | 用途 |
|------|------|------|
| `arxiv` | >=2.1.0 | Arxiv API 搜索与 PDF 下载 |
| `httpx` | >=0.27.0 | HTTP 客户端（Semantic Scholar API） |

#### UI 与工具
| 包名 | 版本 | 用途 |
|------|------|------|
| `streamlit` | >=1.36.0 | Web UI 框架 |
| `sentence-transformers` | >=2.7.0 | Cross-encoder 重排序模型 |

---

## 3. 核心架构设计

### 3.1 整体架构图

```
                            ┌──────────────────────┐
                            │    Streamlit UI      │
                            │  (3 Pages + 3 Components) │
                            └──────────┬───────────┘
                                       │ invoke()
                                       ▼
                            ┌──────────────────────┐
                            │   LangGraph 引擎      │
                            │  (StateGraph + MemorySaver) │
                            └──────────┬───────────┘
                                       │
              ┌────────────────────────┼────────────────────────┐
              │                        │                        │
              ▼                        ▼                        ▼
    ┌─────────────────┐    ┌────────────────────┐    ┌──────────────────┐
    │   检索层         │    │   LLM 生成层        │    │   摄入层          │
    │  ChromaDB       │    │  OpenAI/Claude/     │    │  Arxiv Client    │
    │  Searcher       │    │  DeepSeek Factory   │    │  PDF Parser      │
    │  Reranker       │    │  Prompt Templates   │    │  Chunker         │
    └────────┬────────┘    └────────────────────┘    └────────┬─────────┘
             │                                                │
             └────────────────────┬───────────────────────────┘
                                  │
                                  ▼
                       ┌──────────────────────┐
                       │   持久化层             │
                       │  SQLite + 文件系统     │
                       │  + ChromaDB 向量存储   │
                       └──────────────────────┘
```

### 3.2 分层架构

项目采用 **六层架构**，严格遵循关注点分离原则：

```
src/
├── config/       # 配置层：集中管理所有可配置项
├── database/     # 数据层：ORM 模型 + CRUD 仓库
├── ingestion/    # 摄入层：外部数据获取与解析
├── embeddings/   # 嵌入层：文本和图像向量化
├── retrieval/    # 检索层：向量检索 + 重排序
├── generation/   # 生成层：LLM 工厂 + 提示模板
├── graph/        # 编排层：LangGraph 管线定义
├── ui/           # 展示层：Streamlit 界面
└── utils/        # 工具层：哈希、日志
```

**层间依赖规则**：
- 上层可以依赖下层，下层不依赖上层
- `graph` 编排层依赖 `retrieval`、`generation`、`database`
- `ui` 展示层依赖 `graph`、`database`
- `config` 被所有层依赖
- `utils` 被所有层依赖

### 3.3 双通道存储架构

这是本项目最核心的架构设计——**结构化和向量化双通道存储**：

```
┌─────────────────────────────────────────────────┐
│                   SQLite (结构化)                 │
│                                                   │
│  papers ──< chunks ──< images                    │
│  (元数据)   (文本块)    (图表记录)                 │
│                                                   │
│  conversations ──< messages                      │
│  (会话)           (消息)                          │
└─────────────────────────────────────────────────┘
                      ↕ 通过 embedding_id 关联
┌─────────────────────────────────────────────────┐
│               ChromaDB (向量化)                    │
│                                                   │
│  text_chunks (1536-d, cosine)                    │
│  image_chunks (512-d, cosine)                    │
└─────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────┐
│              文件系统                              │
│  storage/papers/    ← PDF 文件                    │
│  storage/images/    ← 提取的图表                   │
└─────────────────────────────────────────────────┘
```

**关联机制**：
- SQLite 中的 `chunks.embedding_id` 和 `images.embedding_id` 字段存储 ChromaDB 中的向量 ID
- 检索时从 ChromaDB 获取 embedding_id → 回查 SQLite 获取完整元数据（论文标题、章节、页码等）
- 删除论文时，通过 `paper_id` 在 ChromaDB 中级联删除对应向量

---

## 4. 数据模型与持久化

### 4.1 SQLite 数据库 ER 图

```
┌──────────────┐       ┌──────────────┐       ┌──────────────┐
│    Paper     │       │    Chunk     │       │ ImageRecord  │
├──────────────┤       ├──────────────┤       ├──────────────┤
│ id (PK)      │──1:N──│ id (PK)      │──1:N──│ id (PK)      │
│ arxiv_id     │       │ paper_id(FK) │       │ paper_id(FK) │
│ title        │       │ chunk_index  │       │ chunk_id(FK) │
│ authors(JSON)│       │ content      │       │ image_path   │
│ abstract     │       │ chunk_type   │       │ caption      │
│ published    │       │ embedding_id │       │ figure_number│
│ source_url   │       │ token_count  │       │ image_type   │
│ pdf_url      │       │ page_start   │       │ embedding_id │
│ pdf_path     │       │ page_end     │       │ page_number  │
│ s2_id        │       │ section_title│       │ bbox_*       │
│ citation_cnt │       │ created_date │       │ created_date │
│ tags(JSON)   │       └──────────────┘       └──────────────┘
│ added_date   │
└──────────────┘

┌──────────────┐       ┌──────────────┐
│ Conversation │       │   Message    │
├──────────────┤       ├──────────────┤
│ id (PK)      │──1:N──│ id (PK)      │
│ title        │       │ conv_id(FK)  │
│ llm_provider │       │ role         │
│ llm_model    │       │ content      │
│ created_date │       │ cited_papers │
└──────────────┘       │ cited_images │
                       │ timestamp    │
                       └──────────────┘
```

### 4.2 ChromaDB 向量集合

#### text_chunks 集合
```
Collection: text_chunks
├── 维度: 1536
├── 距离度量: cosine (余弦相似度)
├── 嵌入模型: text-embedding-3-small (OpenAI)
├── Metadata 字段:
│   ├── paper_id: 关联的论文 ID
│   ├── chunk_index: 块在论文中的序号
│   ├── section_title: 所在章节标题
│   └── chunk_type: 内容类型 (abstract/introduction/methods/...)
└── Document: 原始文本内容
```

#### image_chunks 集合
```
Collection: image_chunks
├── 维度: 512
├── 距离度量: cosine
├── 嵌入模型: CLIP ViT-B/32 (image encoder)
├── Metadata 字段:
│   ├── paper_id: 关联的论文 ID
│   ├── figure_number: 图表编号
│   ├── caption: 图表标题
│   └── page_number: 所在页码
└── Document: 无（仅存储向量和元数据）
```

### 4.3 级联删除机制

删除论文时的清理流程：

```
delete_paper(paper_id)
    │
    ├── 1. ChromaDB: 删除 text_chunks 中所有 paper_id 匹配的向量
    ├── 2. ChromaDB: 删除 image_chunks 中所有 paper_id 匹配的向量
    ├── 3. 文件系统: 删除 storage/papers/{arxiv_id}.pdf
    ├── 4. 文件系统: 删除 storage/images/{arxiv_id}_fig*.*
    └── 5. SQLite: 删除 papers 记录 (CASCADE → chunks → images)
```

实现位置：`src/retrieval/vector_store.py:delete_by_paper_id()` 负责 ChromaDB 清理，SQLAlchemy 的 `cascade="all, delete-orphan"` 负责 SQLite 级联。

---

## 5. 模块深度解析

### 5.1 配置层 (config)

#### settings.py — Pydantic BaseSettings

```python
class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
    )
    # LLM API Keys
    openai_api_key: str = ""
    anthropic_api_key: str = ""
    deepseek_api_key: str = ""

    # 默认 LLM 设置
    default_llm_provider: str = "openai"
    default_llm_model: str = "gpt-4o"

    # 存储路径
    chroma_text_persist_dir: str = "./data/chroma_text"
    chroma_image_persist_dir: str = "./data/chroma_images"
    sqlite_db_path: str = "./research_rag.db"
    pdf_storage_dir: str = "./storage/papers"
    image_storage_dir: str = "./storage/images"

    # 嵌入模型
    embedding_model: str = "text-embedding-3-small"
    clip_model_name: str = "openai/clip-vit-base-patch32"

settings = Settings()  # 模块级单例
```

**设计要点**：
- 使用 `pydantic-settings` 的 `BaseSettings`，自动从 `.env` 文件加载配置
- 所有路径可配置化，方便在不同环境部署
- 模块底部创建单例 `settings`，全局使用同一配置实例

#### llm_registry.py — LLM 提供商注册表

```python
class LLMProvider(Enum):
    OPENAI = "openai"
    CLAUDE = "claude"
    DEEPSEEK = "deepseek"

PROVIDER_MODELS = {
    LLMProvider.OPENAI: {
        "gpt-4o", "gpt-4o-mini", "gpt-4-turbo",
        "gpt-4", "gpt-3.5-turbo",
    },
    LLMProvider.CLAUDE: {
        "claude-sonnet-4-20250514",
        "claude-3-5-sonnet-20241022",
        "claude-3-5-haiku-20241022",
        "claude-3-opus-20240229",
        "claude-3-sonnet-20240229",
    },
    LLMProvider.DEEPSEEK: {
        "deepseek-chat", "deepseek-reasoner",
    },
}
```

**设计要点**：
- 枚举 + 字典的设计使得添加新提供商只需修改一处
- UI 设置面板和 LLM 工厂都从此注册表读取可选模型列表

---

### 5.2 数据库层 (database)

#### models.py — ORM 模型设计

**5 个核心实体**：

| 模型 | 表名 | 主键 | 关键索引 |
|------|------|------|----------|
| `Paper` | papers | UUID v4 (36字符) | `arxiv_id` unique |
| `Chunk` | chunks | UUID v4 | `paper_id` |
| `ImageRecord` | images | UUID v4 | `paper_id` |
| `Conversation` | conversations | UUID v4 | — |
| `Message` | messages | Integer autoincrement | `conversation_id` |

**关系声明**：
```python
# Paper 1:N Chunk
Paper.chunks = relationship("Chunk", back_populates="paper",
                             cascade="all, delete-orphan")

# Paper 1:N ImageRecord
Paper.images = relationship("ImageRecord", back_populates="paper",
                             cascade="all, delete-orphan")

# Conversation 1:N Message
Conversation.messages = relationship("Message", back_populates="conversation",
                                      cascade="all, delete-orphan",
                                      order_by="Message.timestamp")

# Chunk 1:N ImageRecord (图表与所在文本块关联)
ImageRecord.chunk = relationship("Chunk", back_populates="images")
```

**JSON 字段的使用**：
- `Paper.authors`: 存储为 JSON 数组，如 `["Author A", "Author B"]`
- `Paper.tags`: 用户自定义标签的 JSON 数组
- `Message.cited_paper_ids` / `cited_image_ids`: 引用的论文和图片 ID 列表

#### connection.py — 引擎与会话管理

```python
engine = create_engine(
    f"sqlite:///{settings.sqlite_db_path}",
    connect_args={"check_same_thread": False},  # SQLite 多线程必需
)
SessionLocal = sessionmaker(bind=engine)

def get_session() -> Session:
    return SessionLocal()

def init_db():
    Base.metadata.create_all(bind=engine)
```

**设计要点**：
- `check_same_thread=False` 是 SQLite + Streamlit 多线程场景的必要配置
- `get_session()` 每次返回新会话，调用方负责 `session.close()`
- `init_db()` 使用 `create_all`，幂等操作，可重复执行

#### repository.py — CRUD 仓库模式

该模块封装了所有数据库操作，外部不直接写 SQL。关键函数签名：

```python
# Paper CRUD
def add_paper(session, data: dict) -> Paper
def get_paper_by_arxiv_id(session, arxiv_id: str) -> Paper | None
def get_paper_by_id(session, paper_id: str) -> Paper | None
def list_papers(session) -> list[Paper]
def delete_paper(session, paper_id: str) -> None

# Chunk CRUD
def add_chunk(session, data: dict) -> Chunk
def add_chunks_bulk(session, data_list: list[dict]) -> list[Chunk]
def get_chunks_by_paper(session, paper_id: str) -> list[Chunk]
def get_chunk_by_embedding_id(session, embedding_id: str) -> Chunk | None

# Image CRUD
def add_image(session, data: dict) -> ImageRecord
def add_images_bulk(session, data_list: list[dict]) -> list[ImageRecord]
def get_images_by_paper(session, paper_id: str) -> list[ImageRecord]
def get_image_by_embedding_id(session, embedding_id: str) -> ImageRecord | None

# Conversation CRUD
def create_conversation(session, title, llm_provider, llm_model) -> Conversation
def get_conversation(session, conv_id: str) -> Conversation | None
def list_conversations(session) -> list[Conversation]
def delete_conversation(session, conv_id: str) -> None

# Message CRUD
def add_message(session, data: dict) -> Message
def get_conversation_messages(session, conv_id: str) -> list[Message]
```

---

### 5.3 摄入层 (ingestion)

摄入层是将外部论文数据转化为系统内部结构化数据的完整管道。

#### arxiv_client.py — Arxiv API 交互

```
search_arxiv(query, max_results)
    │
    ├── 调用 arxiv.Search(query, max_results, sort_by=Relevance)
    ├── 速率限制: time.sleep(0.5) 避免 API 限流
    └── 返回: [{"arxiv_id", "title", "authors", "abstract", "source_url",
                "pdf_url", "published_date"}, ...]

search_by_id(arxiv_id)
    │
    └── 调用 arxiv.Search(id_list=[arxiv_id])，返回单篇元数据

download_pdf(arxiv_id, pdf_url)
    │
    ├── 检查 storage/papers/{arxiv_id}.pdf 是否已存在 (幂等)
    ├── 调用 paper.download_pdf(dirpath=...)
    └── 返回下载路径
```

#### semantic_scholar.py — 引用数据补充

```
enrich_paper(arxiv_id)
    │
    ├── GET https://api.semanticscholar.org/graph/v1/paper/ArXiv:{arxiv_id}
    │   查询参数: fields=citationCount,influentialCitationCount,paperId
    ├── 失败时静默处理，返回 {"citation_count": 0, ...}
    │   (不影响主流程)
    └── 返回: {"semantic_scholar_id", "citation_count",
                "influential_citation_count"}
```

#### pdf_parser.py — PDF 解析核心

**文本提取**：
```python
def extract_text(pdf_path) -> list[dict]:
    doc = fitz.open(pdf_path)
    for page_num, page in enumerate(doc):
        text = page.get_text("markdown")  # 获取 Markdown 格式文本
        # 保留标题层级、粗体、列表等结构
```

**图表提取（双重策略）**：

1. **嵌入图像提取**：
   ```python
   image_list = page.get_images(full=True)
   # 获取 xref → extract_image → 保存为原始格式 (png/jpg)
   # 通过 get_image_rects() 定位图像在页面中的位置
   ```

2. **矢量图光栅化**：
   ```python
   drawings = page.get_drawings()
   # 筛选宽高 > 100px 的矢量图形
   # 使用 page.get_pixmap(dpi=200, clip=rect) 渲染为 PNG
   ```

**标题检测**：
```python
def _is_caption_line(text: str) -> bool:
    # 正则匹配 "Figure N"、"Fig. N"、"Table N"
    return bool(re.match(r"^(Figure|Fig\.|Table)\s*\d+", text, re.IGNORECASE))
```

#### chunker.py — 文本分割策略

```
输入: page_chunks = [{"page": 1, "text": "..."}, ...]
           │
           ▼
    RecursiveCharacterTextSplitter(
        chunk_size=1000,        # 每块约 250 token
        chunk_overlap=200,      # 20% 重叠保持上下文连贯
        separators=[
            "\n## ",            # 优先在 Markdown 二级标题处切割
            "\n### ",           # 其次三级标题
            "\n#### ",          # 再次四级标题
            "\n",               # 然后段落换行
            " ",                # 最后空格
            ""                  # 字符级别切割
        ]
    )
           │
           ▼
    每个 chunk 附加元数据:
    ├── chunk_type: abstract/introduction/methods/results/discussion/conclusion/general
    ├── section_title: 检测到的章节标题
    ├── token_count: len(text)//4 (粗略估算)
    └── page_start/end: 来源页码
```

**章节分类逻辑** (`_classify_section`)：
- 关键词匹配策略：`abstract` → abstract, `introduction/related work` → introduction, `method/approach/proposed` → methods, `experiment/result/evaluation` → results, `discussion/analysis` → discussion, `conclusion/summary` → conclusion

---

### 5.4 嵌入层 (embeddings)

嵌入层负责将非结构化数据（文本、图像）转换为稠密向量。

#### text_embedder.py — 文本向量化

```python
# 模型: text-embedding-3-small (OpenAI)
# 维度: 1536
# 加载方式: 惰性单例

_embedder = None

def get_text_embedder():
    global _embedder
    if _embedder is None:
        _embedder = OpenAIEmbeddings(
            model=settings.embedding_model,  # "text-embedding-3-small"
            api_key=settings.openai_api_key,
        )
    return _embedder

def embed_texts(texts: list[str]) -> list[list[float]]:
    return get_text_embedder().embed_documents(texts)

def embed_query(text: str) -> list[float]:
    return get_text_embedder().embed_query(text)
```

**API 调用成本估算**：
- text-embedding-3-small 价格: $0.02 / 1M tokens
- 一篇典型论文 30 页，约 150 个 chunks，每个 chunk ~250 tokens
- 总 embedding 量: 150 × 250 = 37,500 tokens → 约 $0.00075 每篇论文

#### image_embedder.py — 图像向量化

```python
# 模型: openai/clip-vit-base-patch32 (HuggingFace)
# 维度: 512
# 加载方式: 惰性加载，自动检测 CUDA/CPU

_model = None
_processor = None
_device = None

def _ensure_model():
    global _model, _processor, _device
    if _model is None:
        _device = "cuda" if torch.cuda.is_available() else "cpu"
        _model = CLIPModel.from_pretrained(settings.clip_model_name).to(_device)
        _processor = CLIPProcessor.from_pretrained(settings.clip_model_name)
        _model.eval()  # 推理模式

def embed_images(image_paths: list[str]) -> list[list[float]]:
    # 加载图像 → CLIPProcessor → image features → L2 normalize → 返回

def embed_query(text: str) -> list[float]:
    # 文本 → CLIPProcessor(text) → text features → L2 normalize → 返回
    # 关键: 查询文本也用 CLIP text encoder，实现跨模态检索
```

**跨模态检索原理**：
- CLIP 在训练时将图像和文本映射到**同一语义空间**
- 因此可以用文本查询 (`embed_query`) 检索图像向量 (`embed_images`)
- 查询 "transformer architecture" → CLIP text encoder → 与图像向量做余弦相似度匹配 → 找到架构图

#### embed_pipeline.py — 嵌入管道编排

```python
def process_paper_text(paper_id, text_chunks):
    # 1. SQLite: 批量插入文本块记录
    # 2. 提取文本内容列表
    # 3. embed_texts(texts) → 向量列表
    # 4. ChromaDB: add_texts(ids, embeddings, metadatas, documents)
    # 5. SQLite: 更新 chunks.embedding_id = chunk.id
    #    (embedding_id 与 SQLite 主键相同，简化关联)

def process_paper_images(paper_id, images):
    # 1. SQLite: 批量插入图像记录
    # 2. 提取图像路径列表
    # 3. embed_images(image_paths) → 向量列表
    # 4. ChromaDB: add_images(ids, embeddings, metadatas)
    # 5. SQLite: 更新 images.embedding_id = image.id
```

---

### 5.5 检索层 (retrieval)

#### vector_store.py — ChromaDB 封装

```python
# 客户端管理: PersistentClient (本地持久化)
_client = None

def _get_client():
    global _client
    if _client is None:
        _client = chromadb.PersistentClient(
            path=settings.chroma_text_persist_dir,
            settings=ChromaSettings(anonymized_telemetry=False),
        )
    return _client

# 两个集合
def get_text_collection():   # "text_chunks", cosine distance
def get_image_collection():  # "image_chunks", cosine distance

# 核心操作
def add_texts(ids, embeddings, metadatas, documents)  # upsert 文本向量
def query_texts(query_embedding, k, where)             # 检索文本
def add_images(ids, embeddings, metadatas)             # upsert 图像向量
def query_images(query_embedding, k, where)            # 检索图像
def delete_by_paper_id(paper_id)                       # 级联删除
```

**ChromaDB 配置细节**：
- 使用 `hnsw:space: cosine` 作为相似度度量
- `PersistentClient` 模式，数据存储在 `data/chroma_text/` 和 `data/chroma_images/`
- 禁用遥测 (`anonymized_telemetry=False`)
- 使用 `upsert` 而非 `add`，支持重复摄入的幂等性

#### searcher.py — 多模态搜索编排

```python
def search(query, k_text=5, k_images=3, mode="text_only"):
    # mode 可选: "text_only" | "image" | "multimodal"

    # Step 1: 文本检索 (始终执行)
    text_vec = embed_query(query)          # OpenAI embedding
    raw = query_texts(text_vec, k=k_text)  # ChromaDB 查询

    # Step 2: 丰富元数据
    for each result:
        chunk = get_chunk_by_embedding_id(embedding_id)
        paper = get_paper_by_id(chunk.paper_id)
        # 填充 paper_title, section_title, page_number 等

    # Step 3: 图像检索 (仅 multimodal/image 模式)
    if mode in ("multimodal", "image"):
        clip_vec = embed_query(query)         # CLIP text encoder
        raw = query_images(clip_vec, k=k_images)  # ChromaDB 查询
        # 回查 SQLite 丰富图像元数据

    return {"text_results": [...], "image_results": [...]}
```

**关键流程**：
1. 文本查询 → OpenAI 嵌入 → ChromaDB text_chunks 检索
2. ChromaDB 返回向量 ID 和距离 → 回查 SQLite 获取完整元数据
3. 返回结果包含：content, score (1-distance), paper_title, section_title, page_number

#### reranker.py — 重排序优化

```python
# 模型: cross-encoder/ms-marco-MiniLM-L-6-v2
# 原理: 同时对 query 和 document 进行编码，比 bi-encoder 更准确

_cross_encoder = None

def rerank(query: str, results: list[dict], top_k: int = 5) -> list[dict]:
    model = _get_model()
    pairs = [[query, r["content"]] for r in results]
    scores = model.predict(pairs)  # 为每对 (query, doc) 打分
    # 按新分数排序 → 截取 top_k → 返回
```

**Bi-encoder vs Cross-encoder**：
- Bi-encoder (ChromaDB 的向量检索)：query 和 document 独立编码，速度快但精度较低
- Cross-encoder (reranker)：query 和 document 联合编码，精度高但速度慢
- 本项目组合使用：先 bi-encoder 召回 k 个候选 → cross-encoder 精排 top_k

---

### 5.6 生成层 (generation)

#### llm_factory.py — 多提供商 LLM 工厂

```python
def create_llm(provider, model, temperature=0.3, max_tokens=4096):
    if provider == "openai":
        return ChatOpenAI(model=model or "gpt-4o", ...)
    elif provider == "claude":
        return ChatAnthropic(model=model or "claude-sonnet-4-20250514", ...)
    elif provider == "deepseek":
        return ChatOpenAI(
            model=model or "deepseek-chat",
            base_url="https://api.deepseek.com/v1",  # OpenAI 兼容端点
            ...
        )
```

**DeepSeek 适配技巧**：
- DeepSeek 提供 OpenAI 兼容的 API 端点
- 因此直接使用 `ChatOpenAI` 类，只需修改 `base_url` 和 `api_key`
- 这是一种常见的第三方 LLM 集成模式

#### supports_vision — 视觉能力检测

```python
_SUPPORTED_VISION_MODELS = {
    "gpt-4o", "gpt-4o-mini", "gpt-4-turbo",
    "claude-sonnet-4-20250514", "claude-3-5-sonnet-20241022",
    "claude-3-5-haiku-20241022", "claude-3-opus-20240229",
}

def supports_vision(provider, model):
    if provider == "deepseek":
        return False  # DeepSeek 不支持视觉
    return model in _SUPPORTED_VISION_MODELS
```

#### prompts.py — 提示模板

**纯文本 RAG 提示** (`TEXT_RAG_PROMPT`)：
```
You are a research assistant answering questions based on provided academic papers.

Context:
{context}

Question: {question}

Instructions:
- Answer based ONLY on the provided context
- Cite sources using [N] notation
- If the context doesn't contain the answer, say so honestly
- Be precise and academic in tone
```

**多模态 RAG 提示** (`MULTIMODAL_RAG_PROMPT`)：
- 在文本提示基础上增加了图表引用格式 `[figure_N]`
- 要求模型描述和引用相关图表
- 适合处理包含图像内容的回答场景

---

### 5.7 图编排层 (graph) — LangGraph 引擎

这是整个 RAG 管线的核心编排层。

#### state.py — 状态定义

```python
class RAGState(TypedDict):
    query: str                                              # 用户查询
    messages: Annotated[Sequence[BaseMessage], operator.add] # 对话历史(累加)
    retrieval_mode: str                                     # "text_only" | "multimodal"
    text_results: list[dict]                                # 文本检索结果
    image_results: list[dict]                               # 图像检索结果
    context: str                                            # 组装后的上下文字符串
    answer: str                                             # LLM 生成的回答
    citations: list[dict]                                   # 引用元数据列表
    provider: str                                           # LLM 提供商
    model: str                                              # LLM 模型名
```

**`Annotated[Sequence, operator.add]` 的作用**：
- LangGraph 的特殊机制：当多个节点更新 `messages` 时，新消息会**追加**而非覆盖
- `operator.add` 定义了两个状态更新如何合并

#### nodes.py — 图节点实现

**6 个节点函数**：

```
classify_query(state) → {"retrieval_mode": "text_only"}
    │
    │ 检测查询中的多模态关键词
    │ (figure, image, diagram, chart, show me, ...)
    │ 【注意】当前硬编码返回 "text_only"，多模态预留为阶段5功能
    │
    ▼
retrieve_text(state) → {"text_results": [...]}
    │
    │ 调用 search(query, k_text=5, mode="text_only")
    │ 返回 top-5 文本块
    │
    ▼
[条件路由: retrieval_mode == "multimodal"?]
    │
    ├── Yes → retrieve_images(state) → {"image_results": [...]}
    │              │
    │              │ 调用 search(query, k_images=3, mode="image")
    │              │ CLIP text encoder → CLIP 空间检索
    │              │
    │              └──→ build_context(state)
    │
    └── No ──→ build_context(state) → {"context": "...", "citations": [...]}
                   │
                   │ 将文本和图像结果格式化为引用上下文字符串
                   │ 格式: [N] Paper Title (Section: X, Page: Y)\nContent...
                   │
                   ▼
              generate_answer(state) → {"answer": "..."}
                   │
                   │ provider + model → create_llm() → 选择 Prompt 模板
                   │ → llm.invoke(formatted_prompt) → 返回回答文本
                   │
                   ▼
              format_output(state) → {"answer": ..., "messages": [AIMessage]}
                   │
                   │ 将回答包装为 AIMessage，追加到对话历史
                   │
                   ▼
                  END
```

#### builder.py — 图构建

```python
def build_graph():
    builder = StateGraph(RAGState)

    # 注册节点
    builder.add_node("classify_query", classify_query)
    builder.add_node("retrieve_text", retrieve_text)
    builder.add_node("retrieve_images", retrieve_images)
    builder.add_node("build_context", build_context)
    builder.add_node("generate_answer", generate_answer)
    builder.add_node("format_output", format_output)

    # 定义边 (流向)
    builder.add_edge(START, "classify_query")
    builder.add_edge("classify_query", "retrieve_text")

    # 条件路由: retrieve_text 之后的分支
    def route_after_classify(state):
        if state.get("retrieval_mode") == "multimodal":
            return "retrieve_images"
        return "build_context"

    builder.add_conditional_edges(
        "retrieve_text", route_after_classify,
        {"retrieve_images": "retrieve_images", "build_context": "build_context"}
    )

    builder.add_edge("retrieve_images", "build_context")
    builder.add_edge("build_context", "generate_answer")
    builder.add_edge("generate_answer", "format_output")
    builder.add_edge("format_output", END)

    # 编译 + MemorySaver 检查点 (支持对话历史持久化)
    return builder.compile(checkpointer=MemorySaver())

# 惰性单例
_graph = None
def get_graph():
    global _graph
    if _graph is None:
        _graph = build_graph()
    return _graph
```

**LangGraph 的关键概念**：

1. **StateGraph**：有向图，节点间通过共享状态通信
2. **节点 (Node)**：接收 state，返回部分更新的 dict
3. **边 (Edge)**：普通边（固定流向）和条件边（根据状态决定流向）
4. **MemorySaver**：检查点机制，使图具有"记忆"——通过 `thread_id` 区分不同对话会话
5. **编译 (compile)**：将图定义转为可执行的 `Runnable` 实例

---

### 5.8 UI 层 (ui)

#### 总体架构

```
app.py (入口)
│
├── st.navigation (Streamlit 多页面导航)
│   ├── "Search & Ingest" → pages/search_ingest.py
│   ├── "Library"         → pages/library.py
│   └── "Chat"            → pages/chat.py
│
└── components/ (可复用组件)
    ├── paper_card.py      → 论文信息卡片 + 摄入按钮
    ├── chat_renderer.py   → 聊天气泡 + 引用展示
    └── settings_panel.py  → LLM 设置侧边栏
```

#### 页面一：Search & Ingest

```
用户输入搜索词 → display_results (论文卡片列表)
     │
     └── 点击 Ingest →
          ├── download_pdf()
          ├── enrich_paper()  (Semantic Scholar)
          ├── add_paper()     (SQLite)
          ├── extract_text()  → chunk_text() → process_paper_text()
          └── extract_figures() → process_paper_images()
```

#### 页面二：Library

```
已摄入论文列表 (支持文本筛选)
     │
     └── 展开某篇论文 →
          ├── 元数据展示 (作者、摘要、引用数)
          ├── 文本块统计 (N chunks)
          ├── 图像缩略图网格 (最多4列)
          └── 删除按钮 (级联清理)
```

#### 页面三：Chat (核心交互)

```
┌─────────────┬──────────────────────────────────────┐
│  侧边栏      │   主区域                              │
│             │                                      │
│  LLM 提供商  │   [对话历史]                          │
│  LLM 模型   │   user: What is the transformer?     │
│  检索模式    │   assistant: Based on [1]...          │
│  Temperature│     └─ Sources: Paper Title, Page N   │
│             │                                      │
│  对话列表    │                                      │
│  - 对话1    │                                      │
│  - 对话2    │                                      │
│  + 新建     │                                      │
│             │   ┌──────────────────────────────┐   │
│             │   │ Ask a question...  [发送]    │   │
│             │   └──────────────────────────────┘   │
└─────────────┴──────────────────────────────────────┘
```

**Chat 页面的状态管理** (基于 `st.session_state`)：

```python
# 核心会话状态
st.session_state["current_conv_id"]  # 当前对话 ID
st.session_state["messages"]         # 当前对话的消息列表

# 发送消息流程
prompt → add_message(role="user") → graph.invoke(query, config)
       → add_message(role="assistant") → render_message → st.rerun()

# graph.invoke 的 config 参数
config = {"configurable": {"thread_id": current_conv_id}}
# thread_id 使 LangGraph MemorySaver 按对话隔离状态
```

---

## 6. RAG 管线完整数据流

### 6.1 摄入管道 (Ingestion Pipeline)

```
用户搜索 "attention mechanism"
    │
    ▼
search_arxiv("attention mechanism", max_results=10)
    │ arxiv.Search API
    ▼
返回 10 篇论文元数据 → 用户选择 Ingest
    │
    ▼
download_pdf(arxiv_id, pdf_url)
    │ arxiv 包下载
    ▼
storage/papers/1706.03762.pdf
    │
    ├─────────────────────────────────────┐
    ▼                                     ▼
extract_text(pdf_path)               extract_figures(pdf_path)
    │ fitz.get_text("markdown")          │ fitz 图像提取 + 矢量光栅化
    ▼                                     ▼
[{"page":1, "text":"..."}, ...]      [{"image_path":"...", "caption":"Figure 1: ...", ...}]
    │                                     │
    ▼                                     │
chunk_text(page_chunks, paper_id)         │
    │ RecursiveCharacterTextSplitter      │
    ▼                                     │
[{"content":"...", "chunk_type":"abstract", ...}, ...]
    │                                     │
    ▼                                     ▼
process_paper_text(paper_id, chunks)  process_paper_images(paper_id, images)
    │                                     │
    ├── SQLite: add_chunks_bulk()          ├── SQLite: add_images_bulk()
    ├── OpenAI: embed_texts()              ├── CLIP: embed_images()
    ├── ChromaDB: add_texts()              └── ChromaDB: add_images()
    └── SQLite: 更新 embedding_id
```

### 6.2 查询管道 (Query Pipeline)

```
用户提问: "What is the transformer architecture?"
    │
    ▼
[classify_query]
    │ query_lower = "what is the transformer architecture?"
    │ 检测多模态关键词 → 无匹配 → retrieval_mode = "text_only"
    │
    ▼
[retrieve_text]
    │ embed_query("What is the transformer architecture?")
    │ → OpenAI text-embedding-3-small → [0.023, -0.451, ..., 0.332] (1536-d)
    │ → ChromaDB text_chunks.query(query_embedding, k=5)
    │ → 返回 5 个最相似的文本块
    │ → SQLite 回查: 获取 paper_title, section_title, page_number
    │
    ▼
[build_context]
    │ 组装上下文字符串:
    │ [1] Attention Is All You Need (Section: Introduction, Page: 1)
    │ The dominant sequence transduction models are based on...
    │
    │ [2] Attention Is All You Need (Section: Model Architecture, Page: 3)
    │ The Transformer follows the overall architecture using...
    │ ...
    │
    ▼
[generate_answer]
    │ create_llm(provider="openai", model="gpt-4o")
    │ TEXT_RAG_PROMPT.format(context=assembled_context, question=user_query)
    │ llm.invoke(formatted_prompt)
    │ → "The Transformer is a neural network architecture that..."
    │
    ▼
[format_output]
    │ answer + citations → AIMessage(content=answer)
    │ → 追加到 messages 历史
    │
    ▼
返回给 Streamlit UI → 渲染回答 + Sources 引用面板
```

### 6.3 多模态查询管道（预留）

```
用户提问: "Show me the transformer architecture diagram"
    │
    ▼
[classify_query]
    │ 匹配关键词 "architecture", "diagram", "show me"
    │ → retrieval_mode = "multimodal"
    │
    ▼
[retrieve_text]
    │ 文本检索 (同上)
    │
    ├──────────────────────────────┐
    ▼                              ▼
[retrieve_images]              [build_context]
    │ CLIP text encoder             │ 组装文本 + 图像引用
    │ → 512-d text feature          │
    │ → ChromaDB image_chunks       │
    │ → 返回架构图                   │
    │                              │
    └──────────────┬───────────────┘
                   ▼
            [generate_answer]
              │ 使用 MULTIMODAL_RAG_PROMPT
              │ 支持内联图像 base64 数据
              │
              ▼
            [format_output]
```

---

## 7. 设计模式与工程实践

### 7.1 单例模式 (Singleton)

项目中多处使用模块级变量实现惰性单例：

```python
# ChromaDB 客户端
_client = None
def _get_client():
    global _client
    if _client is None:
        _client = chromadb.PersistentClient(...)
    return _client

# 文本嵌入器
_embedder = None
def get_text_embedder():
    global _embedder
    if _embedder is None:
        _embedder = OpenAIEmbeddings(...)
    return _embedder

# CLIP 模型
_model, _processor, _device = None, None, None
def _ensure_model():
    global _model, _processor, _device
    if _model is None:
        # 加载模型...

# LangGraph 实例
_graph = None
def get_graph():
    global _graph
    if _graph is None:
        _graph = build_graph()
    return _graph
```

**为什么用这种模式？**
- CLIP 模型加载耗时（~2GB），只需加载一次
- ChromaDB 客户端初始化开销大，复用连接
- 避免在模块导入时执行重操作
- 简单有效，无需引入依赖注入框架

### 7.2 仓库模式 (Repository Pattern)

`src/database/repository.py` 封装所有 SQLAlchemy 查询，调用方不直接写 SQL：

```python
# 好的做法 (使用 repository)
paper = get_paper_by_arxiv_id(session, arxiv_id)

# 避免的做法 (直接写查询)
paper = session.query(Paper).filter(Paper.arxiv_id == arxiv_id).first()
```

**收益**：
- 查询逻辑集中管理，修改时只需改一处
- 调用方代码更简洁、可读
- 方便单元测试时 mock

### 7.3 工厂模式 (Factory Pattern)

`src/generation/llm_factory.py` 根据字符串标识创建对应的 LLM 实例：

```python
def create_llm(provider: str, model: str, ...) -> BaseChatModel:
    if provider == "openai":    return ChatOpenAI(...)
    if provider == "claude":    return ChatAnthropic(...)
    if provider == "deepseek":  return ChatOpenAI(base_url=...)
```

**收益**：
- 调用方不关心具体实现类
- 新增提供商只需修改工厂函数
- 统一返回 `BaseChatModel` 接口

### 7.4 管道模式 (Pipeline Pattern)

摄入过程本身就是典型的管道：

```
download → parse → chunk → embed → store
```

每一步的输出是下一步的输入，处理逻辑解耦。这种设计使得：
- 可以单独测试每个环节
- 可以替换任一步骤的实现
- 可以在任意步骤插入新的处理逻辑

### 7.5 图编排模式 (Graph Orchestration)

使用 LangGraph StateGraph 而非传统线性 Chain：

**vs 线性 Chain**：
- 线性 Chain 适合固定流程，难以实现条件分支
- StateGraph 支持条件路由、循环、并行执行
- 状态在节点间显式传递，数据流清晰

**本项目中的实际应用**：
- `route_after_classify` 条件函数决定是否执行图像检索
- `MemorySaver` 使图具有"记忆"，支持多轮对话
- `thread_id` 机制隔离不同用户的对话状态

### 7.6 关注点分离

项目严格遵循分层架构，每层职责明确：

| 层 | 职责 | 不做什么 |
|----|------|----------|
| config | 管理配置 | 不处理业务逻辑 |
| database | ORM + CRUD | 不涉及向量操作 |
| ingestion | 外部数据获取 | 不生成向量 |
| embeddings | 向量化 | 不管理存储 |
| retrieval | 向量检索 | 不生成回答 |
| generation | LLM 调用 | 不管理检索 |
| graph | 管线编排 | 不实现具体逻辑 |
| ui | 用户交互 | 不直接操作数据 |

---

## 8. 关键技术决策

### 8.1 为什么选择 SQLite + ChromaDB 双存储？

| 需求 | SQLite | ChromaDB |
|------|--------|----------|
| 论文元数据查询 | 关系型查询，支持文本搜索 | 不支持 |
| 向量语义检索 | 不支持 | 原生支持 HNSW 索引 |
| 对话历史管理 | 结构化存储，按时间排序 | 不适合 |
| 全文内容存储 | 支持 TEXT 类型 | document 字段可用但非主要用途 |
| 关联查询 | JOIN 支持 | 不支持 |

**决策**：SQLite 管理关系型数据（元数据、对话），ChromaDB 管理向量数据（语义检索），通过 `embedding_id` 关联。这种组合兼顾了结构化查询和语义检索的优势。

### 8.2 为什么用 text-embedding-3-small 而非本地模型？

**优势**：
- 1536 维向量，语义表达能力强
- OpenAI 托管，无需本地 GPU 资源
- API 调用简单，LangChain 原生集成
- 成本可控：$0.02/1M tokens

**劣势**：
- 需要网络连接
- 有 API 调用费用
- 数据通过外部服务

**可替代方案**（README 中提及）：
- 修改 `text_embedder.py`，替换为 `sentence-transformers` 的本地模型
- 如 `all-MiniLM-L6-v2` (384维)，完全本地运行

### 8.3 为什么用 CLIP 而非其他图像模型？

- **跨模态能力**：CLIP 在训练时将图像和文本映射到同一语义空间，天然支持文本→图像检索
- **模型尺寸适中**：ViT-B/32 约 600MB，可在 CPU 上运行
- **社区成熟度**：HuggingFace Transformers 原生支持，文档丰富
- **零样本能力**：不需要针对论文图表微调

### 8.4 为什么用 RecursiveCharacterTextSplitter？

- **层级感知**：按 Markdown 标题层级递归切割，保持文档结构
- **重叠机制**：200 字符重叠确保上下文连贯，不会在关键位置截断
- **灵活配置**：chunk_size=1000 + overlap=200 适合学术论文的段落长度

### 8.5 为什么用 LangGraph 而非 LCEL Chain？

| 特性 | LCEL Chain | LangGraph StateGraph |
|------|-----------|---------------------|
| 条件分支 | 需要 RunnableBranch | 原生条件边 |
| 状态管理 | 隐式传递 | 显式 State 定义 |
| 循环/迭代 | 不支持 | 支持 |
| 检查点/持久化 | 不支持 | MemorySaver 内置 |
| 可观测性 | 有限 | 节点级可追踪 |
| 学习曲线 | 低 | 中 |

对于本项目这种需要条件路由（根据检索模式决定是否检索图像）和会话管理的场景，StateGraph 是更合适的选择。

---

## 9. 技术路线与演进规划

根据代码中的注释和 README 的说明，项目的演进分为多个阶段：

### 当前状态 (已完成)

```
Phase 1 ✅  基础摄入管道: Arxiv 搜索 → PDF 下载 → 文本提取 → 分块 → 向量化 → 存储
Phase 2 ✅  文本 RAG: 查询分类 → 文本检索 → 上下文构建 → LLM 生成 → 带引用回答
Phase 3 ✅  多 LLM 支持: OpenAI / Claude / DeepSeek 可切换
Phase 4 ✅  Streamlit UI: 搜索摄入 / 论文库 / 对话 三个页面
Phase 5 ✅  图像摄入 + CLIP 嵌入 + 多模态检索 (后端已实现)
```

### 待完成 (Phase 5 前端集成)

多模态后端已实现，但在 `classify_query` 中硬编码了 `"text_only"`：

```python
# nodes.py 第23行
return {"retrieval_mode": "text_only"}  # Default to text; multimodal in Phase 5
```

**需要完成的 work**：
- 启用 `classify_query` 中的多模态关键词检测
- 在 `generate_answer` 中实现图像 base64 内联到 LLM 请求
- UI 中多模态模式的端到端测试

### 可规划的后续演进

```
Phase 6 🔮  流式生成: LLM 回答改为 streaming token 输出
Phase 7 🔮  Agent 模式: 引入 tool-calling，支持多轮检索、追问、澄清
Phase 8 🔮  多源摄入: 支持 PDF 上传、网页抓取、PubMed/DBLP 等数据源
Phase 9 🔮  本地模型: 支持 Ollama/Llama.cpp 本地 LLM + 本地 Embedding
Phase 10 🔮 知识图谱: 基于论文引用关系构建引用图谱，支持图谱问答
Phase 11 🔮 多用户: 用户认证、个人知识库隔离、共享库
Phase 12 🔮 API 服务: FastAPI 包装，支持外部系统调用
```

---

## 10. 部署与运维

### 10.1 环境要求

| 项目 | 最低要求 | 推荐 |
|------|----------|------|
| Python | 3.11+ | 3.12+ |
| 内存 | 4GB | 8GB+ |
| 磁盘 | 2GB (不含模型) | 10GB+ (含论文存储) |
| GPU | 不需要 (CPU 推理) | NVIDIA GPU (加速 CLIP) |
| 网络 | 需要 (API 调用) | 稳定连接 |

### 10.2 安装步骤

```bash
# 1. 克隆项目
git clone <repo-url>
cd "Multi-Modal Research RAG Assistant"

# 2. 创建虚拟环境
python -m venv .venv
source .venv/bin/activate  # Linux/macOS
# .venv\Scripts\activate   # Windows

# 3. 安装依赖
pip install -r requirements.txt

# 4. 配置环境变量
cp .env.example .env
# 编辑 .env，至少填入 OPENAI_API_KEY

# 5. 初始化数据库
python main.py init

# 6. 启动
python main.py ui
# 浏览器打开 http://localhost:8501
```

### 10.3 生产环境注意事项

1. **API 密钥安全**：`.env` 文件已在 `.gitignore` 中，确保不提交到版本控制
2. **数据备份**：定期备份三个目录：
   - `research_rag.db` (SQLite 数据库)
   - `data/chroma_text/` 和 `data/chroma_images/` (向量索引)
   - `storage/papers/` 和 `storage/images/` (原始文件)
3. **依赖版本锁定**：建议使用 `pip freeze > requirements-lock.txt` 锁定精确版本
4. **日志管理**：当前日志输出到 stdout，生产环境建议配置日志轮转

### 10.4 数据迁移

```
# 完整的项目数据包含三个部分：
cp research_rag.db           <目标机器>/   # SQLite 数据库
cp -r data/chroma_*/          <目标机器>/   # ChromaDB 向量索引
cp -r storage/                <目标机器>/   # PDF 和图像文件
```

### 10.5 CLI 命令参考

```bash
# 初始化数据库
python main.py init

# 搜索论文
python main.py search "transformer architecture" --max-results 10

# 摄入指定论文 (按 Arxiv ID)
python main.py ingest 1706.03762

# 启动 Web UI
python main.py ui

# 运行测试
python -m pytest tests/ -v
```

---

## 11. 扩展与定制指南

### 11.1 添加新的 LLM 提供商

以添加"本地 Ollama 模型"为例：

**Step 1**: 在 `config/llm_registry.py` 添加：
```python
class LLMProvider(Enum):
    OPENAI = "openai"
    CLAUDE = "claude"
    DEEPSEEK = "deepseek"
    OLLAMA = "ollama"  # 新增

PROVIDER_MODELS[LLMProvider.OLLAMA] = {
    "llama3", "mistral", "gemma2", "qwen2",
}
```

**Step 2**: 在 `generation/llm_factory.py` 添加分支：
```python
elif provider == "ollama":
    from langchain_ollama import ChatOllama
    return ChatOllama(
        model=model or "llama3",
        temperature=temperature,
    )
```

**Step 3**: 更新 `supports_vision()` 函数。

### 11.2 替换本地 Embedding 模型

修改 `embeddings/text_embedder.py`：
```python
from langchain_huggingface import HuggingFaceEmbeddings

def get_text_embedder():
    global _embedder
    if _embedder is None:
        _embedder = HuggingFaceEmbeddings(
            model_name="BAAI/bge-small-en-v1.5",  # 384维本地模型
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )
    return _embedder
```

同时需要调整 `vector_store.py` 中 `text_chunks` 集合的维度。

### 11.3 添加新的论文数据源

在 `ingestion/` 下新建文件（如 `pubmed_client.py`）：
```python
def search_pubmed(query, max_results):
    # 使用 Biopython Entrez API
    ...

def download_pubmed_paper(pubmed_id):
    # 下载全文 PDF
    ...
```

然后在 UI 的 `search_ingest.py` 中添加数据源选择器。

### 11.4 实现流式生成

在 `nodes.py` 的 `generate_answer` 中：
```python
def generate_answer(state: RAGState) -> dict:
    llm = create_llm(...)
    prompt = TEXT_RAG_PROMPT.format(...)

    # 改为流式调用
    full_response = ""
    for chunk in llm.stream(prompt):
        full_response += chunk.content
        # 通过回调或 yield 将 chunk 发送到 UI

    return {"answer": full_response}
```

需要配合 Streamlit 的 `st.write_stream()` 实现逐 token 显示。

### 11.5 添加 Agent 模式

在 `graph/` 下新增 `agent_nodes.py`：
```python
from langgraph.prebuilt import ToolNode

tools = [
    search_more_papers,    # 工具: 搜索更多论文
    get_paper_detail,       # 工具: 获取论文详情
    compare_papers,         # 工具: 对比两篇论文
    summarize_section,      # 工具: 总结某章节
]

def agent_decide(state):
    # LLM 决定是否需要调用工具
    ...

def agent_execute(state):
    # 执行工具调用
    ...
```

在 `builder.py` 中加入 Agent 循环逻辑。

### 11.6 编写测试

参考现有 `tests/test_chunker.py` 的模式：

```python
# tests/test_searcher.py
import pytest
from src.retrieval.searcher import search

def test_search_returns_results():
    results = search("transformer", k_text=3, mode="text_only")
    assert "text_results" in results
    assert len(results["text_results"]) > 0

def test_search_result_structure():
    results = search("attention", k_text=1, mode="text_only")
    r = results["text_results"][0]
    assert "content" in r
    assert "score" in r
    assert "paper_title" in r
```

---

## 附录 A: 文件清单与职责速查

| 文件路径 | 行数 | 职责 |
|----------|------|------|
| `main.py` | ~30 | CLI 入口，argparse 子命令 |
| `src/config/settings.py` | ~30 | Pydantic 配置模型，.env 加载 |
| `src/config/llm_registry.py` | ~30 | LLM 提供商和模型枚举 |
| `src/database/models.py` | ~105 | 5 个 SQLAlchemy ORM 模型 |
| `src/database/connection.py` | ~25 | SQLAlchemy 引擎和会话管理 |
| `src/database/repository.py` | ~145 | CRUD 函数集合 |
| `src/ingestion/arxiv_client.py` | ~50 | Arxiv API 交互 |
| `src/ingestion/semantic_scholar.py` | ~30 | Semantic Scholar API |
| `src/ingestion/pdf_parser.py` | ~128 | PDF 文本+图表提取 |
| `src/ingestion/chunker.py` | ~67 | 文本分块+章节分类 |
| `src/embeddings/text_embedder.py` | ~30 | OpenAI 文本嵌入 |
| `src/embeddings/image_embedder.py` | ~50 | CLIP 图像嵌入 |
| `src/embeddings/embed_pipeline.py` | ~60 | 嵌入管道编排 |
| `src/retrieval/vector_store.py` | ~79 | ChromaDB 双集合管理 |
| `src/retrieval/searcher.py` | ~73 | 多模态搜索编排 |
| `src/retrieval/reranker.py` | ~40 | Cross-encoder 重排序 |
| `src/generation/llm_factory.py` | ~51 | 多提供商 LLM 工厂 |
| `src/generation/prompts.py` | ~30 | RAG 提示模板 |
| `src/graph/state.py` | ~18 | RAGState TypedDict |
| `src/graph/nodes.py` | ~95 | 6 个图节点函数 |
| `src/graph/builder.py` | ~54 | StateGraph 构建+编译 |
| `src/ui/app.py` | ~20 | Streamlit 入口+导航 |
| `src/ui/pages/search_ingest.py` | ~50 | 搜索摄入页面 |
| `src/ui/pages/library.py` | ~70 | 论文库管理页面 |
| `src/ui/pages/chat.py` | ~147 | RAG 对话页面 |
| `src/ui/components/paper_card.py` | ~60 | 论文卡片组件 |
| `src/ui/components/chat_renderer.py` | ~35 | 消息渲染组件 |
| `src/ui/components/settings_panel.py` | ~45 | LLM 设置面板 |
| `src/utils/hashing.py` | ~15 | UUID v5 生成 |
| `src/utils/logging_config.py` | ~20 | 日志配置 |

**总计**: 约 1,600 行核心 Python 代码

## 附录 B: 核心概念速查

| 概念 | 一句话解释 |
|------|-----------|
| **RAG** | 检索增强生成：先检索相关文档，再让 LLM 基于检索结果生成回答 |
| **Embedding** | 将文本/图像转换为固定长度的浮点数向量 |
| **ChromaDB** | 本地向量数据库，支持 HNSW 近似最近邻搜索 |
| **CLIP** | OpenAI 的多模态模型，将图像和文本映射到同一向量空间 |
| **LangGraph** | LangChain 的图编排引擎，用于构建有状态的、支持条件路由的 AI 管线 |
| **StateGraph** | LangGraph 的核心抽象：节点+边+共享状态的有向图 |
| **MemorySaver** | LangGraph 的检查点组件，持久化图状态以支持多轮对话 |
| **Cross-encoder** | 同时编码 query 和 document 的模型，用于精排，比 bi-encoder 更准但更慢 |
| **RecursiveCharacterTextSplitter** | 按优先级递归尝试分隔符的文本分割器 |
| **PyMuPDF (fitz)** | 高性能 PDF 处理库，支持文本提取、图像提取、矢量图渲染 |
| **HNSW** | 分层可导航小世界图，ChromaDB 默认的近似最近邻索引算法 |

---

> 文档版本: 1.0<br>
> 生成日期: 2026-05-31<br>
> 适用项目版本: Multi-Modal Research RAG Assistant (current)
