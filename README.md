# Multi-Modal Research RAG Assistant

中文 | [English](README_EN.md)

一个面向研究论文的本地多模态 RAG 助手。它支持从 ArXiv 检索并导入论文，也支持导入本地 PDF；随后可基于论文正文、图表和引用信息进行对话式问答。

> 本项目仍在持续迭代中。欢迎提交 Issue、功能建议和 Pull Request。

## 功能

- **论文导入**：搜索 ArXiv 后一键下载并导入 PDF，或从本地 PDF 收件箱批量导入。
- **PDF 解析与索引**：提取可搜索文本和图表，完成分块、向量化并写入本地存储。
- **混合文本检索**：结合向量检索和 BM25 关键词检索，再通过本地 CrossEncoder 重排序。
- **多模态问答**：可按文本模式或多模态模式检索论文内容和图表，并在回答中提供来源引用。
- **论文库管理**：查看已导入论文、文本块和图表，并支持删除论文及其关联索引。
- **会话记忆**：会话历史保存在 SQLite；近期完整对话和滚动摘要会作为回答生成的上下文，但不会改变检索查询。

## 架构概览

```text
ArXiv 搜索 / 本地 PDF
        |
        v
PDF 解析 -> 文本分块与图表提取 -> 向量索引、BM25 索引和 SQLite
        |
        v
用户提问 -> 混合文本检索 -> 重排序 -> 可选图表检索 -> LLM 生成带引用的回答
```

核心组件包括：

- `src/ui/`：Streamlit 界面，包括 Search & Ingest、Local Ingest、Library 和 Chat 页面。
- `src/ingestion/`：ArXiv 下载、本地 PDF 导入、PDF 解析和分块流程。
- `src/retrieval/`：Chroma 向量检索、BM25 索引和重排序。
- `src/graph/`：由 LangGraph 编排的检索、上下文构建和回答生成流程。
- `src/memory/`：按会话维护近期消息与滚动摘要。
- `src/database/`：SQLite 与 SQLAlchemy 持久化模型。

## 快速开始

### 环境要求

- Python 3.11+
- 至少一个可用的 LLM API Key
- 网络访问，用于调用 LLM、检索 ArXiv 或首次下载本地模型

多模态图表检索依赖 PyTorch、Transformers 和 CLIP；首次运行还可能下载本地嵌入与重排序模型。

### 安装

```powershell
git clone https://github.com/jams608/Multi-Modal-Research-RAG-Assistant.git
cd "Multi-Modal Research RAG Assistant"

python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Linux/macOS 激活虚拟环境：

```bash
source .venv/bin/activate
```

### 配置

从模板创建本地配置文件：

```powershell
Copy-Item .env.example .env
```

编辑 `.env`，至少配置一个用于生成回答的服务。例如：

```dotenv
OPENAI_API_KEY=your_openai_api_key
ANTHROPIC_API_KEY=your_anthropic_api_key
DEEPSEEK_API_KEY=your_deepseek_api_key
```

默认配置使用 OpenAI 作为 LLM 提供方。数据与模型路径、默认模型和嵌入模型均可在 `.env` 中覆盖，完整字段见 [`.env.example`](.env.example)。

### 初始化并启动

```powershell
python main.py init
python main.py ui
```

打开 <http://127.0.0.1:8501> 使用界面。也可以直接运行：

```powershell
streamlit run src/ui/app.py
```

## 使用方式

### 导入论文

**ArXiv 导入**

1. 打开 **Search & Ingest**。
2. 输入检索关键词并设置结果数量。
3. 在结果卡片中选择要导入的论文。

导入流程会下载 PDF，提取文本和图表，并建立本地索引。导入期间还会尝试通过 Semantic Scholar 补充论文引用相关的元数据；该步骤失败不会阻断导入。

**本地 PDF 导入**

1. 将 PDF 放入 `storage/papers/inbox/`，或在 `.env` 中通过 `LOCAL_PDF_INBOX_DIR` 覆盖该路径。
2. 打开 **Local Ingest**，确认待处理文件后选择导入。
3. 成功导入的文件会归档；重复或解析失败的文件会保留，以便检查后重试。

导入的 PDF 需要包含可提取的文本。扫描件或无可搜索文本的 PDF 会报告失败。

### 与论文对话

在 **Chat** 页面选择 LLM 提供方、模型和检索模式后提问：

- **文本模式**：检索论文文本块，使用向量与 BM25 混合检索并重排序。
- **多模态模式**：在文本检索基础上检索相关图表；所选模型需要支持视觉输入。

Temperature 控件会直接影响当前问答的生成温度；会话摘要仍使用独立的固定温度，以保持摘要稳定。

回答会显示使用的论文片段和图表来源。会话的最近对话与摘要仅被加入回答提示词，用于理解上下文，不会作为新的检索关键词。

### 命令行

```powershell
# 初始化 SQLite 数据库和存储目录
python main.py init

# 搜索 ArXiv
python main.py search "multimodal retrieval" --max-results 5

# 按 ArXiv ID 导入论文
python main.py ingest 1706.03762
```

## 数据与安全边界

本仓库是可复现的源代码仓库，不包含运行时数据或下载的模型。以下内容会在本地生成，且已由 `.gitignore` 排除：

- `.env` 中的 API Key 和本地配置
- `models/` 中的模型权重
- `data/` 中的 Chroma 与 BM25 索引
- `storage/` 中的 PDF、提取图表和解析审计结果
- `research_rag.db` 中的 SQLite 论文库与会话数据

全新克隆后，请安装依赖、创建 `.env`、运行 `python main.py init`，再重新导入论文以重建本地运行状态。请勿提交 API Key、PDF、数据库、模型文件或其他敏感数据。

## 测试

```powershell
python -m pytest tests -q
```

## 贡献

欢迎通过 Issue 报告缺陷、提出功能建议或讨论使用体验。提交 Issue 时，请提供复现步骤、预期行为、实际行为、运行环境和必要的脱敏日志。

提交 Pull Request 前，请：

1. 基于最新的目标分支创建清晰、聚焦的改动。
2. 为行为改动补充或更新测试，并运行相关测试。
3. 在 PR 描述中说明问题、解决方案和验证结果。
4. 不要提交 `.env`、API Key、模型权重、论文 PDF、数据库或生成的索引。

涉及安全问题或凭据泄露时，请不要在公开 Issue 中暴露敏感信息；先移除或替换敏感值，再说明影响范围。

## 许可证

本项目采用 [MIT License](LICENSE) 开源。
