# Changelog

本项目的重要变更记录在此文件中。格式参考 Keep a Changelog，提交信息建议遵循 Conventional Commits。

## [Unreleased] - 2026-07-18

### Added

- 接入两阶段文本检索：BGE-M3/Chroma 召回候选后，由 CrossEncoder Reranker 重排到最终 Top K。
- 在 Chat 侧栏增加 Reranker 开关和候选数量设置，并在引用中展示向量分数与重排分数。
- 增加 Reranker 加载或执行失败时的向量排序降级机制及 UI 提示。
- 增加 Reranker 调用、关闭、失败降级和图片模式隔离的自动化测试。
- 在 Streamlit UI 中增加会话级 API Key 输入、预设模型选择和自定义模型 ID。
- 增加“Clear session credentials”按钮，可主动清除当前 UI 会话中的凭据和模型偏好。
- 增加本地 PDF 批量上传入口，与 arXiv 论文共用同一套解析、切块、向量化和入库流程。
- 增加逻辑论文库（Library）数据模型，支持创建多个研究方向的论文库。
- 支持在摄入 arXiv 或本地 PDF 前选择目标论文库。
- 支持为每个聊天会话单独选择并保存论文库。
- 在 Library 页面增加论文库筛选、索引状态显示和“Rebuild index”操作。
- 增加旧数据库的自动迁移逻辑，将既有论文和聊天归入 `Default Library`。
- 为本地上传 PDF 增加格式校验、元数据读取、稳定 ID 和按论文库存储目录。
- 增加本地解析审计输出，包括原始页面、清洗页面、最终 chunks、JSON 数据和质量报告。
- 增加布局解析、字符清洗、结构化切块、回退机制和审计文件的自动化测试。

### Changed

- 将 PDF 摄入逻辑集中到统一管线，避免 arXiv 与本地上传使用不同处理流程。
- 文本块、图注和图片的 Chroma 元数据现在包含 `library_id`。
- RAG 查询仅检索当前聊天所选论文库中的向量，缩小候选范围并减少跨研究方向干扰。
- 新建聊天不再把真实 LLM Provider 和模型名称写入 SQLite，仅保存会话占位值。
- Temperature 设置现在会真实传递给 LLM 工厂。
- `.gitignore` 增加本地 PDF 和运行日志保护。
- PDF 文本摄取改用 PyMuPDF4LLM 布局感知解析，恢复双栏阅读顺序并关闭页眉页脚。
- 文本切块改为基于 Markdown 章节、完整段落和 BGE tokenizer 的 token 感知组块，重叠仅保留完整语义单元。

### Security

- UI 中输入的 API Key 不写入 `.env`、SQLite、LangGraph State 或 ChromaDB。
- API Key 仅保存在当前 Streamlit 会话内；每次图调用结束后，运行时凭据立即从临时凭据区移除。
- 停止 Streamlit 服务后，进程内的 API Key 和模型选择随进程内存释放。
- `.env`、Streamlit secrets、数据库、向量库、本地模型、PDF、IDE 配置和虚拟环境均被 Git 忽略。

### Fixed

- 修复 PDF 连字、软连字符、控制字符和 Unicode replacement character 对检索文本的污染。
- 过滤首页 Citation、Academic Editor、收稿日期、版权声明等出版商侧栏信息。
- 修复 Abstract、Introduction、Methods、Results、Discussion 和 Conclusion 等章节无法可靠进入 chunk 元数据的问题。
- Fixed fresh-clone PDF ingestion failing when the optional local BGE-M3 directory is absent; the embedder now reuses the Hugging Face cache or downloads the configured model.
- 修复 UI Temperature 滑块此前未接入模型调用的问题。
- 防止新摄入流程对同一论文重复创建文本块和向量记录。
- 修复聊天页在数据库提交后访问已过期 Library ORM 对象导致的 `DetachedInstanceError`。
- 空论文库查询现在直接返回空结果，不再无意义地加载嵌入模型。

### Migration notes

- 旧数据库会在首次启动时自动增加 `libraries`、`papers.library_id` 和 `conversations.library_id`。
- 既有论文会被分配到 `Default Library`，不会删除原 PDF、文本块或聊天消息。
- 旧文本块若没有向量索引，需要在 Library 页面点击 `Rebuild index`。
- 同一个本地 PDF 可以分别上传到不同论文库；同一个 arXiv ID 当前只允许归入一个论文库。

### Validation

- 通过全部 Python 源文件 AST 语法检查。
- 通过本地 PDF 格式、元数据、稳定 ID 和隔离存储测试。
- 通过 Chroma `library_id` 过滤、空论文库快速返回和向量元数据测试。
- 通过每聊天论文库持久化测试。
- 通过 Search & Ingest、Library、Chat 三个 Streamlit 页面自动渲染测试。
- 完整 Streamlit 启动检查返回 HTTP 200。
