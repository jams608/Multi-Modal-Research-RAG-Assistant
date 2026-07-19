# Git 与 GitHub 规范上传指南

本文适用于本项目的首次上传和后续日常开发。命令以 Windows PowerShell 为例。

## 1. 开始前确认仓库来源

如果项目是通过 `git clone` 获取的，目录中应存在 `.git`，可以直接在功能分支中开发。如果项目来自 ZIP 压缩包，则不包含提交历史；共同开发时应优先克隆团队远程仓库，再把修改迁移到克隆目录，避免建立两套互不兼容的历史。

本项目的本地运行数据不应提交，包括：

- API Key 和 `.env`
- `research_rag.db`、其他 SQLite 数据库
- `data/` 中的 Chroma 向量库
- `storage/` 中的本地 PDF、图片和图注索引
- `models/` 中的 BGE-M3、CLIP 等模型文件
- `.venv/` 虚拟环境
- `.idea/`、`.vscode/` 等个人 IDE 配置
- 日志和临时文件

这些内容已经由项目根目录的 `.gitignore` 排除。

## 2. 安装并配置 Git

从 Git 官方网站安装 Git for Windows：<https://git-scm.com/download/win>

安装后关闭并重新打开 PowerShell，然后验证：

```powershell
git --version
```

首次使用 Git 时配置提交者身份。这里应填写你希望显示在提交历史中的姓名和邮箱：

```powershell
git config --global user.name "你的姓名或GitHub用户名"
git config --global user.email "你的GitHub邮箱"
git config --global init.defaultBranch main
```

检查配置：

```powershell
git config --global --list
```

不要把 GitHub Token、API Key 或密码写进 Git 配置、远程仓库 URL、提交信息或代码文件。

## 3. 选择正确的仓库建立方式

### 方案 A：建立自己的新仓库

如果目标是发布自己的项目版本，可以直接在当前目录初始化：

```powershell
cd F:\Multi-Modal-Research-RAG-Assistant-main
git init
git branch -M main
```

### 方案 B：保留原项目的完整提交历史

如果本项目来自其他 GitHub 仓库，并且你希望保留作者历史、以后同步上游或提交 Pull Request，不要直接把解压目录当作新仓库。

规范做法是：

1. 在 GitHub 上 Fork 原仓库。
2. 使用 `git clone` 克隆你的 Fork。
3. 将当前修改过的源码文件复制到克隆目录。
4. 在功能分支提交，再通过 Pull Request 合并。

```powershell
git clone https://github.com/你的用户名/仓库名.git
cd 仓库名
git switch -c feat/local-pdf-libraries
```

如果只是个人项目且不需要上游历史，使用方案 A 即可。

## 4. 提交前检查

初始化后先查看状态，不要立即提交：

```powershell
git status --short
```

检查重要本地文件是否确实被忽略：

```powershell
git check-ignore -v .env
git check-ignore -v research_rag.db
git check-ignore -v storage
git check-ignore -v data
git check-ignore -v models
git check-ignore -v .venv
```

如果 `.env` 不存在，第一条可能不输出，这是正常的。其他已经存在的本地目录应显示对应的 `.gitignore` 规则。

预览 `git add` 将包含哪些文件：

```powershell
git add --dry-run .
```

预览中不应出现：

```text
.env
research_rag.db
storage/...
data/...
models/...
.venv/...
.idea/...
任何本地论文 PDF
```

可以用以下命令只列出可能含有凭据的文件名，不直接打印凭据内容：

```powershell
rg -l -i "api[_-]?key|secret|token|password|sk-[a-z0-9]" `
  -g "*.py" -g "*.toml" -g "*.yaml" -g "*.yml" -g "*.json" -g "*.md" -g "*.example"
```

出现 `.env.example` 或配置字段名并不一定是泄漏；必须打开文件确认里面只有占位符，不能有真实 Key。

## 5. 创建规范提交

首次完整提交可以执行：

```powershell
git add .
git diff --cached --stat
git diff --cached
```

必须先阅读暂存区差异，再提交。推荐使用 Conventional Commits 风格：

```powershell
git commit -m "feat(rag): add secure local PDF libraries" `
  -m "Add ephemeral UI credentials, local PDF ingestion, per-chat library selection, scoped vector retrieval, and database migration."
```

常用提交类型：

- `feat`：新增用户功能
- `fix`：修复问题
- `docs`：只修改文档
- `test`：增加或修改测试
- `refactor`：不改变行为的代码重构
- `chore`：构建、依赖和维护工作

一个专业提交应该满足：

- 只完成一个明确目的
- 提交信息说明“为什么/提供什么能力”，而不是简单写 `update`
- 不包含密钥、本地数据、调试输出和无关格式化
- 提交前至少完成语法、测试或启动验证

## 6. 创建 GitHub 远程仓库并上传

在 GitHub 创建一个空仓库。首次推送本地已有项目时，不要让 GitHub 自动生成 README、`.gitignore` 或 License，以避免不必要的首次合并冲突。

然后在 PowerShell 中执行：

```powershell
git remote add origin https://github.com/你的用户名/你的仓库名.git
git remote -v
git push -u origin main
```

不要把 Token 写成下面这种形式：

```text
https://TOKEN@github.com/user/repo.git
```

应使用 Git Credential Manager 或 GitHub 提供的浏览器登录流程。

上传完成后，在 GitHub 网页再次检查仓库根目录，确认不存在数据库、论文、模型、向量文件或 API Key。

## 7. 后续专业开发流程

不要长期直接在 `main` 上开发。每个功能建立独立分支：

```powershell
git switch main
git pull --ff-only
git switch -c feat/功能短名称
```

开发完成后：

```powershell
git status --short
git add --dry-run .
git add 需要提交的文件
git diff --cached
git commit -m "feat(scope): concise description"
git push -u origin feat/功能短名称
```

然后在 GitHub 创建 Pull Request，说明：

- 背景和目标
- 具体改动
- 验证方式
- 数据库或配置迁移
- 已知限制

合并前保持提交可读、测试通过，并请其他开发者 Review。个人项目也建议坚持这一流程，它能帮助你形成专业工程习惯。

## 8. 常见错误处理

### `git` 不是命令

安装 Git 后重启 PowerShell。如果仍然失败，检查 Git 是否加入 PATH。

### 错误提交了本地文件，但还没有 commit

```powershell
git restore --staged 文件路径
```

确认 `.gitignore` 已覆盖该文件，再重新暂存。

### 文件已经 commit，但还没有 push

先用新的修复提交从 Git 索引移除文件，不要直接删除本地数据：

```powershell
git rm --cached 文件路径
git commit -m "chore: stop tracking local data"
```

### API Key 曾经进入 commit

仅从最新文件删除是不够的，因为 Key 仍存在于历史记录中。应立即：

1. 在服务商控制台撤销并重新生成 Key。
2. 停止推送包含旧 Key 的提交。
3. 使用专业历史清理工具移除敏感内容。
4. 再次检查所有分支和标签。

撤销 Key 永远是第一步，因为无法保证已经泄漏的 Key 没有被复制。
