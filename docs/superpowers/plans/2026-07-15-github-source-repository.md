# GitHub Source Repository Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Publish a private GitHub repository that contains only reproducible project source and documentation.

**Architecture:** Git tracks source, tests, docs, and reproducibility metadata. Runtime assets are centrally excluded through `.gitignore`, and README explains how a clean checkout recreates them. The current empty `.git` directory is replaced by valid Git metadata before the initial commit.

**Tech Stack:** Git, GitHub CLI, Python, pytest, Markdown.

---

### Task 1: Define Safe Repository Boundaries

**Files:**
- Modify: `.gitignore`
- Modify: `.env.example`

- [ ] **Step 1: Replace `.gitignore` with runtime and tooling exclusions**

```gitignore
# Secrets and environment
.env
.env.*
!.env.example
.streamlit/secrets.toml

# Local models and application-generated data
models/
data/
storage/
research_rag.db
*.db
*.sqlite
*.sqlite3
tmp_chroma_test/

# Python tooling
__pycache__/
*.py[cod]
.mypy_cache/
.pytest_cache/
.coverage
htmlcov/
.venv/
venv/
*.egg-info/
dist/
build/

# IDE and operating system files
.vscode/
.idea/
.DS_Store
Thumbs.db
```

- [ ] **Step 2: Replace `.env.example` API values with placeholders**

```dotenv
OPENAI_API_KEY=your_openai_api_key
ANTHROPIC_API_KEY=your_anthropic_api_key
DEEPSEEK_API_KEY=your_deepseek_api_key
```

Keep the existing non-secret variables unchanged.

- [ ] **Step 3: Verify ignores and templates**

Run: `git check-ignore -v models data research_rag.db storage .venv .env`

Expected: every path is reported with its `.gitignore` rule.

Run: `rg -n "sk-[A-Za-z0-9_-]{12,}" .env.example`

Expected: no output and exit code 1.

- [ ] **Step 4: Commit boundary definitions**

```powershell
git add .gitignore .env.example
git commit -m "chore: define reproducible repository boundaries"
```

### Task 2: Document Clean-Checkout Setup

**Files:**
- Modify: `README.md`

- [ ] **Step 1: Add a local-runtime-assets note after environment setup**

```markdown
> Local model weights, vector indexes, downloaded papers, extracted images, and
> SQLite data are intentionally not versioned. Run `python main.py init` after
> installing dependencies, then ingest papers to recreate runtime data. Configure
> local model paths in `.env` when using local embedding models.
```

- [ ] **Step 2: Verify the setup text is present**

Run: `rg -n "intentionally not versioned|python main.py init" README.md`

Expected: both phrases are found once in the setup section.

- [ ] **Step 3: Commit setup documentation**

```powershell
git add README.md
git commit -m "docs: explain local runtime assets"
```

### Task 3: Initialize and Validate the Source Repository

**Files:**
- Create: `.gitattributes`

- [ ] **Step 1: Remove only the empty invalid Git directory and initialize Git**

```powershell
Remove-Item -LiteralPath .git -Recurse
git init --initial-branch=main
git config core.autocrlf true
```

Expected: `git status --short` succeeds and the branch is `main`.

- [ ] **Step 2: Add text normalization attributes**

```gitattributes
* text=auto
*.py text eol=lf
*.md text eol=lf
*.txt text eol=lf
```

- [ ] **Step 3: Stage source-only content and inspect the index**

```powershell
git add .
git status --short
git status --ignored --short
git diff --cached --check
git ls-files | Select-String -Pattern '^(models|data|storage|\.venv|research_rag\.db|\.env)$'
```

Expected: the index lists source, tests, documentation, and templates only; ignored output includes local models and generated data; the final command has no output.

- [ ] **Step 4: Scan staged content for credential-shaped values**

```powershell
git grep -n -E "(sk-[A-Za-z0-9_-]{12,}|AIza[0-9A-Za-z_-]{20,})" -- ':!docs/superpowers/'
```

Expected: no output and exit code 1. Redact any reported value before committing.

- [ ] **Step 5: Run focused verification**

```powershell
python -m pytest tests -q
```

Expected: tests pass, or failures are documented before the initial commit.

- [ ] **Step 6: Create the initial source commit**

```powershell
git add .
git commit -m "Initial commit"
```

Expected: one `main` commit with no model weights or local data.

### Task 4: Create and Push the Private Remote

**Files:**
- Modify: Git remote configuration only

- [ ] **Step 1: Confirm GitHub CLI authentication**

```powershell
gh auth status
```

Expected: an authenticated GitHub account with repository creation permission.

- [ ] **Step 2: Create a private repository and push `main`**

```powershell
gh repo create multi-modal-research-rag-assistant --private --source=. --remote=origin --push
```

Expected: GitHub prints the private repository URL and pushes `main`.

- [ ] **Step 3: Verify remote and privacy**

```powershell
git remote -v
gh repo view --json nameWithOwner,isPrivate,url,defaultBranchRef
```

Expected: `origin` points to the created repository, `isPrivate` is `true`, and the default branch is `main`.
