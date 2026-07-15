# GitHub Reproducible Source Repository Design

## Goal

Publish this project to a private GitHub repository as a reproducible source
repository. The repository must contain the source code, tests, documentation,
dependency manifest, and a safe configuration template. It must not contain
credentials, downloaded model weights, local vector indexes, local databases,
downloaded papers, extracted images, virtual environments, or tool caches.

## Repository Contents

Tracked content:

- Application source under `src/` and `main.py`.
- Tests, `requirements.txt`, README, and technical documentation.
- A sanitized `.env.example` with placeholder API-key values only.
- Empty-directory placeholders where needed to document runtime-created paths.

Ignored content:

- `.env` and Streamlit secret files.
- `models/`, including BGE and CLIP weights.
- `data/` ChromaDB persistence, `research_rag.db`, and temporary Chroma data.
- Downloaded PDFs, extracted images, logs, caches, Python virtual environments,
  build outputs, coverage output, and editor-specific files.

## Workflow

1. Replace the empty `.git` directory with a valid Git repository.
2. Update ignore rules and configuration examples without deleting local files.
3. Verify that the staged files contain no sensitive configuration or runtime
   artifacts and that the project can still be installed from `requirements.txt`.
4. Create an initial commit on `main`.
5. Create a private GitHub repository, add it as `origin`, and push `main`.

## Error Handling

- If GitHub CLI authentication is unavailable, leave the local commit ready and
  provide the exact remote setup command after the user creates the private
  repository in GitHub.
- If secret scanning finds a credential outside `.env`, stop before committing
  and redact it.
- If a required runtime directory is ignored, document how the application
  recreates it during initialization rather than committing generated files.

## Verification

- `git status --ignored` confirms models and generated data are ignored.
- `git diff --cached --check` confirms a clean staged diff.
- A dependency/install or targeted test check verifies the source tree remains
  usable without the ignored artifacts.
- The remote repository is private and its default branch contains the initial
  commit.
