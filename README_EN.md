# Multi-Modal Research RAG Assistant

[中文](README.md) | English

A local multimodal RAG assistant for research papers. It can search and ingest papers from ArXiv, import local PDFs, and answer questions over paper text, figures, and citations.

> This project is under active development. Issues, feature requests, and pull requests are welcome.

## Features

- **Paper ingestion**: Search ArXiv and ingest a paper's PDF with one action, or batch-import PDFs from a local inbox.
- **PDF parsing and indexing**: Extract searchable text and figures, then chunk, embed, and store them locally.
- **Hybrid text retrieval**: Combine vector retrieval with BM25 keyword retrieval, then rerank candidates with a local CrossEncoder.
- **Multimodal question answering**: Retrieve paper text and figures in text or multimodal mode, with source citations in answers.
- **Paper library management**: Browse ingested papers, text chunks, and figures; delete papers together with their related indexes.
- **Conversation memory**: Chat history is stored in SQLite. Recent complete turns and a rolling summary provide answer-generation context without changing the retrieval query.

## Architecture Overview

```text
ArXiv search / local PDFs
        |
        v
PDF parsing -> text chunking and figure extraction -> vector index, BM25 index, and SQLite
        |
        v
User question -> hybrid text retrieval -> reranking -> optional figure retrieval -> LLM answer with citations
```

Core components:

- `src/ui/`: Streamlit pages for Search & Ingest, Local Ingest, Library, and Chat.
- `src/ingestion/`: ArXiv downloads, local PDF import, PDF parsing, and chunking.
- `src/retrieval/`: Chroma vector retrieval, the BM25 index, and reranking.
- `src/graph/`: LangGraph orchestration for retrieval, context construction, and answer generation.
- `src/memory/`: Per-conversation recent-message and rolling-summary management.
- `src/database/`: SQLite persistence models through SQLAlchemy.

## Quick Start

### Prerequisites

- Python 3.11+
- At least one usable LLM API key
- Network access for LLM calls, ArXiv search, or first-time local model downloads

Multimodal figure retrieval depends on PyTorch, Transformers, and CLIP. The first run can also download local embedding and reranking models.

### Install

```powershell
git clone https://github.com/jams608/Multi-Modal-Research-RAG-Assistant.git
cd "Multi-Modal Research RAG Assistant"

python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Activate the virtual environment on Linux/macOS:

```bash
source .venv/bin/activate
```

### Configure

Create a local configuration file from the template:

```powershell
Copy-Item .env.example .env
```

Edit `.env` and configure at least one service for answer generation. For example:

```dotenv
OPENAI_API_KEY=your_openai_api_key
ANTHROPIC_API_KEY=your_anthropic_api_key
DEEPSEEK_API_KEY=your_deepseek_api_key
```

The default configuration uses OpenAI as the LLM provider. Data and model paths, the default model, and the embedding model can all be overridden in `.env`; see [`.env.example`](.env.example) for the complete set of fields.

### Initialize and Run

```powershell
python main.py init
python main.py ui
```

Open <http://127.0.0.1:8501> to use the interface. You can also run Streamlit directly:

```powershell
streamlit run src/ui/app.py
```

## Usage

### Ingest Papers

**ArXiv ingestion**

1. Open **Search & Ingest**.
2. Enter a search query and set the result count.
3. Choose a paper to ingest from the result cards.

The ingestion flow downloads the PDF, extracts text and figures, and builds local indexes. It also attempts to enrich citation-related metadata through Semantic Scholar; a failure in that step does not block ingestion.

**Local PDF ingestion**

1. Place PDFs in `storage/papers/inbox/`, or override the path with `LOCAL_PDF_INBOX_DIR` in `.env`.
2. Open **Local Ingest**, confirm the pending files, and start ingestion.
3. Successfully ingested files are archived. Duplicate or failed files remain available for inspection and retry.

Imported PDFs must contain extractable text. Scanned PDFs or files without searchable text are reported as failures.

### Chat with Your Papers

Select an LLM provider, model, and retrieval mode on the **Chat** page, then ask a question:

- **Text mode**: Retrieves paper text chunks with hybrid vector and BM25 retrieval, followed by reranking.
- **Multimodal mode**: Retrieves relevant figures in addition to text; the selected model must support visual input.

The Temperature control directly affects answer generation for the current chat. Conversation summaries retain an independent fixed temperature to keep them stable.

Answers display the paper excerpts and figures used as sources. Recent conversation turns and summaries are added only to the answer prompt for context; they are not used as new retrieval keywords.

### Command Line

```powershell
# Initialize the SQLite database and storage directories
python main.py init

# Search ArXiv
python main.py search "multimodal retrieval" --max-results 5

# Ingest a paper by ArXiv ID
python main.py ingest 1706.03762
```

## Data and Security Boundaries

This repository is reproducible source code, not a bundle of runtime data or downloaded models. The following files are generated locally and excluded through `.gitignore`:

- API keys and local configuration in `.env`
- Model weights in `models/`
- Chroma and BM25 indexes in `data/`
- PDFs, extracted figures, and parser-audit outputs in `storage/`
- The SQLite paper library and conversation data in `research_rag.db`

After a fresh clone, install dependencies, create `.env`, run `python main.py init`, and ingest papers again to rebuild local state. Do not commit API keys, PDFs, databases, model files, or other sensitive data.

## Testing

```powershell
python -m pytest tests -q
```

## Contributing

Report bugs, propose features, or discuss the user experience through Issues. Please include reproduction steps, expected behavior, actual behavior, runtime details, and any necessary redacted logs.

Before opening a pull request:

1. Create a clear, focused change from the latest target branch.
2. Add or update tests for behavioral changes and run relevant tests.
3. Explain the problem, solution, and verification result in the PR description.
4. Do not commit `.env` files, API keys, model weights, paper PDFs, databases, or generated indexes.

For security issues or credential exposure, do not place sensitive material in a public Issue. Remove or replace sensitive values before describing the affected scope.

## License

This project is released under the [MIT License](LICENSE).
