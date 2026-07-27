import argparse
import sys
from src.utils.logging_config import setup_logging


def streamlit_ui_argv() -> list[str]:
    return [
        "streamlit",
        "run",
        "src/ui/app.py",
        "--server.address",
        "127.0.0.1",
    ]


def main() -> None:
    setup_logging()
    parser = argparse.ArgumentParser(description="Multi-Modal Research RAG Assistant")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # ui command
    subparsers.add_parser("ui", help="Launch Streamlit UI")

    # init command
    subparsers.add_parser("init", help="Initialize database and storage directories")

    # search command
    search_parser = subparsers.add_parser("search", help="Search Arxiv for papers")
    search_parser.add_argument("query", help="Search query")
    search_parser.add_argument("--max-results", type=int, default=10, help="Max results")

    # ingest command
    ingest_parser = subparsers.add_parser("ingest", help="Ingest a paper by arxiv ID")
    ingest_parser.add_argument("arxiv_id", help="Arxiv paper ID")

    # chat command (text-only CLI chat)
    chat_parser = subparsers.add_parser("chat", help="Start CLI chat session")
    chat_parser.add_argument("--provider", default=None, help="LLM provider")
    chat_parser.add_argument("--model", default=None, help="LLM model")

    args = parser.parse_args()

    if args.command == "ui":
        from streamlit.web import cli as stcli

        sys.argv = streamlit_ui_argv()
        sys.exit(stcli.main())

    elif args.command == "init":
        from src.database.connection import init_db

        init_db()
        print("Database initialized successfully.")

    elif args.command == "search":
        from src.ingestion.arxiv_client import search_arxiv

        results = search_arxiv(args.query, max_results=args.max_results)
        for i, r in enumerate(results, 1):
            print(f"{i}. {r['title']}")
            print(f"   Authors: {', '.join(r['authors'])}")
            print(f"   Arxiv ID: {r['arxiv_id']}")
            print(f"   Published: {r['published_date']}")
            print(f"   {r['source_url']}")
            print()

    elif args.command == "ingest":
        from src.database.connection import get_session, init_db
        from src.ingestion.arxiv_client import search_by_id, download_pdf
        from src.ingestion.pdf_parser import extract_text
        from src.ingestion.chunker import chunk_text
        from src.database.repository import add_paper, add_chunks_bulk
        from src.utils.hashing import generate_id

        init_db()
        session = get_session()
        try:
            meta = search_by_id(args.arxiv_id)
            pdf_path = download_pdf(meta["arxiv_id"], meta["pdf_url"])
            meta["pdf_path"] = pdf_path
            meta["id"] = generate_id(meta["arxiv_id"])
            paper = add_paper(session, meta)
            print(f"Ingested paper: {paper.title}")
            page_chunks = extract_text(pdf_path)
            chunks = chunk_text(page_chunks, paper_id=paper.id)
            if chunks:
                add_chunks_bulk(session, chunks)
                print(f"  Created {len(chunks)} text chunks")
        finally:
            session.close()

    elif args.command == "chat":
        print("Chat mode: launching Streamlit UI instead for full chat experience.")
        from streamlit.web import cli as stcli

        sys.argv = streamlit_ui_argv()
        sys.exit(stcli.main())

    else:
        parser.print_help()


if __name__ == "__main__":
    main()
