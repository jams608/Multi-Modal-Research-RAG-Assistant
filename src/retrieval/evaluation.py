from __future__ import annotations

import argparse
import hashlib
import json
import sqlite3
import statistics
import time
from pathlib import Path
from typing import Any

from src.config.settings import settings
from src.retrieval.searcher import _search_text


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ASSET_DIR = REPO_ROOT / "storage" / "evaluation" / "hyperloop" / "v1.0"
DEFAULT_DATASET = DEFAULT_ASSET_DIR / "hyperloop_rag_eval_200.jsonl"
DEFAULT_MANIFEST = DEFAULT_ASSET_DIR / "paper_manifest.json"
DEFAULT_OUTPUT_DIR = (
    REPO_ROOT / "storage" / "evaluation" / "reports" / "candidate_baseline"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate the retrieval candidate pool without reranking."
    )
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--candidate-k", type=int, default=30)
    parser.add_argument("--ks", type=int, nargs="+", default=[1, 3, 5, 10, 30])
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Evaluate only the first N records; 0 evaluates the complete dataset.",
    )
    return parser.parse_args()


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8-sig") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not row.get("question_id"):
                raise ValueError(f"Line {line_number} has no question_id.")
            rows.append(row)
    return rows


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def resolve_paper_labels(manifest_path: Path) -> dict[str, str]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    labels_by_hash = {
        item["sha256"].lower(): item["label"] for item in manifest["papers"]
    }
    database_path = Path(settings.sqlite_db_path)
    if not database_path.is_absolute():
        database_path = REPO_ROOT / database_path

    resolved: dict[str, str] = {}
    connection = sqlite3.connect(database_path)
    connection.row_factory = sqlite3.Row
    try:
        papers = connection.execute(
            "SELECT id, arxiv_id, pdf_path FROM papers"
        ).fetchall()
    finally:
        connection.close()

    for paper in papers:
        digest = _paper_digest(paper["arxiv_id"], paper["pdf_path"])
        if not digest:
            continue
        matching_hashes = [
            full_hash for full_hash in labels_by_hash if full_hash.startswith(digest)
        ]
        if len(matching_hashes) == 1:
            resolved[paper["id"]] = labels_by_hash[matching_hashes[0]]
    return resolved


def _paper_digest(arxiv_id: str | None, pdf_path: str | None) -> str:
    if arxiv_id and arxiv_id.startswith("local-"):
        return arxiv_id.removeprefix("local-").lower()
    if pdf_path:
        path = Path(pdf_path)
        if path.is_file():
            return file_sha256(path)
    return ""


def score_ranking(
    row: dict[str, Any],
    results: list[dict[str, Any]],
    k: int,
) -> dict[str, float]:
    expected_papers = set(row["relevant_papers"])
    expected_pages = {
        (paper_label, int(page))
        for paper_label, pages in row["relevant_pages"].items()
        for page in pages
    }
    top_results = results[:k]
    retrieved_papers = {
        result["paper_label"]
        for result in top_results
        if result["paper_label"] != "UNKNOWN"
    }
    retrieved_pages = {
        (result["paper_label"], int(result["page_number"]))
        for result in top_results
        if result["paper_label"] != "UNKNOWN"
        and result.get("page_number") is not None
    }
    paper_intersection = expected_papers & retrieved_papers
    page_intersection = expected_pages & retrieved_pages
    return {
        "paper_any_hit": float(bool(paper_intersection)),
        "paper_all_hit": float(expected_papers <= retrieved_papers),
        "paper_recall": len(paper_intersection) / len(expected_papers),
        "page_any_hit": float(bool(page_intersection)),
        "page_recall": (
            len(page_intersection) / len(expected_pages) if expected_pages else 0.0
        ),
        "paper_mrr": reciprocal_rank(
            expected_papers,
            expected_pages,
            top_results,
            require_page=False,
        ),
        "page_mrr": reciprocal_rank(
            expected_papers,
            expected_pages,
            top_results,
            require_page=True,
        ),
    }


def reciprocal_rank(
    expected_papers: set[str],
    expected_pages: set[tuple[str, int]],
    results: list[dict[str, Any]],
    require_page: bool,
) -> float:
    for rank, result in enumerate(results, 1):
        paper_label = result["paper_label"]
        if require_page:
            page_number = result.get("page_number")
            matched = (
                page_number is not None
                and (paper_label, int(page_number)) in expected_pages
            )
        else:
            matched = paper_label in expected_papers
        if matched:
            return 1.0 / rank
    return 0.0


def aggregate(
    details: list[dict[str, Any]],
    ks: list[int],
    annotation_status: str | None = None,
) -> dict[str, Any]:
    selected = [
        item
        for item in details
        if item["answerable"]
        and (
            annotation_status is None
            or item["annotation_status"] == annotation_status
        )
    ]
    if not selected:
        return {"questions": 0, "at_k": {}}

    metrics: dict[str, dict[str, float]] = {}
    for k in ks:
        key = str(k)
        names = selected[0]["metrics"][key].keys()
        metrics[key] = {
            name: round(
                sum(item["metrics"][key][name] for item in selected)
                / len(selected),
                6,
            )
            for name in names
        }
    return {"questions": len(selected), "at_k": metrics}


def public_result(
    result: dict[str, Any],
    paper_id_to_label: dict[str, str],
) -> dict[str, Any]:
    return {
        "embedding_id": result.get("embedding_id"),
        "paper_id": result.get("paper_id"),
        "paper_label": paper_id_to_label.get(
            result.get("paper_id", ""), "UNKNOWN"
        ),
        "page_number": result.get("page_number"),
        "chunk_index": result.get("chunk_index"),
        "score": result.get("score"),
    }


def percentile(values: list[float], fraction: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = round((len(ordered) - 1) * fraction)
    return ordered[index]


def evaluate(args: argparse.Namespace) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    rows = load_jsonl(args.dataset)
    if args.limit:
        rows = rows[: args.limit]
    ks = sorted(set(args.ks))
    if min(ks) < 1 or args.candidate_k < max(ks):
        raise ValueError("candidate-k must be at least the largest positive K.")

    paper_id_to_label = resolve_paper_labels(args.manifest)
    details: list[dict[str, Any]] = []
    latencies: list[float] = []
    for index, row in enumerate(rows, 1):
        started = time.perf_counter()
        raw_results = _search_text(row["question"], k=args.candidate_k)
        latencies.append(time.perf_counter() - started)
        results = [
            public_result(result, paper_id_to_label) for result in raw_results
        ]
        item = {
            "question_id": row["question_id"],
            "question": row["question"],
            "answerable": bool(row["answerable"]),
            "annotation_status": row["annotation_status"],
            "relevant_papers": row["relevant_papers"],
            "relevant_pages": row["relevant_pages"],
            "metrics": {},
            "results": results,
        }
        if row["answerable"]:
            item["metrics"] = {
                str(k): score_ranking(row, results, k) for k in ks
            }
        details.append(item)
        if index == 1 or index % 25 == 0 or index == len(rows):
            print(f"Retrieved {index}/{len(rows)} questions.", flush=True)

    summary = {
        "records": len(rows),
        "answerable_records": sum(bool(row["answerable"]) for row in rows),
        "candidate_k": args.candidate_k,
        "ks": ks,
        "resolved_papers": len(paper_id_to_label),
        "all_answerable": aggregate(details, ks),
        "human_verified": aggregate(details, ks, "human_verified"),
        "latency_seconds": {
            "median": round(statistics.median(latencies), 6),
            "p95": round(percentile(latencies, 0.95), 6),
        },
    }
    return summary, details


def write_report(
    output_dir: Path,
    summary: dict[str, Any],
    details: list[dict[str, Any]],
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    with (output_dir / "details.jsonl").open("w", encoding="utf-8") as handle:
        for item in details:
            handle.write(json.dumps(item, ensure_ascii=False) + "\n")


def main() -> None:
    args = parse_args()
    summary, details = evaluate(args)
    write_report(args.output_dir, summary, details)
    print(f"Summary: {args.output_dir / 'summary.json'}")
    print(f"Details: {args.output_dir / 'details.jsonl'}")


if __name__ == "__main__":
    main()
