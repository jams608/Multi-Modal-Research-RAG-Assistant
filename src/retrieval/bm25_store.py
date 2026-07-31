from __future__ import annotations

import json
import re
from pathlib import Path

import jieba
from rank_bm25 import BM25Okapi


_CHINESE_PATTERN = re.compile(r"[\u4e00-\u9fff]")
_ENGLISH_PATTERN = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    """Tokenize Chinese text with jieba and English text by lowercase word."""
    if _CHINESE_PATTERN.search(text):
        return [token.strip().lower() for token in jieba.lcut(text) if token.strip()]
    return _ENGLISH_PATTERN.findall(text.lower())


class BM25Store:
    def __init__(self, index_path: str | Path):
        self.index_path = Path(index_path)
        self._chunks = self._load_chunks()
        self._bm25: BM25Okapi | None = None
        self._rebuild()

    def upsert(self, chunks: list[dict]) -> None:
        entries = {chunk["chunk_id"]: chunk for chunk in self._chunks}
        entries.update(
            {
                chunk["chunk_id"]: {
                    "chunk_id": chunk["chunk_id"],
                    "paper_id": chunk["paper_id"],
                    "content": chunk["content"],
                }
                for chunk in chunks
            }
        )
        self._chunks = list(entries.values())
        self._persist()
        self._rebuild()

    def search(self, query: str, k: int) -> list[dict]:
        query_tokens = tokenize(query)
        if not self._bm25 or not query_tokens or k <= 0:
            return []

        scores = self._bm25.get_scores(query_tokens)
        results = [
            {"chunk_id": chunk["chunk_id"], "score": float(score)}
            for chunk, score in zip(self._chunks, scores)
            if set(query_tokens).intersection(tokenize(chunk["content"]))
        ]
        return sorted(results, key=lambda item: (-item["score"], item["chunk_id"]))[:k]

    def delete_paper(self, paper_id: str) -> None:
        self._chunks = [chunk for chunk in self._chunks if chunk["paper_id"] != paper_id]
        self._persist()
        self._rebuild()

    def replace_paper(self, paper_id: str, chunks: list[dict]) -> None:
        """Atomically replace all BM25 entries for one paper."""
        retained = [
            chunk for chunk in self._chunks if chunk["paper_id"] != paper_id
        ]
        replacements = [
            {
                "chunk_id": chunk["chunk_id"],
                "paper_id": paper_id,
                "content": chunk["content"],
            }
            for chunk in chunks
        ]
        self._chunks = retained + replacements
        self._persist()
        self._rebuild()

    def _load_chunks(self) -> list[dict]:
        if not self.index_path.exists():
            return []
        data = json.loads(self.index_path.read_text(encoding="utf-8"))
        return data.get("chunks", [])

    def _persist(self) -> None:
        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        temporary_path = self.index_path.with_suffix(f"{self.index_path.suffix}.tmp")
        temporary_path.write_text(
            json.dumps({"chunks": self._chunks}, ensure_ascii=False), encoding="utf-8"
        )
        temporary_path.replace(self.index_path)

    def _rebuild(self) -> None:
        tokenized_chunks = [tokenize(chunk["content"]) for chunk in self._chunks]
        self._bm25 = BM25Okapi(tokenized_chunks) if tokenized_chunks else None
