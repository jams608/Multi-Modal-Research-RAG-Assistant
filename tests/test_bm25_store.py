from types import SimpleNamespace

from src.embeddings import embed_pipeline
from src.retrieval import searcher
from src.retrieval import vector_store
from src.retrieval.bm25_store import BM25Store, tokenize


def test_tokenize_uses_english_words_and_jieba_for_chinese():
    assert tokenize("Contrastive-Learning, 2024!") == [
        "contrastive",
        "learning",
        "2024",
    ]
    assert tokenize("对比学习模型") == ["对比", "学习", "模型"]


def test_store_persists_searches_and_deletes_paper(tmp_path):
    path = tmp_path / "bm25_index.json"
    store = BM25Store(path)
    store.upsert(
        [
            {
                "chunk_id": "chunk-1",
                "paper_id": "paper-a",
                "content": "contrastive learning improves retrieval",
            },
            {
                "chunk_id": "chunk-2",
                "paper_id": "paper-b",
                "content": "graph neural networks model relations",
            },
        ]
    )

    assert store.search("contrastive retrieval", k=10)[0]["chunk_id"] == "chunk-1"
    assert BM25Store(path).search("graph neural", k=1)[0]["chunk_id"] == "chunk-2"

    store.delete_paper("paper-a")

    assert BM25Store(path).search("contrastive", k=10) == []


def test_replace_paper_removes_stale_chunks_and_keeps_other_papers(tmp_path):
    path = tmp_path / "bm25_index.json"
    store = BM25Store(path)
    store.upsert(
        [
            {"chunk_id": "old", "paper_id": "paper-a", "content": "old term"},
            {"chunk_id": "keep", "paper_id": "paper-b", "content": "keep term"},
        ]
    )

    store.replace_paper(
        "paper-a",
        [{"chunk_id": "new", "paper_id": "paper-a", "content": "new term"}],
    )

    reloaded = BM25Store(path)
    assert reloaded.search("old", k=10) == []
    assert reloaded.search("new", k=10)[0]["chunk_id"] == "new"
    assert reloaded.search("keep", k=10)[0]["chunk_id"] == "keep"


def test_process_paper_text_adds_persisted_chunks_to_bm25(monkeypatch):
    recorded = []
    stored = SimpleNamespace(
        id="chunk-1",
        paper_id="paper-1",
        content="retrieval text",
        chunk_index=0,
        section_title="",
        chunk_type="general",
        embedding_id=None,
    )

    class FakeSession:
        def commit(self):
            pass

        def close(self):
            pass

    class FakeBM25Store:
        def __init__(self, index_path):
            pass

        def replace_paper(self, paper_id, chunks):
            assert paper_id == "paper-1"
            recorded.extend(chunks)

    monkeypatch.setattr(embed_pipeline, "get_session", lambda: FakeSession())
    monkeypatch.setattr(
        embed_pipeline, "add_chunks_bulk", lambda session, chunks: [stored]
    )
    monkeypatch.setattr(embed_pipeline, "embed_texts", lambda texts: [[0.1]])
    monkeypatch.setattr(
        embed_pipeline,
        "sync_texts_for_paper",
        lambda *args, **kwargs: None,
    )
    monkeypatch.setattr(embed_pipeline, "BM25Store", FakeBM25Store, raising=False)

    embed_pipeline.process_paper_text("paper-1", [{"content": "retrieval text"}])

    assert recorded == [
        {"chunk_id": "chunk-1", "paper_id": "paper-1", "content": "retrieval text"}
    ]


def test_delete_by_paper_id_deletes_bm25_entries(monkeypatch):
    deleted = []

    class FakeCollection:
        def delete(self, where):
            assert where == {"paper_id": "paper-1"}

    class FakeBM25Store:
        def __init__(self, index_path):
            pass

        def delete_paper(self, paper_id):
            deleted.append(paper_id)

    monkeypatch.setattr(vector_store, "get_text_collection", FakeCollection)
    monkeypatch.setattr(vector_store, "get_image_collection", FakeCollection)
    monkeypatch.setattr(vector_store, "get_figure_caption_collection", FakeCollection)
    monkeypatch.setattr(vector_store, "BM25Store", FakeBM25Store, raising=False)

    vector_store.delete_by_paper_id("paper-1")

    assert deleted == ["paper-1"]


def test_fuse_text_candidates_normalizes_merges_and_sorts():
    fused = searcher._fuse_text_candidates(
        {"a": 0.9, "b": 0.6}, {"b": 8.0, "c": 4.0}, k=3
    )

    assert fused == [
        {"chunk_id": "a", "score": 0.8},
        {"chunk_id": "b", "score": 0.2},
        {"chunk_id": "c", "score": 0.0},
    ]


def test_fuse_text_candidates_falls_back_to_vector_order():
    assert searcher._fuse_text_candidates({"a": 0.9, "b": 0.6}, {}, k=1) == [
        {"chunk_id": "a", "score": 0.8}
    ]
