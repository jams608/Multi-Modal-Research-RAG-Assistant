from __future__ import annotations

from types import SimpleNamespace

from src.embeddings import embed_pipeline
from src.retrieval import vector_store


def test_sync_texts_upserts_current_and_deletes_only_stale(monkeypatch):
    calls = []

    class FakeCollection:
        def upsert(self, **kwargs):
            calls.append(("upsert", kwargs))

        def get(self, where):
            assert where == {"paper_id": "paper-1"}
            return {"ids": ["current", "stale"]}

        def delete(self, ids):
            calls.append(("delete", ids))

    monkeypatch.setattr(vector_store, "get_text_collection", FakeCollection)

    vector_store.sync_texts_for_paper(
        "paper-1",
        ["current"],
        [[0.1]],
        [{"paper_id": "paper-1"}],
        ["text"],
    )

    assert calls[0][0] == "upsert"
    assert calls[1] == ("delete", ["stale"])


def test_reindex_prepares_all_embeddings_before_writing(monkeypatch):
    chunk = SimpleNamespace(
        id="chunk-1",
        paper_id="paper-1",
        content="paper text",
        chunk_index=0,
        section_title="",
        chunk_type="general",
        embedding_id=None,
    )
    image = SimpleNamespace(
        id="image-1",
        paper_id="paper-1",
        caption="Figure caption",
        figure_number=1,
        page_number=2,
        image_type="figure",
        image_path="figure.png",
        embedding_id=None,
    )
    events = []

    class FakeSession:
        def commit(self):
            events.append("commit")

        def rollback(self):
            events.append("rollback")

        def close(self):
            events.append("close")

    monkeypatch.setattr(embed_pipeline, "get_session", lambda: FakeSession())
    monkeypatch.setattr(
        embed_pipeline,
        "get_paper_by_id",
        lambda session, paper_id: SimpleNamespace(id=paper_id),
    )
    monkeypatch.setattr(
        embed_pipeline,
        "get_chunks_by_paper",
        lambda session, paper_id: [chunk],
    )
    monkeypatch.setattr(
        embed_pipeline,
        "get_images_by_paper",
        lambda session, paper_id: [image],
    )

    def fake_text_embeddings(texts):
        events.append(("embed_text", list(texts)))
        return [[0.1] for _ in texts]

    monkeypatch.setattr(embed_pipeline, "embed_texts", fake_text_embeddings)
    monkeypatch.setattr(
        "src.embeddings.image_embedder.embed_images",
        lambda paths: events.append(("embed_images", list(paths))) or [[0.2]],
    )
    monkeypatch.setattr(
        embed_pipeline,
        "sync_texts_for_paper",
        lambda *args: events.append("write_text"),
    )
    monkeypatch.setattr(
        embed_pipeline,
        "sync_figure_captions_for_paper",
        lambda *args: events.append("write_captions"),
    )
    monkeypatch.setattr(
        embed_pipeline,
        "sync_images_for_paper",
        lambda *args: events.append("write_images"),
    )
    monkeypatch.setattr(embed_pipeline, "_export_caption_index", lambda *args: None)

    class FakeBM25Store:
        def __init__(self, path):
            pass

        def replace_paper(self, paper_id, chunks):
            events.append("write_bm25")

    monkeypatch.setattr(embed_pipeline, "BM25Store", FakeBM25Store)

    result = embed_pipeline.reindex_paper_vectors("paper-1")

    first_write = events.index("write_text")
    assert all(
        events.index(event) < first_write
        for event in [
            ("embed_text", ["paper text"]),
            ("embed_text", ["Figure caption"]),
            ("embed_images", ["figure.png"]),
        ]
    )
    assert result.text_chunks == 1
    assert result.indexed_images == 1
    assert chunk.embedding_id == "chunk-1"
    assert image.embedding_id == "image-1"


def test_embedding_failure_does_not_write_any_index(monkeypatch):
    chunk = SimpleNamespace(
        id="chunk-1",
        paper_id="paper-1",
        content="paper text",
        chunk_index=0,
        section_title="",
        chunk_type="general",
        embedding_id="chunk-1",
    )
    events = []

    class FakeSession:
        def rollback(self):
            events.append("rollback")

        def close(self):
            pass

    monkeypatch.setattr(embed_pipeline, "get_session", lambda: FakeSession())
    monkeypatch.setattr(
        embed_pipeline,
        "get_paper_by_id",
        lambda session, paper_id: SimpleNamespace(id=paper_id),
    )
    monkeypatch.setattr(
        embed_pipeline,
        "get_chunks_by_paper",
        lambda session, paper_id: [chunk],
    )
    monkeypatch.setattr(
        embed_pipeline,
        "get_images_by_paper",
        lambda session, paper_id: [],
    )
    monkeypatch.setattr(
        embed_pipeline,
        "embed_texts",
        lambda texts: (_ for _ in ()).throw(RuntimeError("model failed")),
    )
    monkeypatch.setattr(
        embed_pipeline,
        "sync_texts_for_paper",
        lambda *args: events.append("write"),
    )

    try:
        embed_pipeline.reindex_paper_vectors("paper-1")
    except RuntimeError as exc:
        assert str(exc) == "model failed"
    else:
        raise AssertionError("Expected model failure")

    assert "write" not in events
    assert events == ["rollback"]
