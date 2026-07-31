from __future__ import annotations

from pathlib import Path

from src.embeddings import text_embedder


def _make_complete_model(path: Path) -> Path:
    path.mkdir(parents=True)
    (path / "config.json").write_text("{}", encoding="utf-8")
    (path / "model.safetensors").write_bytes(b"test")
    return path


def test_existing_absolute_model_path_is_preferred(tmp_path, monkeypatch):
    model_dir = _make_complete_model(tmp_path / "bge-m3")
    monkeypatch.setattr(
        text_embedder.settings,
        "bge_model_local_path",
        str(model_dir),
    )
    monkeypatch.setattr(
        text_embedder.settings,
        "embedding_model",
        "BAAI/bge-m3",
    )

    assert text_embedder._resolve_model_source() == str(model_dir.resolve())


def test_relative_model_path_is_resolved_from_project_root(tmp_path, monkeypatch):
    model_dir = _make_complete_model(tmp_path / "models" / "bge-m3")
    monkeypatch.setattr(text_embedder, "_PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(
        text_embedder.settings,
        "bge_model_local_path",
        "./models/bge-m3",
    )

    assert text_embedder._resolve_model_source() == str(model_dir.resolve())


def test_incomplete_model_directory_falls_back_to_model_id(tmp_path, monkeypatch):
    incomplete_dir = tmp_path / "partial-model"
    incomplete_dir.mkdir()
    (incomplete_dir / "config.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(
        text_embedder.settings,
        "bge_model_local_path",
        str(incomplete_dir),
    )
    monkeypatch.setattr(
        text_embedder.settings,
        "embedding_model",
        "BAAI/bge-m3",
    )

    assert text_embedder._resolve_model_source() == "BAAI/bge-m3"


def test_missing_model_path_falls_back_to_model_id(tmp_path, monkeypatch):
    monkeypatch.setattr(
        text_embedder.settings,
        "bge_model_local_path",
        str(tmp_path / "missing"),
    )
    monkeypatch.setattr(
        text_embedder.settings,
        "embedding_model",
        "BAAI/bge-m3",
    )

    assert text_embedder._resolve_model_source() == "BAAI/bge-m3"


def test_embedder_uses_resolved_source_and_caches_instance(monkeypatch):
    calls = []
    sentinel = object()

    def fake_sentence_transformer(source, device):
        calls.append((source, device))
        return sentinel

    monkeypatch.setattr(text_embedder, "_embedder", None)
    monkeypatch.setattr(
        text_embedder,
        "_resolve_model_source",
        lambda: "BAAI/bge-m3",
    )
    monkeypatch.setattr(text_embedder, "_cuda_available", lambda: False)
    monkeypatch.setattr(
        text_embedder,
        "SentenceTransformer",
        fake_sentence_transformer,
    )

    assert text_embedder._get_embedder() is sentinel
    assert text_embedder._get_embedder() is sentinel
    assert calls == [("BAAI/bge-m3", "cpu")]
