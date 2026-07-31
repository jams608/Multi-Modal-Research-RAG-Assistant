from __future__ import annotations

from src.generation import llm_factory


def test_runtime_openai_key_overrides_environment_key(monkeypatch):
    calls = []
    monkeypatch.setattr(llm_factory.settings, "openai_api_key", "environment-key")
    monkeypatch.setattr(
        llm_factory,
        "ChatOpenAI",
        lambda **kwargs: calls.append(kwargs) or object(),
    )

    llm_factory.create_llm(
        provider="openai",
        model="custom-model",
        api_key="runtime-key",
    )

    assert calls[0]["api_key"] == "runtime-key"
    assert calls[0]["model"] == "custom-model"


def test_missing_runtime_key_falls_back_to_environment_key(monkeypatch):
    calls = []
    monkeypatch.setattr(llm_factory.settings, "deepseek_api_key", "environment-key")
    monkeypatch.setattr(
        llm_factory,
        "ChatOpenAI",
        lambda **kwargs: calls.append(kwargs) or object(),
    )

    llm_factory.create_llm(provider="deepseek", api_key=None)

    assert calls[0]["api_key"] == "environment-key"
