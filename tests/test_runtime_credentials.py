from __future__ import annotations

import pytest

from src.generation.runtime_credentials import (
    RuntimeCredentials,
    get_runtime_credentials,
    temporary_runtime_credentials,
)
from src.graph import nodes


def test_temporary_credentials_are_removed_after_success():
    credentials = RuntimeCredentials(
        provider="openai",
        model="custom-model",
        temperature=0.2,
        api_key="temporary-secret",
    )

    with temporary_runtime_credentials(credentials) as credential_id:
        assert get_runtime_credentials(credential_id) is credentials

    assert get_runtime_credentials(credential_id) is None


def test_temporary_credentials_are_removed_after_failure():
    credentials = RuntimeCredentials("openai", "model", 0.3, "secret")

    with pytest.raises(RuntimeError):
        with temporary_runtime_credentials(credentials) as credential_id:
            raise RuntimeError("request failed")

    assert get_runtime_credentials(credential_id) is None


def test_api_key_is_hidden_from_credentials_repr():
    credentials = RuntimeCredentials("openai", "model", 0.3, "secret-value")

    assert "secret-value" not in repr(credentials)


def test_generate_answer_uses_runtime_settings_without_state_persistence(
    monkeypatch,
):
    calls = []

    class FakeLlm:
        def invoke(self, prompt):
            return type("Response", (), {"content": "answer"})()

    monkeypatch.setattr(
        nodes,
        "create_llm",
        lambda **kwargs: calls.append(kwargs) or FakeLlm(),
    )
    credentials = RuntimeCredentials(
        provider="deepseek",
        model="custom-deepseek-model",
        temperature=0.65,
        api_key="runtime-key",
    )

    with temporary_runtime_credentials(credentials) as credential_id:
        result = nodes.generate_answer(
            {"query": "question", "context": "paper context"},
            {"configurable": {"runtime_credential_id": credential_id}},
        )

    assert result == {"answer": "answer"}
    assert calls == [
        {
            "provider": "deepseek",
            "model": "custom-deepseek-model",
            "temperature": 0.65,
            "api_key": "runtime-key",
        }
    ]
