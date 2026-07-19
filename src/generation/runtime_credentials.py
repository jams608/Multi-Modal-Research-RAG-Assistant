from __future__ import annotations

from dataclasses import dataclass
from threading import RLock


@dataclass(frozen=True)
class RuntimeCredentials:
    api_key: str
    temperature: float


_credentials: dict[str, RuntimeCredentials] = {}
_lock = RLock()


def set_runtime_credentials(thread_id: str, api_key: str, temperature: float) -> None:
    """Keep credentials in process memory for the duration of one graph call."""
    with _lock:
        _credentials[thread_id] = RuntimeCredentials(
            api_key=api_key,
            temperature=temperature,
        )


def get_runtime_credentials(thread_id: str) -> RuntimeCredentials | None:
    with _lock:
        return _credentials.get(thread_id)


def clear_runtime_credentials(thread_id: str) -> None:
    with _lock:
        _credentials.pop(thread_id, None)
