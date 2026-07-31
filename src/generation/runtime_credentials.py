from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
from threading import RLock
from typing import Iterator
from uuid import uuid4


@dataclass(frozen=True)
class RuntimeCredentials:
    provider: str
    model: str
    temperature: float
    api_key: str | None = field(default=None, repr=False)


_credentials: dict[str, RuntimeCredentials] = {}
_lock = RLock()


def get_runtime_credentials(credential_id: str) -> RuntimeCredentials | None:
    if not credential_id:
        return None
    with _lock:
        return _credentials.get(credential_id)


@contextmanager
def temporary_runtime_credentials(
    credentials: RuntimeCredentials,
) -> Iterator[str]:
    """Expose credentials by opaque ID and always remove them after the call."""
    credential_id = uuid4().hex
    with _lock:
        _credentials[credential_id] = credentials
    try:
        yield credential_id
    finally:
        with _lock:
            _credentials.pop(credential_id, None)
