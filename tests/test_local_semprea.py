"""本机 Semprea 后端：**只许 loopback**，且不吃云端那条隐私提示。"""

from __future__ import annotations

import pytest


def test_rejects_remote_host():
    from axo.llm.local_semprea import LocalSempreaBackend

    with pytest.raises(ValueError, match="本机"):
        LocalSempreaBackend(
            model="semprea-4.5b",
            base_url="https://api.example.com/v1",
            api_key="x",
            context_window=2048,
        )


def test_accepts_loopback():
    from axo.llm.local_semprea import LocalSempreaBackend

    backend = LocalSempreaBackend(
        model="semprea-4.5b",
        base_url="http://127.0.0.1:18740/v1",
        api_key="local",
        context_window=2048,
    )
    assert backend.is_local_backend is True


def test_health_returns_empty_when_down():
    from axo.llm.local_semprea import LocalSempreaBackend

    backend = LocalSempreaBackend(
        model="semprea-4.5b", base_url="http://127.0.0.1:9/v1", api_key="local", context_window=2048
    )
    assert backend.health() == {}
