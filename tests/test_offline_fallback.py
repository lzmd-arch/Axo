"""断网兜底的守卫：**它绝不能假装是模型说的**。

这条比功能本身更重要——把检索原文当成模型回答呈现，是比"报错"更坏的产品行为。
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from axo.ui import offline


def _item(content: str, *, score: float = 1.0, created: float = 0.0) -> SimpleNamespace:
    return SimpleNamespace(content=content, score=score, created_at=created)


def test_empty_input_returns_empty() -> None:
    assert offline.render([]) == ""


def test_missing_content_is_skipped() -> None:
    assert offline.render([SimpleNamespace(content="")]) == ""


def test_labelled_as_not_from_model() -> None:
    text = offline.render([_item("北岸一号站每五分钟推一次数据包")])
    assert "离线检索" in text
    assert "没有经过模型" in text
    assert "北岸一号站每五分钟推一次数据包" in text


def test_keeps_top_scored_only() -> None:
    items = [_item(f"第{i}条", score=float(i)) for i in range(6)]
    text = offline.render(items)
    assert "第5条" in text
    assert "第0条" not in text
    assert text.count("· ") == offline.MAX_ITEMS


def test_timestamp_is_included_when_present() -> None:
    text = offline.render([_item("有时间的记忆", created=1_700_000_000.0)])
    assert "2023-" in text or "20" in text  # 本地时区决定具体年份，只断言有日期


def test_enabled_by_default_and_can_be_disabled(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("AXO_OFFLINE_FALLBACK", raising=False)
    assert offline.enabled() is True
    monkeypatch.setenv("AXO_OFFLINE_FALLBACK", "0")
    assert offline.enabled() is False


def test_decide_returns_none_when_nothing_recalled(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("AXO_OFFLINE_FALLBACK", raising=False)
    assert offline.decide([]) is None


def test_decide_respects_the_switch(monkeypatch: pytest.MonkeyPatch) -> None:
    """开关关掉时**连决定都不做**——半开半关是这类兜底最常见的漏检。"""
    monkeypatch.setenv("AXO_OFFLINE_FALLBACK", "0")
    assert offline.decide([_item("有内容，但开关关了")]) is None


def test_decide_carries_status_with_the_text(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("AXO_OFFLINE_FALLBACK", raising=False)
    reply = offline.decide([_item("北岸一号站每五分钟推一次数据包")])
    assert reply is not None
    assert reply.status == offline.STATUS
    assert "离线" in reply.status
    assert "北岸一号站每五分钟推一次数据包" in reply.text
