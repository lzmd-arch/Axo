"""共检索日志：只记结构化字段、不记用户输入、不改账本、失败不抛。"""

from __future__ import annotations

import json
from pathlib import Path

from axo.memory import recall_log
from memcore.audit import ChannelScores, RecalledMemory, RecallLedger


def _ledger(ids: tuple[str, ...] = ("m1", "m2"), preview: str = "今晚吃什么比较好") -> RecallLedger:
    items = tuple(
        RecalledMemory(
            memory_id=memory_id,
            content="正文不该进日志",
            kind="fact",
            tier="working",
            weight=0.8,
            tokens=12,
            scores=ChannelScores(lexical=0.5, fused=0.42),
        )
        for memory_id in ids
    )
    return RecallLedger(
        query_preview=preview,
        scanned=10,
        channels=("lexical",),
        injected=items,
        tokens_used=24,
        tokens_budget=100,
    )


def test_records_one_line_without_query_text(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("AXO_DATA", str(tmp_path))
    recall_log.record_recall(_ledger(), session_id="s1", config=None)
    path = recall_log.recall_log_path()
    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    record = json.loads(lines[0])
    assert [item["id"] for item in record["returned"]] == ["m1", "m2"]
    assert record["returned"][0]["score"] == 0.42
    assert record["session_id"] == "s1"
    assert record["channels"] == ["lexical"]
    # **不记用户输入、不记正文**
    text = path.read_text(encoding="utf-8")
    assert "今晚吃什么" not in text
    assert "正文不该进日志" not in text
    assert "query_preview" not in record


def test_two_calls_append_two_lines(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("AXO_DATA", str(tmp_path))
    recall_log.record_recall(_ledger(), session_id="s1")
    recall_log.record_recall(_ledger(("m3",)), session_id="s2")
    lines = recall_log.recall_log_path().read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    assert json.loads(lines[1])["returned"][0]["id"] == "m3"


def test_never_raises_on_broken_ledger(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("AXO_DATA", str(tmp_path))
    recall_log.record_recall(object(), session_id="s1")  # 没有 injected 属性
    assert (
        not recall_log.recall_log_path().exists() or recall_log.recall_log_path().read_text() == ""
    )


def test_does_not_mutate_ledger(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("AXO_DATA", str(tmp_path))
    ledger = _ledger()
    before = (ledger.summary(), tuple(ledger.injected_ids))
    recall_log.record_recall(ledger, session_id="s1")
    assert (ledger.summary(), tuple(ledger.injected_ids)) == before


def test_rotates_at_the_limit(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("AXO_DATA", str(tmp_path))
    monkeypatch.setattr(recall_log, "_MAX_BYTES", 40)
    for _ in range(4):
        recall_log.record_recall(_ledger(), session_id="s1")
    path = recall_log.recall_log_path()
    assert path.exists()
    assert path.with_name(path.name + ".1").exists()
