"""共检索日志：把每轮**真实召回**返回了哪几条记下来。

**为什么记。** 联想通道现在的关联码是词法码的子集——`memcore.sdr.encode_assoc`
的 docstring 原话是"关联码是词法码的一个视图，不是另一套编码"，`MemoryItem.assoc_sdr`
的字段说明也写着它是 `lex_sdr` 的**纯函数**。所以 bench 上"每档都更差"是**构造性**的：
那条通道只能把同一份证据再说一遍。要公平地问"联想到底有没有用"，需要一个
**独立于词法、又足够细**的信号——唯一符合的是**共检索**：同一轮里一起被返回的记忆，
下一轮可以互为邻居。没有这份日志，那个问题永远无法回答。

**记什么、不记什么。** 只记结构化字段：时间、会话、**查询 id（随机生成，不是文本）**、
返回的 memory_id 与分数、以及当轮的召回配置指纹。**不记用户输入**——共检索分析只需要
"哪些 id 是同一轮返回的"，不需要知道问的是什么。正文留在库里，日志只是指针。

**只记真正的"想起来"。** 探针式召回（记忆界面里"以这条为线索召回一次"、
MCP 的 `memory.search`）走 `settle=False`，那是"看一眼"不是"想起来"——它们**不记**。

**不改行为。** 写入是纯旁路：`record_recall` 不碰账本、不抛异常（失败一律吞掉），
所以"开着日志"与"关着日志"的召回结果逐位相同（有测试比对前后）。
"""

from __future__ import annotations

import json
import time
import uuid
from pathlib import Path
from typing import Any

from ..paths import data_dir

__all__ = ["recall_log_path", "record_recall"]

#: 单文件上限与备份数——与 ``axo.ui.errorlog`` 同一套口径。
_MAX_BYTES = 2 * 1024 * 1024
_BACKUPS = 3


def recall_log_path() -> Path:
    """``logs/recall.jsonl`` 的路径。**不在这里建目录**。"""
    return data_dir() / "logs" / "recall.jsonl"


def _rotate_if_needed(path: Path) -> None:
    """超过上限就 ``.jsonl`` → ``.jsonl.1`` → … → ``.jsonl.3``。失败由调用方吞掉。"""
    if not path.exists() or path.stat().st_size < _MAX_BYTES:
        return
    for index in range(_BACKUPS - 1, 0, -1):
        source = path.with_name(f"{path.name}.{index}")
        if source.exists():
            source.replace(path.with_name(f"{path.name}.{index + 1}"))
    path.replace(path.with_name(f"{path.name}.1"))


def record_recall(ledger: Any, *, session_id: str, config: Any = None) -> None:
    """把一轮召回的**返回集合**追加到 ``logs/recall.jsonl``。

    Args:
        ledger: :class:`memcore.audit.RecallLedger`（或同形状的替身）。
            **只读**——本函数不改它。
        session_id: 这一轮所属会话。空字符串照写（跨会话的时刻是合法的）。
        config: 当轮的 ``RecallConfig``。只取三个指纹字段，缺了按默认写。

    **任何异常都被吞掉**：日志失败绝不允许影响召回。
    """
    try:
        path = recall_log_path()
        _rotate_if_needed(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        record = {
            "ts": round(time.time(), 3),
            "session_id": session_id,
            "query_id": uuid.uuid4().hex[:16],
            "returned": [
                {
                    "id": item.memory_id,
                    "score": round(float(item.scores.fused), 4),
                    "tokens": int(item.tokens),
                    "kind": item.kind,
                }
                for item in ledger.injected
            ],
            "scanned": int(getattr(ledger, "scanned", 0)),
            "tokens_used": int(getattr(ledger, "tokens_used", 0)),
            "tokens_budget": int(getattr(ledger, "tokens_budget", 0)),
            "channels": list(getattr(ledger, "channels", ())),
            "space_id": getattr(ledger, "space_id", ""),
            "config": {
                "graph_weight": float(getattr(config, "graph_weight", 0.0)),
                "min_score": float(getattr(config, "min_score", 0.0)),
                "max_items": int(getattr(config, "max_items", 0)),
            },
        }
        with path.open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    except Exception:  # noqa: BLE001 — 日志永远不许影响召回
        return
