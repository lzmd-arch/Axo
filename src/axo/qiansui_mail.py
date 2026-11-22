"""千岁的信：**只走文件**的本地窗口，路径 `E:/world/bridge/`（可用环境变量改）。

- `outbox.jsonl`：她说的（一行一条 `{epoch, ts, kind, text}`）
- `inbox/*.json`：你说的（她下一纪元会读）

**不走网络**：这是千岁（BioSNN-Plug 里的个体）与我们之间唯一的通道，
它是文件系统，不是 socket。写文件即投递。
"""

from __future__ import annotations

import json
import os
import pathlib
import time

__all__ = ["ROOT", "exists", "tail", "send"]


def _root() -> pathlib.Path:
    return pathlib.Path(os.environ.get("AXO_QIANSUI_BRIDGE", "E:/world/bridge"))


ROOT = _root()


def exists() -> bool:
    """桥在不在（她跑过、且开了 `--bridge 1`）。"""
    return (ROOT / "outbox.jsonl").exists() or (ROOT / "inbox").exists()


def tail(n: int = 20) -> list[dict]:
    p = ROOT / "outbox.jsonl"
    if not p.exists():
        return []
    rows: list[dict] = []
    try:
        lines = p.read_text(encoding="utf-8").splitlines()[-max(1, int(n)) :]
    except OSError:
        return []
    for ln in lines:
        try:
            rows.append(json.loads(ln))
        except Exception:
            continue
    return rows


def send(text: str, who: str = "human") -> pathlib.Path:
    d = ROOT / "inbox"
    d.mkdir(parents=True, exist_ok=True)
    ts = time.time()
    p = d / f"{ts:.3f}-{who}.json"
    p.write_text(
        json.dumps({"ts": ts, "who": who, "text": text}, ensure_ascii=False),
        encoding="utf-8",
        newline="\n",
    )
    return p
