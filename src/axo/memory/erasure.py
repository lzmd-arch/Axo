"""情景层单独清空：**删掉"关于你的那部分"，她还是千岁。**

PIPL 的删除权落在产品形态上就是这件事：人格锚（她是谁）与情景记忆（你经历过什么）
必须能分开清。`docs/persona-persistence-consolidation.md` §4.3 把它列为从第一代起
的硬依赖，不是合规补丁。

本模块只做两件事：

- :func:`episodic_scope`——**先看会删掉什么**（不删东西）；
- :func:`clear_episodic`——按范围清空，返回计数。

**边界写死**：`kind='persona_anchor'` 与 `pinned=1` 一律不动。前者是她的锚，
后者是你明确要求留下的。

删除本身走调用方给的 `delete(memory_id)`，**不在这里写 SQL**——侧表（词法索引等）
的清理属于存储层，绕过去就会留下孤儿。这也是"分层纯净度"那条 pre-commit 门禁的意思。
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass

#: 永不删除的两类。改这里等于改产品承诺，要改先改文档。
PROTECTED_KINDS = ("persona_anchor",)


@dataclass
class Scope:
    total: int
    protected: int
    removable: int

    def as_dict(self) -> dict:
        return {"total": self.total, "protected": self.protected, "removable": self.removable}


def _protected_clause() -> tuple[str, tuple]:
    kinds = ",".join("?" for _ in PROTECTED_KINDS)
    return f"(coalesce(kind,'') in ({kinds}) or coalesce(pinned,0)=1)", PROTECTED_KINDS


def episodic_scope(con: sqlite3.Connection) -> Scope:
    """会删掉多少条。**只读。**"""
    clause, params = _protected_clause()
    total = int(con.execute("select count(*) from memories").fetchone()[0])
    protected = int(
        con.execute(f"select count(*) from memories where {clause}", params).fetchone()[0]
    )
    return Scope(total=total, protected=protected, removable=total - protected)


def clear_episodic(con: sqlite3.Connection, delete, *, confirm: bool = False) -> dict:
    """清空情景层。``delete(memory_id)`` 由调用方提供（走存储层，含侧表清理）。

    **必须显式 ``confirm=True``**——这个动作不可逆，和软遗忘（改 tier、可恢复）不是一回事。
    """
    if not confirm:
        raise ValueError("清空情景层不可逆，需要显式 confirm=True；只想隐藏请用软遗忘。")
    clause, params = _protected_clause()
    ids = [r[0] for r in con.execute(f"select memory_id from memories where not {clause}", params)]
    before = episodic_scope(con)
    for memory_id in ids:
        delete(memory_id)
    after = episodic_scope(con)
    return {
        "deleted": len(ids),
        "before": before.as_dict(),
        "after": after.as_dict(),
        "protected_intact": after.protected == before.protected,
    }
