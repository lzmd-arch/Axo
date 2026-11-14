"""情景层清空：**锚与钉住的不许动**，且必须先看后删。"""

from __future__ import annotations

import sqlite3

import pytest


def _db():
    con = sqlite3.connect(":memory:")
    con.execute(
        "create table memories (memory_id text primary key, kind text, pinned integer default 0)"
    )
    rows = [
        ("m1", "fact", 0),
        ("m2", "fact", 0),
        ("m3", "persona_anchor", 0),
        ("m4", "tool_result", 1),
        ("m5", "open_question", 0),
    ]
    con.executemany("insert into memories values (?,?,?)", rows)
    return con


def test_scope_is_read_only():
    from axo.memory import erasure

    con = _db()
    scope = erasure.episodic_scope(con)
    assert (scope.total, scope.protected, scope.removable) == (5, 2, 3)
    assert con.execute("select count(*) from memories").fetchone()[0] == 5


def test_requires_explicit_confirm():
    from axo.memory import erasure

    with pytest.raises(ValueError, match="confirm"):
        erasure.clear_episodic(_db(), lambda _mid: None)


def test_protects_anchor_and_pinned():
    from axo.memory import erasure

    con = _db()
    deleted = []

    def _delete(memory_id: str) -> None:
        # 替身存储层：真删，否则 after 的计数不会变
        deleted.append(memory_id)
        con.execute("delete from memories where memory_id=?", (memory_id,))

    report = erasure.clear_episodic(con, _delete, confirm=True)
    assert sorted(deleted) == ["m1", "m2", "m5"]
    assert report["protected_intact"] is True
    assert report["after"]["removable"] == 0
