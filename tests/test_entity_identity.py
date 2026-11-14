"""实例身份：**"这是哪一个千岁"** 的守卫。

没有它，跨会话一致性与身份距离都只能指向空气。
"""

from __future__ import annotations

import json
import zipfile

import pytest


@pytest.fixture
def data_root(tmp_path, monkeypatch):
    monkeypatch.setenv("AXO_DATA", str(tmp_path))
    from axo import paths

    monkeypatch.setattr(paths, "_override", None, raising=False)
    return tmp_path


def test_instance_is_stable_and_unique(data_root):
    from axo import entity

    first = entity.load_or_create(slow_half="qwen", persona_version=5)
    second = entity.load_or_create()
    assert first.instance_id == second.instance_id
    assert json.loads((data_root / "identity" / "instance.json").read_text(encoding="utf-8"))


def test_lineage_records_readers_without_deleting(data_root):
    from axo import entity

    entity.load_or_create(slow_half="qwen3-4b", persona_version=5)
    entity.record_reader("qwen3-4b")
    entity.record_reader("qwen3.5-4b")
    instance = entity.record_reader("qwen3.5-4b")  # 重复不追加
    assert instance.lineage.readers == ["qwen3-4b", "qwen3.5-4b"]


def test_snapshot_and_restore_roundtrip(data_root):
    from axo import entity

    entity.load_or_create(slow_half="qwen", persona_version=5)
    (data_root / "memory").mkdir(parents=True, exist_ok=True)
    (data_root / "memory" / "mem.db").write_bytes(b"fake-db")
    archive = entity.snapshot(data_root / "snap.zip")
    restored = entity.restore(archive, data_root / "restored")
    assert (data_root / "restored" / "memory" / "mem.db").read_bytes() == b"fake-db"
    assert restored["instance_id"]


def test_restore_rejects_tampered_archive(data_root, tmp_path):
    from axo import entity

    entity.load_or_create()
    (data_root / "memory").mkdir(parents=True, exist_ok=True)
    (data_root / "memory" / "mem.db").write_bytes(b"fake-db")
    archive = entity.snapshot(data_root / "snap.zip")
    # 篡改内容但不改 manifest
    with zipfile.ZipFile(archive) as src, zipfile.ZipFile(tmp_path / "bad.zip", "w") as dst:
        for item in src.infolist():
            data = src.read(item.filename)
            if item.filename == "memory/mem.db":
                data = b"tampered"
            dst.writestr(item, data)
    with pytest.raises(ValueError):
        entity.restore(tmp_path / "bad.zip", tmp_path / "out")
