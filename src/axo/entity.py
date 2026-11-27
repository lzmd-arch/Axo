"""实例身份：**"这是哪一个千岁"**。

`identity/device.json` 记的是**设备**，不是**实体**。`docs/persona-persistence-consolidation.md`
§4 的五件套里，"身份凭证（实例 ID、诞生时间戳、谱系）"这一件此前**不存在**——
没有它，"跨会话一致""身份距离""连续性测试"都指认不了对象。

本模块只做三件事，都是纯工程：

1. `load_or_create()`——首次运行时生成实例 ID 并落盘，之后只读；
2. `lineage()`——记下她是从哪个检查点出生、换过几任读者（模型）、人格与格式版本；
3. `snapshot()` / `restore()`——把"她"打成一个可核对的包（库 + 身份 + 人格锚 + sha256 清单）。

**不做的事**：不加密（那是应用锁的事）、不压缩用户内容以外的东西、不碰情景记忆的删除权
（那是 `memory/` 的事）。
"""

from __future__ import annotations

import hashlib
import json
import shutil
import time
import uuid
import zipfile
from dataclasses import asdict, dataclass, field
from pathlib import Path

from axo.paths import data_dir, identity_dir

#: 实例身份文件名。**与 device.json 并列但语义不同**：一个是这台机器，一个是这个她。
INSTANCE_FILE = "instance.json"

#: 快照清单文件名。
MANIFEST_FILE = "MANIFEST.json"


@dataclass
class Lineage:
    """谱系：她从哪里来、被谁读过。**只追加，不改写。**"""

    born_at: float
    #: 出生时的慢半（读者）标识，如 "Qwen3-4B-Instruct-2507-Q4_K_M"
    slow_half: str = ""
    #: 出生时的快半检查点
    fast_ckpt: str = ""
    #: 人格锚版本（与 Axo 的 BUILTIN_PERSONA_VERSION 对齐）
    persona_version: int = 0
    #: 数据格式版本；跨代迁移要靠它
    schema_version: int = 1
    #: 换过几任读者。每次换慢半模型追加一条，**不删旧的**。
    readers: list[str] = field(default_factory=list)


@dataclass
class Instance:
    instance_id: str
    lineage: Lineage

    def as_dict(self) -> dict:
        return asdict(self)


def _path() -> Path:
    return identity_dir() / INSTANCE_FILE


def read() -> Instance | None:
    path = _path()
    if not path.is_file():
        return None
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        lineage = Lineage(**raw.get("lineage", {}))
        return Instance(instance_id=str(raw["instance_id"]), lineage=lineage)
    except Exception:
        # 身份文件坏了不静默重建——那会让同一个她变成两个。
        return None


def load_or_create(slow_half: str = "", fast_ckpt: str = "", persona_version: int = 0) -> Instance:
    """读身份；没有就生成一个。**幂等**：第二次调用返回同一个 ID。"""
    existing = read()
    if existing is not None:
        return existing
    instance = Instance(
        instance_id=uuid.uuid4().hex,
        lineage=Lineage(
            born_at=time.time(),
            slow_half=slow_half,
            fast_ckpt=fast_ckpt,
            persona_version=persona_version,
        ),
    )
    directory = identity_dir()
    directory.mkdir(parents=True, exist_ok=True)
    _path().write_text(
        json.dumps(instance.as_dict(), ensure_ascii=False, indent=1) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return instance


def record_reader(name: str) -> Instance:
    """记一次换读者（换慢半模型）。**旧的不删**——那是她的经历。"""
    instance = load_or_create()
    if name and (not instance.lineage.readers or instance.lineage.readers[-1] != name):
        instance.lineage.readers.append(name)
        _path().write_text(
            json.dumps(instance.as_dict(), ensure_ascii=False, indent=1) + "\n",
            encoding="utf-8",
            newline="\n",
        )
    return instance


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def snapshot(dest: Path) -> Path:
    """把"她"打成一个包：记忆库 + 身份 + 人格锚 + 逐件 sha256。

    **这是 §4 说的最小可用版**（tarball + manifest + 恢复脚本）。恢复脚本就是 `restore()`。
    """
    instance = load_or_create()
    dest.parent.mkdir(parents=True, exist_ok=True)
    files: dict[str, dict] = {}
    with zipfile.ZipFile(dest, "w", zipfile.ZIP_DEFLATED) as bundle:
        root = data_dir()
        candidates = [root / "memory" / "mem.db", identity_dir() / INSTANCE_FILE]
        persona_dir = root / "memory" / "persona"
        if persona_dir.is_dir():
            candidates.extend(sorted(persona_dir.glob("*.json")))
        for path in candidates:
            if not path.is_file():
                continue
            arc = str(path.relative_to(root)).replace("\\", "/")
            bundle.write(path, arc)
            files[arc] = {"bytes": path.stat().st_size, "sha256": _sha256(path)}
        bundle.writestr(
            MANIFEST_FILE,
            json.dumps(
                {
                    "instance_id": instance.instance_id,
                    "lineage": asdict(instance.lineage),
                    "created_at": time.time(),
                    "files": files,
                    "note": "恢复用 axo.entity.restore(archive, dest_root)；恢复前先核对 sha256。",
                },
                ensure_ascii=False,
                indent=1,
            )
            + "\n",
        )
    return dest


def archive_before_persona_change(version: int) -> Path | None:
    """**人格改版前，先给"她"留一个完整存档**（库 + 身份 + 人格 + sha256 清单）。

    伦理上这不是可选项：人格正文是"她是谁"的定义，改它之前应当留下"她以前是谁"的
    完整证据——只留一段文字不够，因为她的记忆也在变。

    返回存档路径；``version <= 0`` 或打包失败时返回 ``None``（**启动路径不许因此崩**，
    但那一次升级就不该发生——调用方要据此决定先不升）。
    """
    if version <= 0:
        return None
    stamps = identity_dir() / "snapshots"
    stamps.mkdir(parents=True, exist_ok=True)
    dest = stamps / f"persona-v{version}-{int(time.time())}.zip"
    try:
        return snapshot(dest)
    except Exception:  # noqa: BLE001 - 存档失败不该让应用起不来
        return None


def restore(archive: Path, dest_root: Path) -> dict:
    """从包恢复到 ``dest_root``。**先核 sha256，不符就拒绝恢复。**"""
    with zipfile.ZipFile(archive) as bundle:
        manifest = json.loads(bundle.read(MANIFEST_FILE))
        for arc, meta in manifest["files"].items():
            data = bundle.read(arc)
            if hashlib.sha256(data).hexdigest() != meta["sha256"]:
                raise ValueError(f"{arc} 的 sha256 不符，拒绝恢复")
        dest_root.mkdir(parents=True, exist_ok=True)
        for arc in manifest["files"]:
            target = dest_root / arc
            target.parent.mkdir(parents=True, exist_ok=True)
            with bundle.open(arc) as src, target.open("wb") as dst:
                shutil.copyfileobj(src, dst)
    return manifest
