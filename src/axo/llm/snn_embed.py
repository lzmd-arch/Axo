"""本机 SNN 编码后端：把"局部规则训出来的脉冲模型"当成一路嵌入通道。

**它不该被当成聊天后端。** 这个模型记不住超过 ~64 步、没有对齐，top-1 只有 0.09；
把它套进 ``ChatBackend`` 等于在接口层面承诺一件它做不到的事。它只做两件事：
把文本编成向量（记忆通道）、以及将来把它们巩固回记忆库。

模型跑在**独立进程**里（``research.sel.lm.serve_snn``），因为本仓有一条红线：
**torch 不进 Axo 的依赖**。这里只认一个本地 HTTP 地址，与 Ollama 后端同构。

:attr:`space_id` 由服务端在 ``/health`` 里给出——向量的身份必须由**产生它的那个
权重版本**决定，不能由调用方猜。
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import httpx
import numpy as np

from axo.llm.base import EmbeddingBackendError
from axo.llm.ollama import check_host_is_local

DEFAULT_SNN_HOST = "http://127.0.0.1:18734"
_TIMEOUT = httpx.Timeout(60.0, connect=5.0)


def _client(host: str, timeout: httpx.Timeout | None = None) -> httpx.Client:
    if not check_host_is_local(host):
        raise EmbeddingBackendError(
            f"SNN 服务地址 {host!r} 不是本机地址。这个后端的存在前提是"
            f"「文本不出设备」，指向远程主机与这个前提直接矛盾。"
        )
    # 本机不走代理（同 `llm/ollama.py::_client`）：被送去代理的结局是一个空正文的 502。
    return httpx.Client(base_url=host, timeout=timeout or _TIMEOUT, trust_env=False)


@dataclass
class SnnEmbeddingBackend:
    """一个运行在独立进程里的 SNN 编码服务。"""

    dim: int
    host: str = DEFAULT_SNN_HOST
    space_id: str | None = None
    batch_size: int = 32
    #: 句子级向量的取法（服务端的推理侧选择，不改权重）。
    pooling: str = "mean"
    #: 长文本取开头还是结尾的 max_len 个 token。
    tail: bool = False

    def __post_init__(self) -> None:
        if self.dim < 1:
            raise ValueError(f"dim 必须 >= 1，收到 {self.dim!r}")
        if self.space_id is None:
            self.space_id = f"snn/unknown@{self.dim}"
        self.space_id = f"{self.space_id}/{self.pooling}" + ("/tail" if self.tail else "")
        if f"@{self.dim}" not in self.space_id:
            raise ValueError(
                f"space_id={self.space_id!r} 里没有 '@{self.dim}'。空间标识必须带维度，"
                f"否则维度变化要到矩阵乘法报形状错误才被发现。"
            )

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        """批量嵌入，返回 ``(len(texts), dim)`` 的 float32，**已 L2 归一化**。"""
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        rows: list[np.ndarray] = []
        with _client(self.host) as client:
            for start in range(0, len(texts), self.batch_size):
                window = list(texts[start : start + self.batch_size])
                try:
                    response = client.post(
                        "/encode",
                        json={"texts": window, "pooling": self.pooling, "tail": self.tail},
                    )
                    response.raise_for_status()
                    payload = response.json()
                except httpx.HTTPError as exc:
                    raise EmbeddingBackendError(f"SNN 编码服务不可用：{exc}") from exc
                vectors = payload.get("vectors") or []
                matrix = np.asarray(vectors, dtype=np.float32)
                if matrix.shape != (len(window), self.dim):
                    raise EmbeddingBackendError(
                        f"SNN 服务返回的形状是 {matrix.shape}，期望 {(len(window), self.dim)}。"
                        f"多半是服务端的检查点换了一个宽度不同的模型。"
                    )
                rows.append(matrix)
        return np.concatenate(rows, axis=0)


def probe(host: str = DEFAULT_SNN_HOST) -> dict:
    """读 ``/health``，拿到 ``dim`` 与 ``space_id``。

    **必须由服务端给**：向量的身份是产生它的权重版本，调用方猜不出来——
    这也是 ``space_id`` 里带 ``step`` 的原因。服务不在时抛
    :class:`EmbeddingBackendError`，调用方据此静默降级。
    """
    try:
        with _client(host) as client:
            response = client.get("/health")
            response.raise_for_status()
            payload = response.json()
    except httpx.HTTPError as exc:
        raise EmbeddingBackendError(f"SNN 编码服务不可用：{exc}") from exc
    if not payload.get("ready"):
        raise EmbeddingBackendError("SNN 编码服务报告未就绪。")
    return {
        "dim": int(payload["dim"]),
        "space_id": str(payload["space_id"]),
        "step": int(payload.get("step", 0)),
        "device": str(payload.get("device", "?")),
    }
