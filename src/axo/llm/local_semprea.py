"""本机 Semprea 运行层作为**一个本地后端**（既不是 cloud，也不是 builtin-llama）。

## 为什么单独一个 provider

把 Semprea 当成 ``cloud`` 填进设置，协议上是通的（它的 `/v1` 就是 OpenAI 兼容），
但会坏掉两件事：

1. **隐私提示误报**——数据其实不出本机，界面却说"发往云端"；
2. **断网降级失效**——兜底逻辑以为云端在，而"云端"就是本机。

所以它必须是一个**自称本地**的 provider：地址是 loopback、不触发外发提示、
降级链（`axo.ui.offline`）仍然按"云端不可用"来判断。

## 它和 builtin-llama 的分工

``builtin`` 自己拉起 ``llama-server`` 并直连它；这里连的是**运行层**（默认 18740），
由运行层去管慢半的四种来源、五档降级与融合。Axo 只认一个 base_url。
"""

from __future__ import annotations

import dataclasses
from typing import Any

from axo.llm.openai_compat import OpenAICompatChatBackend

#: 运行层默认端口（与 `Semprea-4.5B/runtime/semprea/config.py` 的默认值一致）。
DEFAULT_SEMPREA_HOST = "http://127.0.0.1:18740/v1"

#: 会话里 `model_ref` 的前缀——与 `ollama/`、`llama-cpp`、`openai-compat/` 同一形状。
MODEL_ID_PREFIX = "semprea"


def is_local(host: str) -> bool:
    """**只认 loopback。** 指向远程的 Semprea 地址与这个后端的定义矛盾。"""
    lowered = (host or "").strip().lower()
    return lowered.startswith(("http://127.0.0.1", "http://localhost", "http://[::1]"))


@dataclasses.dataclass
class LocalSempreaBackend(OpenAICompatChatBackend):
    """运行层上的对话后端。**继承云端那条链**——协议相同，语义不同。"""

    host: str = DEFAULT_SEMPREA_HOST

    #: 界面据此判断"这是本机"，不弹数据外发提示。
    is_local_backend = True

    def __post_init__(self) -> None:
        if not is_local(self.base_url):
            raise ValueError(
                f"Semprea 后端只接受本机地址，收到 {self.base_url!r}。"
                "指向远程与「文本不出设备」直接矛盾。"
            )
        super().__post_init__()
        self.host = self.base_url

    def health(self) -> dict[str, Any]:
        """读运行层的 `/health`：档位、两半状态、α。**不抛异常**，失败返回空字典。"""
        import json
        import urllib.request

        url = self.base_url.rstrip("/")
        if url.endswith("/v1"):
            url = url[:-3]
        try:
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            with opener.open(f"{url}/health", timeout=2.0) as handle:
                return json.loads(handle.read() or b"{}")
        except Exception:
            return {}
