"""Semprea-4.5B 的**融合解码器**：一次采样、一个分布，由两半共同决定。

```
score(token) = log q_慢半(token) + α · log p_快半(token)
      ↓  候选并集上 softmax → argmax → 一个 token
```

慢半是本地 llama-server（或任何 OpenAI 兼容端点）；快半是本地 SNN 编码服务。
**两边的词表不同**，所以按**字符串**归并：慢半的候选 "同时"，把快半所有
**是它前缀**的 token 概率加起来。

## 为什么是"逐 token 请求"而不是流式

融合必须**在采样那一刻**介入。流式接口吐出来的是已经选定的 token，插不进去。
所以这里每步只向慢半要 **1 个 token 的 top-N 分布**，融合之后自己选，
再把选中的 token 接回上下文——**这才叫一个模型，而不是两个模型的结果拼接。**

## 今天的 α

文本-only 条件下实测 α* = 0（`sweep_results/lm_fusion/README.md`，剂量–反应：
α 越大越差）。所以默认 `alpha=0.0`，融合退化成慢半单独——**但通路是活的**，
传感器通道一有数据，重扫 α 即可。
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from dataclasses import dataclass, field

import httpx
import numpy as np

from axo.llm.user_head import UserHead

DEFAULT_SNN_HOST = "http://127.0.0.1:18735"


@dataclass
class SempreaDecoder:
    """慢半（OpenAI 兼容端点）+ 快半（SNN 服务）的融合解码器。"""

    base_url: str
    model: str
    snn_host: str = DEFAULT_SNN_HOST
    alpha: float = 0.0
    """融合强度。**唯一旋钮**。0 = 慢半单独（今天的实测最优值）。"""

    max_tokens: int = 24
    top_n: int = 20
    """向慢半要多少个候选的 logprob。"""
    snn_k: int = 10
    sensors: list[float] | None = None
    """传感器向量（环境/多模态）。**这是慢半永远拿不到的信息**，也是 α 唯一可能 >0 的理由。"""
    user_head: UserHead | None = None
    """学"这个人"的那一块。随包分发、在设备上持续学；`None` = 不启用（逐位等于没有它）。"""
    user_gamma: float = 1.0
    """用户先验的强度。**冷启动时它是常数，取多少都不影响 argmax。**"""
    backend: str = "openai"
    """`openai` = 任何 OpenAI 兼容端点（含随包的 llama-server）；
    `ollama` = Ollama 原生 ``/api/generate``（它的 ``/v1/completions`` 不返回 logprobs）。"""
    timeout: float = 120.0
    stop: tuple[str, ...] = ("\n",)
    _chosen: list[str] = field(default_factory=list, repr=False)

    def _slow_logprobs(self, context: str) -> list[tuple[str, float]]:
        """向慢半要下一个 token 的 top-N 分布。`temperature=0` + `max_tokens=1` 只要分布。"""
        if self.backend == "ollama":
            with httpx.Client(
                base_url=self.base_url, timeout=self.timeout, trust_env=False
            ) as client:
                response = client.post(
                    "/api/generate",
                    json={
                        "model": self.model,
                        "prompt": context,
                        "stream": False,
                        "raw": True,
                        "options": {"num_predict": 1, "temperature": 0},
                        "logprobs": True,
                        "top_logprobs": self.top_n,
                    },
                )
                response.raise_for_status()
                payload = response.json()
            entries = payload.get("logprobs") or []
            if not entries:
                return []
            return [
                (str(item["token"]), float(item["logprob"]))
                for item in entries[0].get("top_logprobs") or []
            ]
        with httpx.Client(base_url=self.base_url, timeout=self.timeout, trust_env=False) as client:
            response = client.post(
                "/v1/completions",
                json={
                    "model": self.model,
                    "prompt": context,
                    "max_tokens": 1,
                    "temperature": 0.0,
                    "logprobs": self.top_n,
                    "echo": False,
                },
            )
            response.raise_for_status()
            payload = response.json()
        choices = payload.get("choices") or []
        if not choices:
            return []
        logprobs = (choices[0].get("logprobs") or {}).get("top_logprobs") or []
        return [(str(item["token"]), float(item["logprob"])) for item in logprobs or []]

    def _fast_logprobs(self, context: str) -> list[tuple[str, float]]:
        """向快半要同一个位置的分布。服务不在时返回空——融合退化成慢半单独。"""
        body: dict = {"context": context, "k": self.snn_k}
        if self.sensors:
            body["sensors"] = list(self.sensors)
        try:
            with httpx.Client(base_url=self.snn_host, timeout=30.0, trust_env=False) as client:
                response = client.post("/complete", json=body)
                response.raise_for_status()
                payload = response.json()
        except httpx.HTTPError:
            return []
        return [(str(c["token"]), float(c["logprob"])) for c in payload.get("candidates") or []]

    def fuse(
        self, slow: list[tuple[str, float]], fast: list[tuple[str, float]]
    ) -> list[tuple[str, float]]:
        """在候选并集上算融合分数。返回按分数降序的 ``(token, score)``。"""
        if not slow:
            return []
        if not fast or self.alpha == 0.0:
            # **用户头也必须在这里生效**：α 默认是 0（今天的实测最优值），
            # 早先把它写在 α≠0 的分支里，等于"用户头永远不会被应用"。
            table = dict(slow)
            return self._with_user_head(table)
        floor = min(lp for _, lp in slow) - 5.0
        table: dict[str, float] = {}
        for token, logprob in slow:
            # 前缀归并：慢半的 "同时" 收到的快半质量 = 我们所有是它前缀的 token 概率之和
            mass = sum(math.exp(slp) for stoken, slp in fast if stoken and token.startswith(stoken))
            table[token] = logprob + self.alpha * _safe_log(mass)
        for stoken, slp in fast:
            if stoken and not any(token.startswith(stoken) for token, _ in slow):
                table.setdefault(stoken, floor + self.alpha * slp)
        return self._with_user_head(table)

    def _with_user_head(self, table: dict[str, float]) -> list[tuple[str, float]]:
        """把"懂这个人"的那一项加到分数上。

        慢半的 8k 上下文装不下跨月的时间尺度，这一项装得下——**这是它天然拿不到的信息**。
        冷启动（均匀先验、零传感器映射）时它是常数，对 argmax 无影响。
        """
        if self.user_head is not None:
            if self.sensors:
                self.user_head.sensors_now = np.asarray(self.sensors, dtype=np.float64)
            for token in table:
                table[token] += self.user_gamma * self.user_head.bias_for(token)
        return sorted(table.items(), key=lambda kv: -kv[1])

    def generate(self, context: str) -> Iterator[str]:
        """逐 token 融合生成。**每一步都由两半共同决定。**"""
        text = context
        self._chosen = []
        for _ in range(self.max_tokens):
            slow = self._slow_logprobs(text)
            if not slow:
                break
            fused = self.fuse(slow, self._fast_logprobs(text))
            if not fused:
                break
            token = fused[0][0]
            if not token or any(mark in token for mark in self.stop):
                break
            text += token
            self._chosen.append(token)
            yield token


def _safe_log(value: float) -> float:
    return math.log(max(value, 1e-12))
