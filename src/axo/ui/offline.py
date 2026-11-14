"""断网兜底：**云端不可用时，用检索原文作答，而不是只给一个错误框。**

这是 L1 层——**不依赖任何生成模型**，所以它的可靠性与"模型训到哪一步"无关。
它只有一个前提：这一轮的装配已经跑过，``AssemblyLedger.injected`` 里躺着候选记忆。

三条硬规矩：

1. **不假装是模型说的。** 文案里必须写明"没有经过模型改写"，否则用户会以为这是
   回答、而实际上只是摘录；
2. **没有可检索的内容就退回去报错。** 编不出东西时不硬凑；
3. **不改检索。** 用什么、怎么排，都交给现网的 ``recall()``——这里只负责呈现。
"""

from __future__ import annotations

import os
import time
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

#: 一条都取不到时，兜底只能退回错误提示。
MAX_ITEMS = 3

#: 顶栏状态文案。**它就是"离线"这个状态的唯一出处**——别在界面里另写一份。
STATUS = "离线 · 检索原文（未经过模型）"


@dataclass(frozen=True)
class Reply:
    """兜底的产出。``status`` 与 ``text`` 一起给出，避免两处各写一份文案。"""

    text: str
    status: str = STATUS


def enabled() -> bool:
    """断网兜底开不开。**默认开**；``AXO_OFFLINE_FALLBACK=0`` 可关（排障与测试用）。"""
    return os.environ.get("AXO_OFFLINE_FALLBACK", "1").strip().lower() not in ("0", "false", "no")


def render(injected: Iterable[Any]) -> str:
    """把这一轮**已经检索到的**记忆渲染成一段离线回答。没有内容时返回空串。"""
    items = [item for item in injected if getattr(item, "content", "")]
    if not items:
        return ""
    top = sorted(items, key=lambda item: -float(getattr(item, "score", 0.0) or 0.0))[:MAX_ITEMS]
    lines = [
        "**离线检索**——连不上云端。下面是从记忆库里直接取出的原文，"
        "**没有经过模型改写**，也没有做归纳。",
        "",
    ]
    for item in top:
        stamp = ""
        created = float(getattr(item, "created_at", 0.0) or 0.0)
        if created > 0:
            stamp = time.strftime("%Y-%m-%d ", time.localtime(created))
        lines.append(f"· {stamp}{item.content}")
    return "\n".join(lines)


def decide(injected: Iterable[Any]) -> Reply | None:
    """云端失败时该不该降级、降成什么。``None`` = 没有可用的兜底，照旧报错。

    **判定与渲染放在一起**，是因为它们共用同一个前提（这一轮检索到了东西）；
    分成两处就会有一处忘了检查开关，而那种漏检在测试里看不见。
    """
    if not enabled():
        return None
    text = render(injected)
    return Reply(text=text) if text else None
