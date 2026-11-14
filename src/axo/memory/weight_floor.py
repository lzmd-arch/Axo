"""记忆权重的**下限**：不让长时间未强化的记忆下溢成数值零。

## 为什么

实测真库 313 条：`weight` 的中位数 ≈ **1e-21**（不是 0，所以 `weight > 0` 会数出
336/336——**这是一个会骗人的计数**）。指数衰减没有下限，一路下溢；而且更新因子小于 1，
**被重新召回也回不来**。

## 下限取多少（有数据）

同一批记忆的自检索，两种排序的张力：

| 方案 | top-1 | top-5 |
| :--- | ---: | ---: |
| 不加权 | 0.316 | 1.000 |
| 无下限（现状） | 0.550 | 0.824 |
| **下限 0.20** | **0.374** | **1.000** |
| 下限 0.50 | 0.316 | 1.000 |

⇒ 加权与召回覆盖之间有**真实张力**，没有方案能两全。0.20 是唯一"两项都不比不加权差"的
档位（top-1 +6pp，top-5 满格），所以取它。

**注意**：0.05 那一档比不加权还差（0.288），说明这个量对尺度敏感——**改这个常数要重跑
`scripts/memory_health.py` 的两项判据**，不许凭感觉调。
"""

from __future__ import annotations

#: 权重下限。**唯一来源在 memcore.types**（衰减在那儿结算）。
from memcore.types import MIN_DECAYED_WEIGHT as MIN_WEIGHT


def apply_floor(weight: float) -> float:
    """把权重夹到下限以上。**对 NaN 一律返回下限**——宁可见，不可静默消失。"""
    try:
        value = float(weight)
    except (TypeError, ValueError):
        return MIN_WEIGHT
    if value != value:  # NaN
        return MIN_WEIGHT
    return max(value, MIN_WEIGHT)
