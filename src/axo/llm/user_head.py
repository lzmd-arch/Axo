"""用户头：Semprea-4.5B 包里**学"这个人"**的那一块。

它不是插件、不是独立服务，是**随模型包一起分发的一个几 MB 的文件**：

```
Semprea-4.5B
  ├─ 慢半  Qwen-4B        冻结
  ├─ 快半  SNN-0.5B       局部规则
  └─ 用户头 user_head.pt  ← 在设备上、从这个人自己的文本与轨迹里持续学
```

两件事：

- ``tokens (V,)``：这个人的**用词与话题先验**。慢半的 8k 上下文装不下跨月的时间尺度，
  而这一项装得下——**这是它天然拿不到的信息**；
- ``sensor (d, V)``：环境/情境（含 agent 轨迹的标量特征）到 token 先验的**线性映射**。

**更新全是局部的**：指数遗忘的计数 + 逐位置的 logistic，不需要梯度穿过任何东西。
**删掉这个文件，Semprea 退化成"两个半"的融合，不损坏任何东西。**
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

DEFAULT_PATH = Path("semprea_user_head.npz")


@dataclass
class UserHead:
    """``token_str → 对数先验`` 与 ``sensor → 对数先验`` 两个通道。"""

    index: dict[str, int] = field(default_factory=dict)
    """我们的 token 字符串 → 本地下标（从 BPE 的 vocab.json 来）。"""
    counts: np.ndarray | None = None
    """``(V,)`` 的**衰减计数**。先验 = log(softmax(counts))。"""
    sensor: np.ndarray | None = None
    """``(d, V)``。某段环境读数对该窗口内 token 的对数加成。"""
    gamma: float = 1.0
    sensor_gamma: float = 1.0
    decay: float = 0.98
    """每晚衰减。0.98 对应窗口 ≈ 50 次更新。"""
    sensors_now: np.ndarray | None = None
    """当前环境向量；`None` 时 `sensor` 那一支不参与。"""

    @property
    def vocab(self) -> int:
        return 0 if self.counts is None else int(self.counts.numel())

    def log_prior(self) -> np.ndarray:
        if self.counts is None:
            raise ValueError("用户头还没有 counts，先 update() 或 load()")
        total = max(float(self.counts.sum()), 1e-9)
        return np.log(np.clip(self.counts / total, 1e-12, None))

    def bias_for(self, token: str) -> float:
        """一个**慢半的候选字符串**该拿到的先验加成。

        两边词表不同：取我们这边所有**是它前缀**的 token 里最大的那个先验。
        没有匹配就给 0 —— 没见过的字不该被凭空惩罚。

        **冷启动必须恒等于 0（判据 U-1）。** 计数全零时，如果照常算
        ``log(counts/total)`` 再裁剪到 ``log(1e-12)``，那么**在我们词表里的 token 会拿到
        −27.6 的偏置、不在的拿 0**：一个什么都没学的头反而改变了排序。它不报错，
        只是答案变差。所以"没有质量"与"没有匹配"在这里是同一个结论：不加分。
        """
        if not token or self.counts is None:
            return 0.0
        value = 0.0
        if self.counts.sum() > 0:
            prior = self.log_prior()
            for size in range(len(token), 0, -1):
                slot = self.index.get(token[:size])
                if slot is not None:
                    value = self.gamma * float(prior[slot])
                    break
        # 传感器那一支与用词先验**独立**：冷启动时它照样可能给分。
        if self.sensor is not None and self.sensors_now is not None:
            slot = self.index.get(token)
            if slot is not None:
                value += self.sensor_gamma * float(self.sensors_now @ self.sensor[:, slot])
        return value

    def update(self, token_ids: list[int], *, sensor: np.ndarray | None = None) -> None:
        """夜间的一次局部更新。**没有反向传播，没有学习率以外的超参。**"""
        if self.counts is None:
            raise ValueError("先 set_counts() 才能 update()")
        self.counts *= self.decay
        for token_id in token_ids:
            self.counts[token_id] += 1.0
        if sensor is not None and self.sensor is not None:
            # 逐位置的 logistic：把这次出现过的 token 的对数先验往上推，
            # 幅度与"当前预测有多意外"成正比——仍然是局部量。
            logits = self.sensor.T @ sensor
            logits -= logits.max()
            probs = np.exp(logits)
            probs /= max(probs.sum(), 1e-12)
            self.sensor -= np.outer(sensor, probs)
            for token_id in token_ids:
                self.sensor[:, token_id] += sensor

    def snapshot(self, path: Path = DEFAULT_PATH) -> Path:
        """存成 ``.npz`` —— **Axo 里没有 torch**（仓里的红线），用户头只用 numpy。"""
        np.savez(
            path,
            index=np.array(list(self.index.items()), dtype=object),
            counts=self.counts,
            sensor=self.sensor if self.sensor is not None else np.zeros((0, 0)),
            gamma=self.gamma,
            sensor_gamma=self.sensor_gamma,
            decay=self.decay,
        )
        return path

    @classmethod
    def load(cls, path: Path = DEFAULT_PATH) -> UserHead:
        blob = np.load(path, allow_pickle=True)
        index = {str(k): int(v) for k, v in blob["index"]}
        sensor = blob["sensor"]
        return cls(
            index=index,
            counts=blob["counts"],
            sensor=sensor if sensor.size else None,
            gamma=float(blob["gamma"]),
            sensor_gamma=float(blob["sensor_gamma"]),
            decay=float(blob["decay"]),
        )

    @classmethod
    def cold_start(cls, vocab: dict[str, int], sensor_dim: int = 0) -> UserHead:
        """冷启动：均匀先验 + 零传感器映射 ⇒ **输出逐位等于慢半**（判据 U-1）。"""
        size = max(vocab.values(), default=-1) + 1
        return cls(
            index=dict(vocab),
            counts=np.zeros(size, dtype=np.float64),
            sensor=np.zeros((sensor_dim, size), dtype=np.float64) if sensor_dim else None,
        )
