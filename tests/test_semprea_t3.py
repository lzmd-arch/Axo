"""T-3 验收：**α = 0 时，输出必须与"千问单独"逐位相同。**

这是 Semprea 的核心安全属性：默认 α = 0，此时组合模型的行为必须与只跑慢半**完全一致**。
一旦不一致，就意味着"我们以为没启用的那一半"其实在悄悄改变答案。

两处最容易破坏它：

1. `fuse()` 在 α=0 时若仍然把快半的候选并进来（哪怕给个地板分），候选集就变了；
2. 用户头若在冷启动时给出非零偏置，就会改变排序——这正是 U-1 那条判据修掉的 bug
   （修之前 `bias_for` 在冷启动下给词表内的 token 加了 −26.6）。
"""

from __future__ import annotations

from axo.llm.semprea import SempreaDecoder
from axo.llm.user_head import UserHead

SLOW = [("同时", -0.5), ("，", -1.2), ("的", -2.0), ("提", -2.4)]
FAST = [("的", -0.9), ("一", -1.5), ("北", -2.2)]

VOCAB = {"同": 0, "时": 1, "，": 2, "的": 3, "提": 4, "一": 5}


def _decoder(**kwargs) -> SempreaDecoder:
    return SempreaDecoder(base_url="http://127.0.0.1:1", model="fake", **kwargs)


def _reference(slow):
    """慢半单独时的输出：按分数降序，同分保持原顺序（稳定排序）。"""
    return sorted(dict(slow).items(), key=lambda kv: -kv[1])


def test_alpha_zero_returns_slow_exactly() -> None:
    got = _decoder(alpha=0.0).fuse(SLOW, FAST)
    assert got == _reference(SLOW)


def test_alpha_zero_is_unaffected_by_the_fast_half() -> None:
    """给一份完全不同的快半候选，α=0 时结果必须一模一样。"""
    base = _decoder(alpha=0.0).fuse(SLOW, FAST)
    other = _decoder(alpha=0.0).fuse(SLOW, [("完全不同的字", -0.1)])
    assert base == other == _reference(SLOW)


def test_cold_start_user_head_does_not_move_anything() -> None:
    """**这条是 T-3 与 U-1 的交点**：冷启动的用户头必须是 no-op。"""
    head = UserHead.cold_start(VOCAB)
    got = _decoder(alpha=0.0, user_head=head, user_gamma=1.0).fuse(SLOW, FAST)
    assert got == _reference(SLOW)


def test_user_head_with_data_does_move_scores() -> None:
    """反向守卫：**别为了让 T-3 过而把头做成永远无效。**"""
    head = UserHead.cold_start(VOCAB)
    for _ in range(20):
        head.update([VOCAB["提"]])
    got = _decoder(alpha=0.0, user_head=head).fuse(SLOW, FAST)
    assert got != _reference(SLOW)
    assert got[0][0] == "提", got
