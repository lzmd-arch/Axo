"""Semprea 融合解码器的守卫：**α=0 时必须逐位等于慢半单独**。

理由：α 的实测最优值今天是 0（`sweep_results/lm_fusion/README.md`）。如果 α=0 时
融合还引入了任何偏差，那"关掉融合"就不再等于"跑慢半"，这个旋钮就没有零点可标定。
"""

from __future__ import annotations

import numpy as np

from axo.llm.semprea import SempreaDecoder


def _decoder(alpha: float) -> SempreaDecoder:
    return SempreaDecoder(base_url="http://127.0.0.1:1", model="m", alpha=alpha)


def test_alpha_zero_equals_slow_alone() -> None:
    slow = [("同时", -1.0), ("因此", -2.0), ("等", -3.0)]
    fast = [("同", -0.1), ("因", -0.2)]  # 快半强烈偏向别的东西
    fused = _decoder(0.0).fuse(slow, fast)
    assert fused == sorted(slow, key=lambda kv: -kv[1])


def test_alpha_positive_can_flip_to_fast() -> None:
    slow = [("同时", -1.0), ("因此", -2.0)]
    fast = [("因此", -0.01), ("同时", -8.0)]
    fused = _decoder(2.0).fuse(slow, fast)
    assert fused[0][0] == "因此", "快半强烈偏向它时，融合应该能翻过去"


def test_prefix_mass_transfer() -> None:
    """慢半的候选 "同时" 要收到快半 "同" 的概率质量——跨分词器就是这样搬运的。"""
    slow = [("同时", -1.0), ("但是", -1.2)]
    fast = [("同", -0.01)]
    fused = dict(_decoder(1.0).fuse(slow, fast))
    assert "同时" in fused
    # 收到前缀质量之后，它相对"没有质量的候选"必须更靠前。
    # （注意 `log(mass)` 是负数，所以绝对值会略降——正确的比较是**相对**名次。）
    assert fused["同时"] > fused["但是"], (fused["同时"], fused["但是"])


def test_empty_fast_degrades_gracefully() -> None:
    """SNN 服务不在时返回空 —— 必须退化成慢半单独，不能崩、不能变差。"""
    slow = [("同时", -1.0), ("因此", -2.0)]
    fused = _decoder(3.0).fuse(slow, [])
    assert fused == sorted(slow, key=lambda kv: -kv[1])


def test_empty_slow_yields_nothing() -> None:
    assert _decoder(1.0).fuse([], [("同", -0.1)]) == []


def test_cold_start_user_head_changes_nothing() -> None:
    """判据 U-1：冷启动的用户头是均匀先验 + 零映射 ⇒ argmax 必须不变。"""
    from axo.llm.user_head import UserHead

    head = UserHead.cold_start({"同": 0, "时": 1, "因": 2, "此": 3}, sensor_dim=0)
    slow = [("同时", -1.0), ("因此", -2.0)]
    base = _decoder(0.0).fuse(slow, [])
    warmed = SempreaDecoder(
        base_url="http://127.0.0.1:1", model="m", alpha=0.0, user_head=head
    ).fuse(slow, [])
    assert [t for t, _ in base] == [t for t, _ in warmed]


def test_trained_user_head_boosts_the_users_words() -> None:
    """判据 U-2 的机制面：这个人常用的字必须被往上推，且能改变 argmax。"""
    from axo.llm.user_head import UserHead

    head = UserHead.cold_start({"同": 0, "时": 1, "因": 2, "此": 3}, sensor_dim=0)
    head.counts = np.array([500.0, 1.0, 1.0, 1.0])  # "同" 是这个人极常用的字
    slow = [("因此", -0.05), ("同时", -0.10)]
    base = _decoder(0.0).fuse(slow, [])
    warmed = SempreaDecoder(
        base_url="http://127.0.0.1:1", model="m", alpha=0.0, user_head=head, user_gamma=3.0
    ).fuse(slow, [])
    assert base[0][0] == "因此"
    assert warmed[0][0] == "同时", "用户高频字应该把它推到第一"


def test_user_head_absent_is_bit_identical() -> None:
    slow = [("同时", -1.0), ("因此", -2.0)]
    fast = [("同", -0.5)]
    a = _decoder(0.5).fuse(slow, fast)
    b = SempreaDecoder(base_url="http://127.0.0.1:1", model="m", alpha=0.5, user_head=None).fuse(
        slow, fast
    )
    assert a == b
