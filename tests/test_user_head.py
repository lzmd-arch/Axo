"""守卫：用户头（User Head）的三条判据里最容易假绿的一条——**冷启动无害**。

判据 U-1：`u` 为均匀、`u_sensor` 为零时，输出必须**逐位等于"只有两半的融合"**。

这条为什么值得单独测：冷启动时 `counts` 全零，如果 `log_prior` 老老实实算
`log(0)` 再裁剪到 `log(1e-12)`，那么**在我们词表里的 token 会拿到一个很大的负偏置，
不在词表里的拿 0**——于是"什么都没学"的头反而改变了排序。它不报错，只是答案变差。
"""

from __future__ import annotations

import numpy as np

from axo.llm.user_head import UserHead

VOCAB = {"北": 0, "岸": 1, "一": 2, "号": 3, "站": 4}


def test_cold_start_is_exactly_a_no_op() -> None:
    head = UserHead.cold_start(VOCAB)
    for token in ["北", "岸", "北岸", "完全不在词表里的字", "", "站"]:
        assert head.bias_for(token) == 0.0, f"{token!r} 在冷启动下被加了偏置"


def test_cold_start_does_not_change_the_ranking() -> None:
    """把冷启动的头套到一张分数表上，**排序与数值都不许动**。"""
    head = UserHead.cold_start(VOCAB)
    table = {"北": -1.0, "岸": -2.0, "完全不在词表里的字": -0.5}
    before = dict(table)
    for token in table:
        table[token] += 1.0 * head.bias_for(token)
    assert table == before


def test_head_does_something_once_it_has_seen_text() -> None:
    """反向守卫：**别为了过 U-1 让头永远返回 0**。"""
    head = UserHead.cold_start(VOCAB)
    head.update([0, 0, 0, 0, 1])
    assert head.bias_for("北") != head.bias_for("岸")
    assert head.bias_for("北") > head.bias_for("岸")


def test_sensor_channel_still_works_at_cold_start() -> None:
    """冷启动只是"用词先验"为空，**传感器通道该给分还是要给**。"""
    head = UserHead.cold_start(VOCAB, sensor_dim=2)
    head.sensor = np.zeros((2, len(VOCAB)), dtype=np.float64)
    head.sensor[:, 0] = [1.0, 0.0]
    head.sensors_now = np.array([1.0, 0.0], dtype=np.float64)
    assert head.bias_for("北") > 0.0
    assert head.bias_for("岸") == 0.0
