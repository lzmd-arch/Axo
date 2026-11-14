"""权重下限：**下溢的记忆不能被静默淘汰**。"""

from __future__ import annotations


def test_floor_lifts_underflowed_weights():
    from axo.memory.weight_floor import MIN_WEIGHT, apply_floor

    assert apply_floor(3.9e-21) == MIN_WEIGHT
    assert apply_floor(0.0) == MIN_WEIGHT
    assert apply_floor(-1.0) == MIN_WEIGHT


def test_floor_keeps_healthy_weights():
    from axo.memory.weight_floor import apply_floor

    assert apply_floor(1.0) == 1.0
    assert apply_floor(0.5) == 0.5


def test_floor_is_nan_safe():
    from axo.memory.weight_floor import MIN_WEIGHT, apply_floor

    assert apply_floor(float("nan")) == MIN_WEIGHT
    assert apply_floor(None) == MIN_WEIGHT
