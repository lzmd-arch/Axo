"""把**已经下溢**的记忆权重按现行有界衰减重新归一。

## 为什么需要它

现行 ``decayed_weight`` 是渐近式 ``floor + (w−floor)·exp(−Δ/τ)``，但它只**往下**结算：
对一条已经小于 ``floor`` 的记录，结算值虽然**比原值大**，``apply_decay`` 却因为
``settled >= weight - eps`` 而**不写回**。结果就是：公式改了，历史条目照旧卡在 1e-21。

真库实测（2026-11-15，336 条）：**233 条（69%）权重 < 0.01**，最小值 2.2e-49。

## 怎么重归一

**从原语重算**，不是拍一个数：以"上次被用到"（``max(last_access_ts, created_at)``）
为起点，用**同一个**有界衰减公式从 ``base=1.0`` 衰减到当前时刻。这样

- 最近被召回过的落回高位（保留排序，不是把所有条目拍平成 floor）；
- 很久没动过的落到 floor 附近；
- 公式、地板、各层半衰期**全部复用 `memcore` 的常量**，没有第二套口径。

## 用法

    python tools/renormalize_weights.py                 # 只报告，不写
    python tools/renormalize_weights.py --db 副本.db --apply
"""

from __future__ import annotations

import argparse
import math
import shutil
import sqlite3
import time
from pathlib import Path

from memcore.types import DECAY_TAU_TO_HALF_LIFE, MIN_DECAYED_WEIGHT, Tier

HALF_LIFE = {t.value: t.half_life_days for t in Tier}


def span_days(tier: str) -> float:
    hl = HALF_LIFE.get(tier, 0.0)
    if not math.isfinite(hl):
        return float("inf")
    return max(hl, 1e-6) * DECAY_TAU_TO_HALF_LIFE


def new_weight(tier: str, last_used: float, now: float, floor: float) -> float:
    span = span_days(tier)
    if not math.isfinite(span):
        return 1.0
    delta_days = max(now - last_used, 0.0) / 86400.0
    return floor + (1.0 - floor) * math.exp(-delta_days / span)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="D:/AxoData/memory/mem.db")
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--floor", type=float, default=MIN_DECAYED_WEIGHT)
    args = ap.parse_args()
    path = Path(args.db)
    if not path.exists():
        raise SystemExit(f"找不到 {path}")

    if args.apply:
        bak = path.with_suffix(path.suffix + ".pre-renorm.bak")
        shutil.copy2(path, bak)
        print(f"已备份 → {bak}")

    con = sqlite3.connect(f"file:{path}", uri=True)
    cur = con.cursor()
    rows = cur.execute(
        "select memory_id, tier, created_at, last_access_ts, weight, pinned from memories"
    ).fetchall()
    now = time.time()
    todo = []
    for mid, tier, created, accessed, w, pinned in rows:
        if pinned or tier == "cold" or w >= args.floor:
            continue
        todo.append(
            (mid, tier, new_weight(tier, max(accessed or 0, created or 0), now, args.floor))
        )

    before = sorted(w for *_, w, _p in [(r[0], r[1], r[2], r[3], r[4], r[5]) for r in rows])
    print(f"总条目 {len(rows)}；权重 < floor({args.floor}) 的 **{len(todo)}** 条将重算")
    print(f"  重算前：min {before[0]:.3e}  中位 {before[len(before) // 2]:.3e}")
    if todo:
        after = sorted(t[2] for t in todo)
        print(
            f"  重算后：min {after[0]:.3f}  中位 {after[len(after) // 2]:.3f}  max {after[-1]:.3f}"
        )
        per = {}
        for _m, tier, _v in todo:
            per[tier] = per.get(tier, 0) + 1
        print(f"  按层：{per}")

    if args.apply and todo:
        cur.executemany(
            "UPDATE memories SET weight = ?, last_decay_ts = ? WHERE memory_id = ?",
            [(v, now, m) for m, _t, v in todo],
        )
        con.commit()
        print(f"已写回 {len(todo)} 条")
    elif todo:
        print("（dry-run，未写库；加 --apply 才写）")
    con.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
