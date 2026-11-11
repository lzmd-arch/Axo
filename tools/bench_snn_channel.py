"""把 SNN 编码服务当成**第三路召回通道**，在金标准上量 hit@K。

对比对象（本机实测，`tools/bench_recall.py`）：

| 通道 | hit@1 | hit@5 |
| :--- | ---: | ---: |
| 纯词法（SDR） | 0.8961 | 0.9351 |
| 词法 + semantic(nomic 768d) | 0.8312 | 0.9091 |

**注意：加语义通道反而掉 6.5pp。** 那 208 条记忆是"每五分钟/十分钟/十五分钟"式的
近重复句，是词法任务的形状；语义编码天然把它们糊在一起。逐类看，词法在
`name_number` 上 30/30，只在 `paraphrase`（n=5）掉到 0.20。

所以本脚本的**真实用途不是比总分**，而是回答一个问题：
**在有改述、词面不重叠的那些查询上，SNN 的特征能不能赢过词法。**

用法::

    python tools/bench_snn_channel.py                 # 本机服务
    python tools/bench_snn_channel.py --host http://127.0.0.1:18734
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from axo.llm.snn_embed import SnnEmbeddingBackend, probe

GOLD = Path(__file__).resolve().parents[1] / "benchmarks" / "gold"
BASELINE = {"lexical": (0.8961, 0.9351), "lexical+semantic": (0.8312, 0.9091)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="SNN 召回通道的 hit@K")
    parser.add_argument("--host", default="http://127.0.0.1:18734")
    parser.add_argument("--gold", type=Path, default=GOLD)
    parser.add_argument("--batch", type=int, default=16)
    args = parser.parse_args(argv)

    info = probe(args.host)
    print(f"服务：{info['space_id']}（step {info['step']}，{info['device']}）", flush=True)
    backend = SnnEmbeddingBackend(
        dim=info["dim"], host=args.host, space_id=info["space_id"], batch_size=args.batch
    )

    memories = [
        json.loads(x) for x in (args.gold / "memories.jsonl").read_text("utf-8").splitlines()
    ]
    queries = [json.loads(x) for x in (args.gold / "queries.jsonl").read_text("utf-8").splitlines()]
    print(f"语料 {len(memories)} 条 / 查询 {len(queries)} 条", flush=True)

    table = backend.embed([m["content"] for m in memories])
    per_category: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    hits1 = hits5 = 0
    rr = 0.0
    counted = 0
    batch = 16
    for start in range(0, len(queries), batch):
        window = queries[start : start + batch]
        vectors = backend.embed([q["query"] for q in window])
        for query, vector in zip(window, vectors, strict=True):
            if not query.get("expect"):
                continue
            scores = table @ vector
            order = np.argsort(-scores)
            ranked = [memories[i]["id"] for i in order]
            want = set(query["expect"])
            position = next((r for r, rid in enumerate(ranked) if rid in want), None)
            hits1 += int(position == 0)
            hits5 += int(position is not None and position < 5)
            rr += (1.0 / (position + 1)) if position is not None else 0.0
            counted += 1
            cell = per_category[query.get("category", "?")]
            cell[0] += int(position == 0)
            cell[1] += 1

    n = max(counted, 1)
    print(
        f"\nSNN 通道：hit@1 {hits1 / n:.4f}  hit@5 {hits5 / n:.4f}  MRR {rr / n:.4f}  (n={counted})"
    )
    print(
        f"对照：词法 {BASELINE['lexical'][0]:.4f} / {BASELINE['lexical'][1]:.4f}；"
        f"词法+语义 {BASELINE['lexical+semantic'][0]:.4f} / {BASELINE['lexical+semantic'][1]:.4f}"
    )
    print("\n逐类 hit@1：")
    for name, (hit, total) in sorted(per_category.items()):
        print(f"  {name:18s} {hit}/{total}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
