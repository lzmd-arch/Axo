"""千岁的信件窗口：看她的话（outbox），给她写信（inbox）。

她（BioSNN-Plug 的个体）只走文件，不碰网络：
    E:/world/bridge/outbox.jsonl     她 -> 你
    E:/world/bridge/inbox/*.json     你 -> 她

用法：
    python tools/qiansui_bridge.py --tail 20          # 她最近说的 20 句
    python tools/qiansui_bridge.py --watch            # 盯着看（每 2 秒）
    python tools/qiansui_bridge.py --send "你好"       # 给她写一封
"""

from __future__ import annotations

import argparse
import json
import pathlib
import time

ROOT = pathlib.Path("E:/world/bridge")


def tail(n: int = 20) -> list[dict]:
    p = ROOT / "outbox.jsonl"
    if not p.exists():
        return []
    rows = []
    for ln in p.read_text(encoding="utf-8").splitlines()[-max(1, n) :]:
        try:
            rows.append(json.loads(ln))
        except Exception:
            continue
    return rows


def send(text: str, who: str = "human") -> pathlib.Path:
    d = ROOT / "inbox"
    d.mkdir(parents=True, exist_ok=True)
    ts = time.time()
    p = d / f"{ts:.3f}-{who}.json"
    p.write_text(
        json.dumps({"ts": ts, "who": who, "text": text}, ensure_ascii=False),
        encoding="utf-8",
        newline="\n",
    )
    return p


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tail", type=int, default=0, help="打印她最近 n 句")
    ap.add_argument("--watch", action="store_true", help="持续看新出现的话")
    ap.add_argument("--send", default=None, help="给她写一封")
    ap.add_argument("--who", default="human")
    ap.add_argument("--interval", type=float, default=2.0)
    a = ap.parse_args()
    if a.send is not None:
        p = send(a.send, a.who)
        print(f"已投递：{p}")
        return 0
    if a.watch:
        seen = 0
        print(f"看着 {ROOT / 'outbox.jsonl'}（Ctrl+C 退出）")
        while True:
            rows = tail(10_000)
            for r in rows[seen:]:
                print(f"[{r.get('epoch')}] {r.get('text')}")
            seen = len(rows)
            time.sleep(a.interval)
    rows = tail(a.tail or 20)
    if not rows:
        print("（她还没说过话）")
    for r in rows:
        print(f"[{r.get('epoch')}] {r.get('text')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
