# -*- coding: utf-8 -*-
"""Low-power watcher for the K=16/q25 KiT rerun.

Sleeps 300s between checks; once both shards exit, merges them if possible and
writes a status file. It does not run heavy inference.
"""
from __future__ import annotations

import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

BASE = Path("/cold_disk/gaolinfei/pulse-stock")
OUT = BASE / "data/stage0_full/dataset_model/kit_stats_k16q25_stride5"
LOGF = BASE / "logs/kit_k16q25_watch.log"
STATUS = OUT / "watch_status.json"
PIDS = [2533464, 2533545]
EXPECTED = 5798


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def log(msg: str) -> None:
    line = f"{datetime.now(timezone.utc).isoformat()} {msg}"
    with LOGF.open("a", encoding="utf-8") as f:
        f.write(line + "\n")
    print(line, flush=True)


def main() -> None:
    log(f"watching pids={PIDS}; expected={EXPECTED}")
    while True:
        states = {p: alive(p) for p in PIDS}
        log(f"alive={states}")
        if not any(states.values()):
            break
        time.sleep(300)
    log("shards exited; merging")
    parts = sorted(OUT.glob("kit_stats_shard_*.jsonl"))
    rows = []
    for p in parts:
        with p.open(encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rows.append(json.loads(line))
    frame = pd.DataFrame(rows)
    if len(frame):
        frame = frame.drop_duplicates(["stock_code", "anchor_date"]).sort_values(["anchor_date", "stock_code"])
    frame.to_csv(OUT / "kit_stats_k16q25.csv", index=False)
    meta = {
        "shards": [p.name for p in parts],
        "rows": int(len(frame)),
        "stocks": int(frame["stock_code"].nunique()) if len(frame) else 0,
        "anchors": int(frame["anchor_date"].nunique()) if len(frame) else 0,
        "splits": frame.groupby("split").size().to_dict() if len(frame) and "split" in frame else {},
        "has_q25": "kit_q25" in frame.columns if len(frame) else False,
        "has_q75": "kit_q75" in frame.columns if len(frame) else False,
        "complete": bool(len(frame) >= EXPECTED),
        "finished_at": datetime.now(timezone.utc).isoformat(),
    }
    STATUS.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    log(f"merged rows={len(frame)} complete={meta['complete']}")


if __name__ == "__main__":
    main()
