import json
from pathlib import Path

import pandas as pd

base = Path("/cold_disk/gaolinfei/pulse-stock/data/stage0_full/dataset_model")
parts = sorted((base / "kit_stats").glob("kit_stats_shard_*.jsonl"))
rows = []
for p in parts:
    with p.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
frame = pd.DataFrame(rows).drop_duplicates(["stock_code", "anchor_date"]).sort_values(["anchor_date", "stock_code"])
out = base / "kit_stats" / "kit_stats.csv"
frame.to_csv(out, index=False)
meta = {
    "shards": [p.name for p in parts],
    "rows": len(frame),
    "stocks": int(frame["stock_code"].nunique()),
    "splits": frame.groupby("split").size().to_dict(),
    "anchor_min": str(frame["anchor_date"].min()),
    "anchor_max": str(frame["anchor_date"].max()),
}
(base / "kit_stats" / "kit_stats_summary.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(meta, ensure_ascii=False, indent=2))
