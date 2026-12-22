import json
import sys
from pathlib import Path

base = Path("/cold_disk/gaolinfei/pulse-stock")
sys.path.insert(0, str(base / "code/amis/backend"))
from app.sentiment import quantify_item

src = base / "data/stage1/qwen14b/silver/silver_dataset.jsonl"
out = base / "data/stage1/r2_rule/silver_rule_dataset.jsonl"
out.parent.mkdir(parents=True, exist_ok=True)
rows = []
bad = 0
for line in src.read_text(encoding="utf-8").splitlines():
    if not line.strip():
        continue
    row = json.loads(line)
    q = quantify_item(row)
    label = {k: q.get(k) for k in ["event_type", "polarity_score", "impact_intensity", "confidence", "half_life_hours", "evidence_span"]}
    if any(v is None for v in label.values()):
        bad += 1
        continue
    row["label"] = label
    row["label_source"] = "rule-v1"
    rows.append(row)
out.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
print(len(rows), bad, out)
