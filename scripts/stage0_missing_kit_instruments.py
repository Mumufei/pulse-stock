import json
from pathlib import Path

base = Path("/cold_disk/gaolinfei/pulse-stock")
inst = json.loads((base / "third_party/KiT/ckpt/step_market_284M/instruments.json").read_text(encoding="utf-8"))
universe = json.loads((base / "data/stage0_full/universe_csi300.json").read_text(encoding="utf-8"))
rows = []
for item in universe:
    code = str(item["code"])
    key = code + (".SH" if code.startswith(("600", "601", "603", "688")) else ".SZ")
    if key not in inst:
        rows.append({"stock_code": code, "kit_key": key, "name": item.get("name", "")})
out = base / "data/stage0_full/dataset_model/missing_kit_instruments.csv"
import csv
with out.open("w", encoding="utf-8", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["stock_code", "kit_key", "name"])
    w.writeheader(); w.writerows(rows)
print(json.dumps({"missing": len(rows), "out": str(out), "sample": rows[:5]}, ensure_ascii=False))
