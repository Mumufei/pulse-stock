import json
from pathlib import Path

import pandas as pd

BASE = Path("/cold_disk/gaolinfei/pulse-stock")
KIT = BASE / "third_party/KiT"
EXTRA = BASE / "data/stage0_full/kit_30m_extra"
EXTRA.mkdir(parents=True, exist_ok=True)
RAW = BASE / "data/stage0_full/raw_market"

inst = json.loads((KIT / "data_stage0/instruments.json").read_text(encoding="utf-8"))
universe = json.loads((BASE / "data/stage0_full/universe_csi300.json").read_text(encoding="utf-8"))
missing = []
for item in universe:
    code = str(item["code"])
    key = code + (".SH" if code.startswith(("600", "601", "603", "688")) else ".SZ")
    if key not in inst:
        missing.append(key)

written = []
absent = []
for key in missing:
    code = key.split(".")[0]
    raw_path = RAW / f"{code}_30m_full.json"
    if not raw_path.exists():
        absent.append(key)
        continue
    data = json.loads(raw_path.read_text(encoding="utf-8"))
    frame = pd.DataFrame(data["points"])
    frame["datetime"] = pd.to_datetime(frame["time"])
    frame = frame[["datetime", "open", "high", "low", "close", "volume"]]
    frame.to_parquet(EXTRA / f"{key}.parquet", index=False)
    written.append(key)

inst300 = dict(inst)
for key in missing:
    inst300[key] = {"market": "ashare", "sector": 0, "vocab_index": 0}
out_inst = BASE / "data/stage0_full/kit_instruments_300.json"
out_inst.write_text(json.dumps(inst300, ensure_ascii=False), encoding="utf-8")

meta = {
    "universe": len(universe),
    "existing": len(inst),
    "missing": len(missing),
    "raw_available": len(written),
    "raw_absent": len(absent),
    "total_instruments": len(inst300),
    "extra_dir": str(EXTRA),
    "instruments_300": str(out_inst),
    "absent_sample": absent[:10],
}
print(json.dumps(meta, ensure_ascii=False, indent=2))
