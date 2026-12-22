import json
import sys
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path("/cold_disk/gaolinfei/pulse-stock")
sys.path.insert(0, str(BASE / "code/amis/scripts"))
sys.path.insert(0, str(BASE / "code/amis/backend"))
from stage0_build_dataset import MIN_RELEVANCE, WINDOW_HOURS, aggregate_quant, dedupe_items, load_intel, load_model_quant

DM = BASE / "data/stage0_full/dataset_model"
# K16 anchors
k = pd.read_csv(DM / "kit_stats_k16q25_300.csv", usecols=["stock_code", "anchor_date"], dtype={"stock_code": str})
k["anchor_date"] = k["anchor_date"].astype(str)
r2 = load_model_quant(BASE / "data/stage1/r2_rule/full_infer_big_out/model_quant.jsonl")
calendar = set()
raw = json.loads((BASE / "data/stage0_full/raw_market/000001_30m_full.json").read_text(encoding="utf-8"))
points = raw["points"] if isinstance(raw, dict) else raw
calendar.update(str(p["time"])[:10] for p in points)
calendar.update(pd.bdate_range("2026-12-18", periods=60).strftime("%Y-%m-%d").tolist())
intel_dir = BASE / "data/stage0_full/intel_history"

rows = []
for code, group in k.groupby("stock_code", sort=False):
    items = load_intel(code, intel_dir, calendar)
    for item in items:
        key = str(item.get("content_hash") or item.get("text_hash") or "")
        if key in r2:
            item["_model_quant"] = r2[key]
    for _, row in group.iterrows():
        anchor = pd.Timestamp(row["anchor_date"]).tz_localize("Asia/Shanghai") + pd.Timedelta(hours=11, minutes=30)
        start = anchor - timedelta(hours=WINDOW_HOURS)
        eligible = [it for it in items if start <= it["_available_dt"] <= anchor and float(it.get("relevance_score") or 0) >= MIN_RELEVANCE]
        kept = dedupe_items(eligible)
        q = aggregate_quant(kept, anchor, "_model_quant")
        total_w = 0.0; cov_w = 0.0
        for it in kept:
            quant = it["_quant"]
            hours = max(0.0, (anchor - it["_available_dt"]).total_seconds() / 3600.0)
            decay = 2.0 ** (-hours / max(1e-6, float(quant.get("half_life_hours") or 48.0)))
            w = float(quant.get("impact_intensity") or 0) * float(quant.get("confidence") or 0) * decay
            total_w += w
            if it.get("_model_quant"):
                cov_w += w
        rows.append({
            "stock_code": str(row["stock_code"]), "anchor_date": str(row["anchor_date"]),
            "S_ext_r2": q["S_ext"], "I_ext_r2": q["I_ext"], "D_ext_r2": q["D_ext"],
            "bull_ratio_r2": q["bull_ratio"], "text_n_r2": q["n"], "text_coverage_r2": round(cov_w / total_w, 3) if total_w > 0 else 0.0,
        })
    if (len(rows) % 2000) < 1000:
        print(code, len(rows), flush=True)
df = pd.DataFrame(rows)
out = DM / "text_r2_big_features_300.csv"
df.to_csv(out, index=False)
print(json.dumps({"rows": len(df), "stocks": df.stock_code.nunique(), "out": str(out), "r2_records": len(r2)}, ensure_ascii=False))

