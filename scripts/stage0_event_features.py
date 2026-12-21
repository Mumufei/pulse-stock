# -*- coding: utf-8 -*-
"""A-feature extraction: event-type composition for rule/model text on the strict subset."""
from __future__ import annotations

import json
import sys
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path("/cold_disk/gaolinfei/pulse-stock")
sys.path.insert(0, str(BASE / "code/amis/scripts"))
sys.path.insert(0, str(BASE / "code/amis/backend"))
from stage0_build_dataset import (  # noqa: E402
    MIN_RELEVANCE, WINDOW_HOURS, dedupe_items, load_intel, load_model_quant,
)

EVENT_TYPES = ["EARNINGS", "ORDER_CONTRACT", "CAPEX_CAPACITY", "FINANCING", "SHAREHOLDER",
               "DIVIDEND_BUYBACK", "REGULATION_RISK", "POLICY_INDUSTRY", "RESEARCH_RATING", "OTHER"]


def main():
    dataset = BASE / "data/stage0_full/dataset_model/stage0_samples.csv"
    rows = pd.read_csv(dataset, usecols=["stock_code", "anchor_date", "split"], dtype={"stock_code": str})
    keys = pd.read_csv(BASE / "data/stage0_full/dataset_model/kit_stats/kit_stats.csv",
                       usecols=["stock_code", "anchor_date"], dtype={"stock_code": str})
    rows["anchor_date"] = rows["anchor_date"].astype(str)
    keys["anchor_date"] = keys["anchor_date"].astype(str)
    strict = rows.merge(keys.drop_duplicates(), on=["stock_code", "anchor_date"], how="inner")
    # use trading calendar from one full 30m raw file
    raw = json.loads((BASE / "data/stage0_full/raw_market/000001_30m_full.json").read_text(encoding="utf-8"))
    points = raw["points"] if isinstance(raw, dict) else raw
    calendar = {str(p["time"])[:10] for p in points}
    calendar.update(pd.bdate_range("2026-12-18", periods=60).strftime("%Y-%m-%d").tolist())
    model_map = load_model_quant(BASE / "data/stage1/qwen14b/full_infer/out/model_quant.jsonl")
    intel_dir = BASE / "data/stage0_full/intel_history"

    out_rows = []
    by_stock = strict.groupby("stock_code")
    for code, group in by_stock:
        items = load_intel(code, intel_dir, calendar)
        if not items:
            continue
        for item in items:
            key = str(item.get("content_hash") or item.get("text_hash") or "")
            if key in model_map:
                item["_model_quant"] = model_map[key]
        for _, row in group.iterrows():
            anchor = pd.Timestamp(row["anchor_date"]).tz_localize("Asia/Shanghai") + pd.Timedelta(hours=11, minutes=30)
            start = anchor - timedelta(hours=WINDOW_HOURS)
            eligible = [
                item for item in items
                if start <= item["_available_dt"] <= anchor
                and float(item.get("relevance_score") or 0) >= MIN_RELEVANCE
            ]
            kept = dedupe_items(eligible)
            rec = {"stock_code": str(row["stock_code"]), "anchor_date": str(row["anchor_date"])}
            for src, key, prefix in (("rule", "_quant", "rule"), ("model", "_model_quant", "model")):
                weights = {e: 0.0 for e in EVENT_TYPES}
                total = 0.0
                for item in kept:
                    quant = item.get(key)
                    if not quant:
                        continue
                    hours = max(0.0, (anchor - item["_available_dt"]).total_seconds() / 3600.0)
                    half_life = max(1e-6, float(quant.get("half_life_hours") or 48.0))
                    w = float(quant.get("impact_intensity") or 0.0) * float(quant.get("confidence") or 0.0) * 2.0 ** (-hours / half_life)
                    if w <= 0:
                        continue
                    event = str(quant.get("event_type") or "OTHER")
                    if event not in weights:
                        event = "OTHER"
                    weights[event] += w
                    total += w
                for event in EVENT_TYPES:
                    rec[f"{prefix}_event_{event}"] = round(weights[event] / total, 4) if total > 0 else 0.0
                rec[f"{prefix}_event_entropy"] = 0.0
                if total > 0:
                    probs = np.array([weights[e] / total for e in EVENT_TYPES if weights[e] > 0])
                    rec[f"{prefix}_event_entropy"] = round(float(-(probs * np.log(probs)).sum()), 4)
                rec[f"{prefix}_event_n"] = len([1 for item in kept if item.get(key) and total > 0])
            out_rows.append(rec)
    df = pd.DataFrame(out_rows)
    out = BASE / "data/stage0_full/dataset_model/text_event_features.csv"
    df.to_csv(out, index=False)
    print(json.dumps({"rows": len(df), "cols": len(df.columns), "out": str(out)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
