"""Export the latest Stage-5 M1 tickets for the read-only web panel.

The Stage-5 aggregate is produced outside this repo. This script takes the
latest anchor snapshot (300 HS300 names by default) and writes a compact JSON
file that the FastAPI backend can serve without pandas/pyarrow at runtime.

Example:
    python scripts/build_stage5_web_payload.py \
        --input ../../../output/stage5/aggregate.parquet \
        --output backend/app/data/stage5_m1_latest.json
"""
from __future__ import annotations

import argparse
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


FIELDS = [
    "snapshot_id",
    "stock_code",
    "anchor_ts",
    "anchor_date",
    "split",
    "n_active",
    "n_buy",
    "n_hold",
    "n_sell",
    "p_buy",
    "p_hold",
    "p_sell",
    "active_rate",
    "mu_swarm",
    "h_norm",
    "polar",
    "p_max",
    "target_pos_buy",
    "stop_loss_pct",
    "take_profit_pct",
    "horizon_bars",
    "max_position",
    "action_code",
    "action",
    "gate_reason",
    "target_weight",
    "target_pos_ci_low",
    "target_pos_ci_high",
    "top_drivers",
    "kit_source",
]


def clean(value):
    if value is None:
        return None
    if isinstance(value, float) and not math.isfinite(value):
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    if hasattr(value, "item"):
        value = value.item()
    if isinstance(value, (pd.Timestamp, datetime)):
        return value.isoformat()
    return value


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Stage-5 aggregate parquet")
    parser.add_argument("--output", required=True, help="Output JSON path")
    parser.add_argument("--date", default=None, help="Anchor date; default: latest")
    parser.add_argument(
        "--source-label",
        default="output/stage5/aggregate.parquet",
        help="Public provenance label stored in metadata",
    )
    args = parser.parse_args()

    frame = pd.read_parquet(args.input)
    if "anchor_date" not in frame.columns:
        raise SystemExit("anchor_date column is required")
    frame["anchor_date"] = frame["anchor_date"].astype(str)
    latest = args.date or frame["anchor_date"].max()

    subset = frame[frame["anchor_date"] == latest].copy()
    if subset.empty:
        raise SystemExit(f"No rows for anchor date {latest}")
    subset = subset.drop_duplicates("stock_code").sort_values("stock_code")

    tickets = {}
    for row in subset.to_dict(orient="records"):
        rec = {key: clean(row.get(key)) for key in FIELDS if key in row}
        if rec.get("top_drivers"):
            try:
                rec["top_drivers"] = json.loads(rec["top_drivers"])
            except (TypeError, json.JSONDecodeError):
                rec["top_drivers"] = []
        tickets[str(rec["stock_code"]).zfill(6)] = rec

    payload = {
        "meta": {
            "model": "M1 36-role equal-weight Swarm",
            "stage": 5,
            "mode": "offline_research",
            "snapshot_date": latest,
            "n_stocks": len(tickets),
            "source": args.source_label,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "disclaimer": (
                "阶段5 M1离线研究结果，最新可用锚点快照；不是实时信号，"
                "不是投资建议，不代表完整交易闭环。"
            ),
        },
        "tickets": tickets,
    }

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {output} ({len(tickets)} tickets, anchor={latest})")


if __name__ == "__main__":
    main()
