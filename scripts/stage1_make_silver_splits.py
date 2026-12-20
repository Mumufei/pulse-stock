# -*- coding: utf-8 -*-
"""Join teacher labels with inputs and prepare time-ordered LoRA splits.

This does not train anything; it only creates a manifest/dataset that a later
LoRA run can consume.  Splits are 80/10/10 by published_at order (with hash
tie-breaking) so the validation/test sets are later in time than train.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path


def load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--labels", required=True)
    parser.add_argument("--out-jsonl", required=True)
    parser.add_argument("--out-summary", required=True)
    args = parser.parse_args()

    inputs = load_jsonl(Path(args.input))
    labels = {str(item.get("content_hash") or ""): item for item in load_jsonl(Path(args.labels))}
    rows = []
    missing = 0
    for item in inputs:
        key = str(item.get("content_hash") or "")
        label = labels.get(key)
        if not label:
            missing += 1
            continue
        merged = {
            "content_hash": key,
            "stock_code": item.get("stock_code"),
            "stock_name": item.get("stock_name"),
            "source": item.get("source"),
            "title": item.get("title"),
            "clean_content": item.get("clean_content"),
            "content_kind": item.get("content_kind"),
            "published_at": item.get("published_at"),
            "label": {
                key: label.get(key)
                for key in (
                    "event_type", "event_label", "polarity_score", "impact_intensity",
                    "confidence", "half_life_hours", "evidence_span", "evidence_valid",
                    "model_id", "prompt_version", "quant_version",
                )
            },
        }
        rows.append(merged)
    rows.sort(key=lambda row: (str(row.get("published_at") or ""), str(row.get("content_hash") or "")))
    total = len(rows)
    n_train = int(total * 0.8)
    n_valid = int(total * 0.9)
    for idx, row in enumerate(rows):
        row["split"] = "train" if idx < n_train else ("valid" if idx < n_valid else "test")
    out_jsonl = Path(args.out_jsonl)
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with out_jsonl.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    summary = {
        "inputs": len(inputs),
        "labels": len(labels),
        "matched": total,
        "missing_labels": missing,
        "split_counts": dict(Counter(row["split"] for row in rows)),
        "split_dates": {
            split: [
                min((row["published_at"] for row in rows if row["split"] == split), default=None),
                max((row["published_at"] for row in rows if row["split"] == split), default=None),
            ]
            for split in ("train", "valid", "test")
        },
        "event_counts": dict(Counter(row["label"]["event_type"] for row in rows)),
        "source_counts": dict(Counter(row.get("source") for row in rows)),
    }
    Path(args.out_summary).write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
