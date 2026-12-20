# -*- coding: utf-8 -*-
"""Prepare test-split input/teacher files for LoRA student evaluation."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--silver-dataset", required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument("--out-input", required=True)
    parser.add_argument("--out-teacher", required=True)
    args = parser.parse_args()

    rows = [json.loads(line) for line in Path(args.silver_dataset).read_text(encoding="utf-8").splitlines() if line.strip()]
    selected = [row for row in rows if row.get("split") == args.split]
    input_fields = (
        "content_hash", "stock_code", "stock_name", "source", "title",
        "clean_content", "content_kind", "published_at",
    )
    teacher_fields = (
        "content_hash", "stock_code", "source", "title", "published_at",
    )
    label_fields = (
        "event_type", "event_label", "polarity_score", "impact_intensity",
        "confidence", "half_life_hours", "evidence_span", "evidence_valid",
        "model_id", "prompt_version", "quant_version", "repaired", "half_life_source",
    )
    with Path(args.out_input).open("w", encoding="utf-8") as input_handle, Path(args.out_teacher).open("w", encoding="utf-8") as teacher_handle:
        for row in selected:
            input_handle.write(json.dumps({key: row.get(key) for key in input_fields}, ensure_ascii=False) + "\n")
            teacher = {key: row.get(key) for key in teacher_fields}
            teacher.update({key: (row.get("label") or {}).get(key) for key in label_fields})
            teacher_handle.write(json.dumps(teacher, ensure_ascii=False) + "\n")
    print(json.dumps({"split": args.split, "rows": len(selected), "out_input": args.out_input, "out_teacher": args.out_teacher}, ensure_ascii=False))


if __name__ == "__main__":
    main()
