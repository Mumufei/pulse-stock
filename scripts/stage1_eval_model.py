# -*- coding: utf-8 -*-
"""Stage 1: compare model quantification against the rule baseline."""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
STAGE1 = Path(__file__).resolve().parents[2] / "stage1"
sys.path.insert(0, str(REPO / "backend"))

from app.sentiment import quantify_item  # noqa: E402


def load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def sign_bucket(value: float) -> str:
    if value > 0.1:
        return "positive"
    if value < -0.1:
        return "negative"
    return "neutral"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample", default=str(STAGE1 / "model_quant" / "sample_input.jsonl"))
    parser.add_argument("--model-quant", default=str(STAGE1 / "model_quant" / "model_quant.jsonl"))
    parser.add_argument("--errors", default=str(STAGE1 / "model_quant" / "model_quant_errors.jsonl"))
    parser.add_argument("--out-dir", default=str(STAGE1 / "model_quant"))
    args = parser.parse_args()
    sample = {str(item.get("content_hash")): item for item in load_jsonl(Path(args.sample))}
    model_records = {str(item.get("content_hash")): item for item in load_jsonl(Path(args.model_quant))}
    errors = load_jsonl(Path(args.errors))
    rows = []
    for key, item in sample.items():
        rule = quantify_item(item)
        model = model_records.get(key)
        rows.append(
            {
                "content_hash": key,
                "stock_code": item.get("stock_code"),
                "source": item.get("source"),
                "content_kind": item.get("content_kind"),
                "published_at": item.get("published_at"),
                "title": item.get("title"),
                "clean_content": (str(item.get("clean_content") or "")[:1200]),
                "rule_event": rule.get("event_type"),
                "rule_polarity": rule.get("polarity_score"),
                "rule_impact": rule.get("impact_intensity"),
                "rule_confidence": rule.get("confidence"),
                "rule_evidence": rule.get("evidence_span"),
                "model_event": model.get("event_type") if model else None,
                "model_polarity": model.get("polarity_score") if model else None,
                "model_impact": model.get("impact_intensity") if model else None,
                "model_confidence": model.get("confidence") if model else None,
                "model_half_life": model.get("half_life_hours") if model else None,
                "model_evidence": model.get("evidence_span") if model else None,
                "model_evidence_valid": model.get("evidence_valid") if model else None,
                "model_repaired": model.get("repaired") if model else None,
                "model_valid": bool(model),
                "model_raw_response": model.get("raw_response") if model else None,
            }
        )
    frame = pd.DataFrame(rows)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out_dir / "rule_vs_model.csv", index=False, encoding="utf-8-sig")

    valid = frame[frame["model_valid"]].copy()
    summary = {
        "sample_size": int(len(frame)),
        "model_valid": int(len(valid)),
        "model_errors": int(len(errors)),
        "model_valid_rate": round(float(len(valid) / len(frame)), 4) if len(frame) else 0.0,
        "evidence_valid_rate": round(float(valid["model_evidence_valid"].fillna(False).mean()), 4) if len(valid) else None,
        "repaired_count": int(valid["model_repaired"].fillna(False).sum()) if len(valid) else 0,
        "repaired_rate": round(float(valid["model_repaired"].fillna(False).mean()), 4) if len(valid) else None,
        "event_agreement": round(float((valid["rule_event"] == valid["model_event"]).mean()), 4) if len(valid) else None,
        "polarity_sign_agreement": round(
            float((valid["rule_polarity"].map(sign_bucket) == valid["model_polarity"].map(sign_bucket)).mean()), 4
        ) if len(valid) else None,
        "polarity_corr_pearson": round(float(valid["rule_polarity"].corr(valid["model_polarity"])), 4) if len(valid) > 2 else None,
        "polarity_corr_spearman": round(float(valid["rule_polarity"].corr(valid["model_polarity"], method="spearman")), 4) if len(valid) > 2 else None,
        "polarity_mae": round(float((valid["rule_polarity"] - valid["model_polarity"]).abs().mean()), 4) if len(valid) else None,
    }
    if len(valid):
        summary["model_distribution"] = {
            "mean_polarity": round(float(valid["model_polarity"].mean()), 4),
            "std_polarity": round(float(valid["model_polarity"].std()), 4),
            "mean_impact": round(float(valid["model_impact"].mean()), 4),
            "mean_confidence": round(float(valid["model_confidence"].mean()), 4),
            "event_counts": {k: int(v) for k, v in valid["model_event"].value_counts().items()},
        }
        summary["rule_distribution"] = {
            "mean_polarity": round(float(valid["rule_polarity"].mean()), 4),
            "std_polarity": round(float(valid["rule_polarity"].std()), 4),
            "event_counts": {k: int(v) for k, v in valid["rule_event"].value_counts().items()},
        }
    (out_dir / "eval_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    # 50-row human spot-check template
    rng = random.Random(42)
    idx = list(range(len(frame)))
    rng.shuffle(idx)
    spot = frame.iloc[idx[:50]].copy()
    spot["human_polarity"] = ""
    spot["human_event"] = ""
    spot["human_agree_with_model"] = ""
    spot["notes"] = ""
    spot[
        ["content_hash", "stock_code", "source", "content_kind", "published_at", "title",
         "rule_event", "rule_polarity", "model_event", "model_polarity", "model_evidence",
         "human_polarity", "human_event", "human_agree_with_model", "notes"]
    ].to_csv(out_dir / "spotcheck_50.csv", index=False, encoding="utf-8-sig")

    # markdown examples (first 12 valid, deterministically ordered)
    lines = ["# Stage 1 rule vs model examples", ""]
    for _, row in valid.sort_values(["stock_code", "published_at"]).head(12).iterrows():
        lines.append(f"- **{row['title']}**")
        lines.append(
            f"  - rule: {row['rule_event']} / polarity {row['rule_polarity']:.3f} / impact {row['rule_impact']:.2f}"
        )
        lines.append(
            f"  - model: {row['model_event']} / polarity {row['model_polarity']:.3f} / impact {row['model_impact']:.2f} / confidence {row['model_confidence']:.2f}"
        )
        lines.append(f"  - evidence: {row['model_evidence']}")
    (out_dir / "examples.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
