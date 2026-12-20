# -*- coding: utf-8 -*-
"""Evaluate a student quantifier against teacher/silver labels (not rule labels)."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.stats import pearsonr, spearmanr


def load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", required=True)
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--errors", default="")
    parser.add_argument("--teacher", required=True)
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()

    inputs = load_jsonl(Path(args.inputs))
    predictions = {str(row.get("content_hash") or ""): row for row in load_jsonl(Path(args.predictions))}
    teachers = {str(row.get("content_hash") or ""): row for row in load_jsonl(Path(args.teacher))}
    errors = load_jsonl(Path(args.errors)) if args.errors else []

    pairs = []
    for item in inputs:
        key = str(item.get("content_hash") or "")
        if key in predictions and key in teachers:
            pairs.append((predictions[key], teachers[key]))
    n_inputs = len(inputs)
    n_pred = len(predictions)
    n_teacher = len(teachers)
    n_pairs = len(pairs)

    if n_pairs:
        pred_event = [p.get("event_type") for p, _ in pairs]
        teach_event = [t.get("event_type") for _, t in pairs]
        pred_pol = np.array([float(p.get("polarity_score") or 0.0) for p, _ in pairs], dtype=float)
        teach_pol = np.array([float(t.get("polarity_score") or 0.0) for _, t in pairs], dtype=float)
        pred_imp = np.array([float(p.get("impact_intensity") or 0.0) for p, _ in pairs], dtype=float)
        teach_imp = np.array([float(t.get("impact_intensity") or 0.0) for _, t in pairs], dtype=float)
        pred_conf = np.array([float(p.get("confidence") or 0.0) for p, _ in pairs], dtype=float)
        teach_conf = np.array([float(t.get("confidence") or 0.0) for _, t in pairs], dtype=float)
        pred_hl = np.array([float(p.get("half_life_hours") or 0.0) for p, _ in pairs], dtype=float)
        teach_hl = np.array([float(t.get("half_life_hours") or 0.0) for _, t in pairs], dtype=float)
        event_agreement = float(np.mean([a == b for a, b in zip(pred_event, teach_event)]))
        sign_agreement = float(np.mean(np.sign(pred_pol) == np.sign(teach_pol)))
        polish = ~np.isclose(teach_pol, 0.0)
        if polish.any():
            sign_agreement_nonzero = float(np.mean(np.sign(pred_pol[polish]) == np.sign(teach_pol[polish])))
            polarity_sign = sign_agreement_nonzero
        else:
            polarity_sign = sign_agreement
        try:
            pearson = float(pearsonr(pred_pol, teach_pol).statistic)
        except Exception:
            pearson = None
        try:
            spearman = float(spearmanr(pred_pol, teach_pol).statistic)
        except Exception:
            spearman = None
        summary = {
            "sample_size": n_inputs,
            "predictions": n_pred,
            "teacher_labels": n_teacher,
            "paired": n_pairs,
            "prediction_errors": len(errors),
            "prediction_valid_rate": round(n_pred / max(1, n_inputs), 6),
            "evidence_valid_rate": round(float(np.mean([bool(p.get("evidence_valid")) for p, _ in pairs])), 6),
            "event_agreement": round(event_agreement, 6),
            "polarity_sign_agreement": round(polarity_sign, 6),
            "polarity_sign_agreement_all": round(sign_agreement, 6),
            "polarity_pearson": round(pearson, 6) if pearson is not None else None,
            "polarity_spearman": round(spearman, 6) if spearman is not None else None,
            "polarity_mae": round(float(np.mean(np.abs(pred_pol - teach_pol))), 6),
            "impact_mae": round(float(np.mean(np.abs(pred_imp - teach_imp))), 6),
            "confidence_mae": round(float(np.mean(np.abs(pred_conf - teach_conf))), 6),
            "half_life_mae": round(float(np.mean(np.abs(pred_hl - teach_hl))), 6),
            "prediction_event_counts": dict(Counter(pred_event)),
            "teacher_event_counts": dict(Counter(teach_event)),
        }
    else:
        summary = {
            "sample_size": n_inputs,
            "predictions": n_pred,
            "teacher_labels": n_teacher,
            "paired": 0,
            "prediction_errors": len(errors),
            "prediction_valid_rate": round(n_pred / max(1, n_inputs), 6),
        }
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "student_vs_teacher_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
