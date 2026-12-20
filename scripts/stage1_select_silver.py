# -*- coding: utf-8 -*-
"""Select a stratified silver-label corpus for Qwen-LoRA distillation.

Roughly per-stock balanced: up to ``--per-stock`` documents per stock, with a
small quota for CNINFO announcements and the rest financial news.  Documents
appearing in the existing 107-item evaluation sample are always excluded.
"""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path


def load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--intel-dir", required=True)
    parser.add_argument("--exclude-sample", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--per-stock", type=int, default=10)
    parser.add_argument("--cninfo-per-stock", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min-relevance", type=float, default=0.45)
    args = parser.parse_args()

    excluded = {str(item.get("content_hash") or "") for item in load_jsonl(Path(args.exclude_sample))}
    by_stock: dict[str, list[dict]] = {}
    seen: set[str] = set()
    for path in sorted(Path(args.intel_dir).glob("*.jsonl")):
        for item in load_jsonl(path):
            key = str(item.get("content_hash") or "")
            if not key or key in seen or key in excluded:
                continue
            if float(item.get("relevance_score") or 0) < args.min_relevance:
                continue
            if not str(item.get("title") or "").strip() or not str(item.get("clean_content") or item.get("raw_content") or "").strip():
                continue
            seen.add(key)
            by_stock.setdefault(str(item.get("stock_code") or ""), []).append(item)

    selected: list[dict] = []
    rng = random.Random(args.seed)
    stats = []
    for code in sorted(by_stock):
        items = by_stock[code]
        announcements = [it for it in items if it.get("source") == "cninfo"]
        news = [it for it in items if it.get("source") != "cninfo"]
        rng.shuffle(announcements)
        rng.shuffle(news)
        chosen = announcements[: min(args.cninfo_per_stock, len(announcements))]
        remaining = max(0, args.per_stock - len(chosen))
        chosen += news[:remaining]
        if len(chosen) < args.per_stock:
            rest = [it for it in items if it.get("content_hash") not in {c.get("content_hash") for c in chosen}]
            rng.shuffle(rest)
            chosen += rest[: args.per_stock - len(chosen)]
        selected.extend(chosen)
        stats.append({
            "code": code,
            "stock_name": chosen[0].get("stock_name") if chosen else "",
            "selected": len(chosen),
            "source_counts": dict(Counter(str(it.get("source")) for it in chosen)),
        })

    selected.sort(key=lambda it: (str(it.get("published_at") or ""), str(it.get("content_hash") or "")))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as handle:
        for item in selected:
            keep = {
                key: item.get(key)
                for key in (
                    "content_hash", "stock_code", "stock_name", "source", "source_type", "source_id",
                    "title", "clean_content", "content_kind", "url", "published_at", "relevance_score",
                )
            }
            handle.write(json.dumps(keep, ensure_ascii=False) + "\n")
    manifest = {
        "input_dir": str(args.intel_dir),
        "exclude_sample": str(args.exclude_sample),
        "excluded_eval_hashes": len(excluded),
        "per_stock": args.per_stock,
        "cninfo_per_stock": args.cninfo_per_stock,
        "stocks_with_candidates": len(by_stock),
        "selected_total": len(selected),
        "source_counts": dict(Counter(str(it.get("source")) for it in selected)),
        "stocks": stats,
    }
    (out.parent / "silver_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: manifest[k] for k in ("stocks_with_candidates", "selected_total", "source_counts")}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
