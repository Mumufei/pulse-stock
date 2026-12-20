# -*- coding: utf-8 -*-
"""Stage 1: model-based text quantification (offline, local LLM).

Runs a local instruction-tuned model (Qwen2.5-1.5B-Instruct by default) over a
deterministic sample of backfilled + live intel, producing the same fields as
the rule quantifier (event_type / polarity / impact / confidence / half_life /
evidence_span).  Output is a JSONL cache keyed by content_hash.

This script intentionally lives in a separate ML environment (see stage1/.venv);
the deployed web service consumes cached model outputs later and falls back to
the rule quantifier when a record is missing.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sqlite3
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO = Path(__file__).resolve().parents[1]
STAGE1 = Path(__file__).resolve().parents[2] / "stage1"
STAGE0 = Path(__file__).resolve().parents[2] / "stage0"
sys.path.insert(0, str(REPO / "backend"))

from app.sentiment import EVENT_LABELS  # noqa: E402

EVENT_TYPES = list(EVENT_LABELS.keys())
EVENT_LABEL_TO_CODE = {label: code for code, label in EVENT_LABELS.items()}

SYSTEM_PROMPT = """你是A股情报抽取器。只根据输入的标题和正文判断，不编造事实。只输出一个JSON对象（不要代码块、不要解释），字段固定为：
event_type（只能取 EARNINGS, ORDER_CONTRACT, CAPEX_CAPACITY, FINANCING, SHAREHOLDER, DIVIDEND_BUYBACK, REGULATION_RISK, POLICY_INDUSTRY, RESEARCH_RATING, OTHER 之一）、polarity_score（-1到1，利好为正）、impact_intensity（0到1）、confidence（0到1）、half_life_hours（8到720）、evidence_span（不超过40字，必须逐字摘自本次输入，不能使用示例中的文字）。"""

FEW_SHOT = [
    {
        "role": "user",
        "content": "标题：公司中标5亿元订单\n正文：公司近日中标某项目，合同金额约5亿元。",
    },
    {
        "role": "assistant",
        "content": '{"event_type":"ORDER_CONTRACT","polarity_score":0.6,"impact_intensity":0.6,"confidence":0.8,"half_life_hours":240,"evidence_span":"中标某项目"}',
    },
    {
        "role": "user",
        "content": "标题：公司收到证监会立案告知书\n正文：因涉嫌信息披露违法违规，公司被立案调查。",
    },
    {
        "role": "assistant",
        "content": '{"event_type":"REGULATION_RISK","polarity_score":-0.85,"impact_intensity":0.85,"confidence":0.9,"half_life_hours":480,"evidence_span":"被立案调查"}',
    },
]

TEACHER_SYSTEM_PROMPT = """你是A股场外情报量化器。只根据输入的标题和正文判断，不编造事实。只输出一个JSON对象（不要代码块、不要解释），字段固定为：
event_type：选最直接、最主要的一个事件类型：
- EARNINGS：财报、业绩预告/快报、营收/利润数据
- ORDER_CONTRACT：中标、签订合同/订单、战略合作协议
- CAPEX_CAPACITY：产能扩张、项目投资/建设、设备采购
- FINANCING：公司自身融资行为（定增、配股、可转债、发债、银行授信、贷款等）；不要把市场资金流入/流出、主力资金流向、行业资金榜当成FINANCING
- SHAREHOLDER：股东增持/减持、股权转让、控制权变动
- DIVIDEND_BUYBACK：分红、派息、回购
- REGULATION_RISK：立案、监管处罚、问询、诉讼、退市风险、违规；不要把普通行情下跌或资金流出当成REGULATION_RISK
- POLICY_INDUSTRY：行业政策、补贴、产业规划（非单一公司事件）
- RESEARCH_RATING：券商研报、评级、目标价
- OTHER：行情/板块涨跌、资金流向榜、观点评论、没有明确公司事件的内容
其余字段：polarity_score（-1到1，利好为正）、impact_intensity（0到1）、confidence（0到1）、half_life_hours（8到720）、evidence_span（不超过40字，必须逐字摘自本次输入，不能使用示例中的文字）。"""

TEACHER_FEW_SHOT = FEW_SHOT + [
    {
        "role": "user",
        "content": "标题：食品饮料行业资金流出榜：贵州茅台等5股净流出超亿元\n正文：行业资金流向数据显示，食品饮料行业主力资金净流出，贵州茅台等5股净流出超亿元。",
    },
    {
        "role": "assistant",
        "content": '{"event_type":"OTHER","polarity_score":-0.3,"impact_intensity":0.25,"confidence":0.8,"half_life_hours":24,"evidence_span":"行业资金流出榜"}',
    },
]

PROMPT_CONFIG = {
    "v2": (SYSTEM_PROMPT, FEW_SHOT),
    "teacher-v3": (TEACHER_SYSTEM_PROMPT, TEACHER_FEW_SHOT),
    # Student prompt: keep the teacher-v3 event definitions, but drop the
    # few-shot examples so a 1024-token training sequence keeps almost all
    # input content.  The student learns the JSON format from 3k SFT targets.
    "student-v1": (TEACHER_SYSTEM_PROMPT, []),
}


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def load_all_items(per_stock: int, seed: int, include_live: bool) -> list[dict]:
    by_stock: dict[str, list[dict]] = {}
    intel_dir = STAGE0 / "intel_history"
    for path in sorted(intel_dir.glob("*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            item = json.loads(line)
            if float(item.get("relevance_score") or 0) < 0.45:
                continue
            if not str(item.get("title") or "").strip():
                continue
            by_stock.setdefault(str(item["stock_code"]), []).append(item)
    sample: list[dict] = []
    rng = random.Random(seed)
    for code, items in sorted(by_stock.items()):
        cninfo = [it for it in items if it.get("source") == "cninfo"]
        news = [it for it in items if it.get("source") != "cninfo"]
        chosen: list[dict] = []
        # up to 3 announcements, spread by date
        cninfo = sorted(cninfo, key=lambda it: str(it.get("published_at") or ""))
        if cninfo:
            if len(cninfo) <= 3:
                chosen.extend(cninfo)
            else:
                idx = [round(i * (len(cninfo) - 1) / 2) for i in range(3)]
                chosen.extend(cninfo[i] for i in idx)
        # news: evenly spread by date, deterministic
        news = sorted(news, key=lambda it: str(it.get("published_at") or ""))
        remaining = max(0, per_stock - len(chosen))
        if news and remaining:
            if len(news) <= remaining:
                picked = news
            else:
                picked = [news[round(i * (len(news) - 1) / (remaining - 1))] for i in range(remaining)] if remaining > 1 else [news[len(news) // 2]]
            chosen.extend(picked)
        sample.extend(chosen)
    if include_live:
        db_path = REPO / "backend" / "data" / "stock_intel.db"
        if db_path.exists():
            try:
                con = sqlite3.connect(db_path)
                con.row_factory = sqlite3.Row
                rows = con.execute("SELECT * FROM stock_intel ORDER BY published_at DESC").fetchall()
                con.close()
                for row in rows:
                    item = dict(row)
                    item.pop("id", None)
                    sample.append(item)
            except Exception as exc:  # noqa: BLE001
                print("live DB read failed:", exc)
    # dedupe by content_hash, keep first
    seen: set[str] = set()
    unique: list[dict] = []
    for item in sample:
        key = str(item.get("content_hash") or "")
        if not key or key in seen:
            continue
        seen.add(key)
        unique.append(item)
    rng.shuffle(unique)
    return unique


def build_messages(item: dict, prompt_version: str = "v2") -> list[dict]:
    content = str(item.get("clean_content") or item.get("raw_content") or "").strip()
    content = re.sub(r"\s+", " ", content)
    limit = 700 if item.get("content_kind") == "full_text" else 400
    if len(content) > limit:
        content = content[:limit] + "…"
    title = str(item.get("title") or "").strip()
    user_text = f"标题：{title}\n正文：{content or '（无正文，仅标题）'}"
    system_prompt, few_shot = PROMPT_CONFIG[prompt_version]
    return [{"role": "system", "content": system_prompt}] + few_shot + [{"role": "user", "content": user_text}]


def parse_json_output(text: str) -> dict | None:
    value = text.strip()
    if value.startswith("```"):
        value = re.sub(r"^```(?:json)?\s*|\s*```$", "", value, flags=re.S)
    left, right = value.find("{"), value.rfind("}")
    if left < 0:
        return None
    if right > left:
        try:
            parsed = json.loads(value[left:right + 1])
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass
    # Salvage a JSON object that was truncated (usually inside evidence_span).
    def num(key: str):
        match = re.search(rf'"{key}"\s*:\s*(-?\d+(?:\.\d+)?)', value)
        return float(match.group(1)) if match else None

    def string(key: str):
        match = re.search(rf'"{key}"\s*:\s*"([^"\n]*)', value)
        return match.group(1) if match else None

    event = string("event_type")
    if not event:
        return None
    return {
        "event_type": event,
        "polarity_score": num("polarity_score"),
        "impact_intensity": num("impact_intensity"),
        "confidence": num("confidence"),
        "half_life_hours": num("half_life_hours") if num("half_life_hours") is not None else 48.0,
        "evidence_span": string("evidence_span") or "",
        "_repaired": True,
    }


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def validate_output(item: dict, raw_text: str) -> tuple[dict | None, str]:
    parsed = parse_json_output(raw_text)
    if parsed is None:
        return None, "json_parse_error"
    required = ("event_type", "polarity_score", "impact_intensity", "confidence", "half_life_hours", "evidence_span")
    missing = [key for key in required if key not in parsed]
    if missing:
        return None, "missing:" + ",".join(missing)
    event = str(parsed.get("event_type") or "").strip().upper()
    original_event = event
    if event in EVENT_LABEL_TO_CODE:
        event = EVENT_LABEL_TO_CODE[event]
    if event not in EVENT_TYPES:
        event = "OTHER"
    try:
        polarity = float(parsed["polarity_score"])
        impact = float(parsed["impact_intensity"])
        confidence = float(parsed["confidence"])
        half_life = float(parsed["half_life_hours"])
    except (TypeError, ValueError):
        return None, "numeric_field_error"
    evidence = str(parsed.get("evidence_span") or "").strip()
    if not evidence:
        return None, "empty_evidence"
    if len(evidence) > 200:
        evidence = evidence[:200]
    text_source = f"{item.get('title') or ''}\n{item.get('clean_content') or item.get('raw_content') or ''}"
    evidence_valid = evidence in text_source or evidence.rstrip("…") in text_source
    if not evidence_valid:
        # conservative fallback for evidence: use title, flag it for evaluation
        evidence = str(item.get("title") or "")[:160]
    record = {
        "content_hash": str(item.get("content_hash") or ""),
        "stock_code": item.get("stock_code"),
        "source": item.get("source"),
        "title": item.get("title"),
        "published_at": item.get("published_at"),
        "event_type": event,
        "event_label": EVENT_LABELS.get(event, event),
        "original_event_type": original_event,
        "polarity_score": round(_clamp(polarity, -1.0, 1.0), 4),
        "impact_intensity": round(_clamp(impact, 0.0, 1.0), 4),
        "confidence": round(_clamp(confidence, 0.0, 1.0), 4),
        "half_life_hours": round(_clamp(half_life, 8.0, 720.0), 2),
        "evidence_span": evidence,
        "evidence_valid": bool(evidence_valid),
        "repaired": bool(parsed.get("_repaired")),
        "method": "llm-local",
        "quant_version": "llm-stage1-v2",
        "raw_response": raw_text[:1000],
    }
    return record, "ok"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", default=str(STAGE1.parent / "models" / "Qwen2.5-1.5B-Instruct"))
    parser.add_argument("--out-dir", default=str(STAGE1 / "model_quant"))
    parser.add_argument("--per-stock", type=int, default=10)
    parser.add_argument("--sample-input", default="", help="reuse an existing sample_input.jsonl instead of rebuilding the sample")
    parser.add_argument("--prompt-version", choices=sorted(PROMPT_CONFIG), default="v2")
    parser.add_argument("--limit", type=int, default=0, help="0 = all selected")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=120)
    parser.add_argument("--load-in-4bit", action="store_true", help="load with bitsandbytes NF4 (for 14B+ teachers)")
    parser.add_argument("--lora-adapter", default="", help="optional PEFT adapter directory for a LoRA student")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-live", action="store_true")
    parser.add_argument("--model-id", default="Qwen/Qwen2.5-1.5B-Instruct")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.sample_input:
        sample = load_jsonl(Path(args.sample_input))
    else:
        sample = load_all_items(args.per_stock, args.seed, not args.no_live)
    if args.limit:
        sample = sample[: args.limit]
    sample_path = out_dir / "sample_input.jsonl"
    if not args.sample_input:
        with sample_path.open("w", encoding="utf-8") as handle:
            for item in sample:
                handle.write(json.dumps(item, ensure_ascii=False) + "\n")
    print(f"sample size: {len(sample)} -> {sample_path}", flush=True)

    valid_path = out_dir / "model_quant.jsonl"
    error_path = out_dir / "model_quant_errors.jsonl"
    done: set[str] = set()
    if valid_path.exists():
        for line in valid_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                done.add(str(json.loads(line).get("content_hash") or ""))
    if error_path.exists():
        for line in error_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                done.add(str(json.loads(line).get("content_hash") or ""))
    pending = [item for item in sample if str(item.get("content_hash") or "") not in done]
    print(f"pending: {len(pending)} (done {len(done)})", flush=True)
    if not pending:
        return

    model_dir = Path(args.model_dir)
    if not model_dir.exists():
        raise SystemExit(f"model dir not found: {model_dir}")
    print(f"loading model from {model_dir}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16
    if args.load_in_4bit:
        from transformers import BitsAndBytesConfig

        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=dtype,
        )
        model = AutoModelForCausalLM.from_pretrained(
            str(model_dir),
            quantization_config=quantization_config,
            device_map="auto",
            trust_remote_code=True,
        )
        print("quantization: 4-bit NF4 (bitsandbytes)", flush=True)
    else:
        try:
            model = AutoModelForCausalLM.from_pretrained(str(model_dir), dtype=dtype, device_map="auto", trust_remote_code=True)
        except TypeError:
            model = AutoModelForCausalLM.from_pretrained(str(model_dir), torch_dtype=dtype, device_map="auto", trust_remote_code=True)
    if args.lora_adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, args.lora_adapter)
        print(f"loaded LoRA adapter: {args.lora_adapter}", flush=True)
    model.eval()
    device = next(model.parameters()).device
    print("device:", device, "dtype:", dtype, flush=True)

    batch_size = max(1, args.batch_size)
    with valid_path.open("a", encoding="utf-8") as valid_handle, error_path.open("a", encoding="utf-8") as error_handle:
        for start_idx in range(0, len(pending), batch_size):
            batch = pending[start_idx:start_idx + batch_size]
            prompts = []
            for item in batch:
                messages = build_messages(item, args.prompt_version)
                prompts.append(tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True))
            encoded = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True, max_length=4096).to(device)
            started = time.time()
            with torch.inference_mode():
                output = model.generate(
                    **encoded,
                    max_new_tokens=args.max_new_tokens,
                    do_sample=False,
                    pad_token_id=tokenizer.pad_token_id,
                )
            input_len = encoded["input_ids"].shape[1]
            new_ids = output[:, input_len:]
            texts = tokenizer.batch_decode(new_ids, skip_special_tokens=True)
            elapsed = time.time() - started
            for item, raw_text in zip(batch, texts):
                record, status = validate_output(item, raw_text)
                if record is None:
                    error_handle.write(json.dumps({"content_hash": item.get("content_hash"), "status": status, "raw": raw_text[:1000]}, ensure_ascii=False) + "\n")
                else:
                    record["model_id"] = args.model_id
                    record["model_dir"] = str(model_dir)
                    record["prompt_version"] = args.prompt_version
                    if args.lora_adapter:
                        record["lora_adapter"] = args.lora_adapter
                    valid_handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            valid_handle.flush()
            error_handle.flush()
            done_now = min(len(pending), start_idx + len(batch))
            print(f"[{done_now}/{len(pending)}] batch {elapsed:.1f}s", flush=True)


if __name__ == "__main__":
    main()
