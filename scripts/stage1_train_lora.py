# -*- coding: utf-8 -*-
"""QLoRA SFT for the stage-1 silver labels.

This is intentionally self-contained (no trl/datasets dependency):
  * base model is frozen and loaded in 4-bit NF4;
  * only QLoRA adapters on the attention/MLP projections are trained;
  * loss is computed only on the assistant JSON target tokens;
  * validation uses the held-out silver valid split;
  * test split is never loaded for training.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    get_cosine_schedule_with_warmup,
)

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
from stage1_model_quantify import build_messages  # noqa: E402

TARGET_KEYS = (
    "event_type",
    "polarity_score",
    "impact_intensity",
    "confidence",
    "half_life_hours",
    "evidence_span",
)


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def target_json(label: dict) -> str:
    value = {key: label.get(key) for key in TARGET_KEYS}
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


class SilverDataset(Dataset):
    def __init__(self, rows: list[dict], tokenizer, max_length: int, prompt_version: str):
        self.examples: list[dict] = []
        self.skipped: list[dict] = []
        for row in rows:
            label = row.get("label") or {}
            if any(label.get(key) is None for key in TARGET_KEYS):
                self.skipped.append({"content_hash": row.get("content_hash"), "reason": "missing_target"})
                continue
            messages = build_messages(row, prompt_version)
            prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            target = target_json(label) + tokenizer.eos_token
            prompt_ids = tokenizer(prompt, add_special_tokens=False).input_ids
            target_ids = tokenizer(target, add_special_tokens=False).input_ids
            if len(target_ids) >= max_length:
                self.skipped.append({"content_hash": row.get("content_hash"), "reason": "target_too_long"})
                continue
            if len(prompt_ids) + len(target_ids) > max_length:
                keep = max_length - len(target_ids)
                prompt_ids = prompt_ids[:keep]
            input_ids = prompt_ids + target_ids
            labels = [-100] * len(prompt_ids) + target_ids
            self.examples.append(
                {
                    "input_ids": torch.tensor(input_ids, dtype=torch.long),
                    "attention_mask": torch.ones(len(input_ids), dtype=torch.long),
                    "labels": torch.tensor(labels, dtype=torch.long),
                }
            )

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> dict:
        return self.examples[idx]


def collate(batch: list[dict], pad_token_id: int) -> dict:
    max_len = max(len(item["input_ids"]) for item in batch)
    input_ids = torch.full((len(batch), max_len), pad_token_id, dtype=torch.long)
    attention_mask = torch.zeros((len(batch), max_len), dtype=torch.long)
    labels = torch.full((len(batch), max_len), -100, dtype=torch.long)
    for idx, item in enumerate(batch):
        n = len(item["input_ids"])
        input_ids[idx, :n] = item["input_ids"]
        attention_mask[idx, :n] = item["attention_mask"]
        labels[idx, :n] = item["labels"]
    return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--prompt-version", default="student-v1")
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--per-device-batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--warmup-ratio", type=float, default=0.03)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit-train", type=int, default=0)
    parser.add_argument("--limit-valid", type=int, default=0)
    parser.add_argument("--log-every", type=int, default=10)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
        torch.cuda.set_device(0)
    print(json.dumps({"start": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "args": vars(args)}, ensure_ascii=False), flush=True)

    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    rows = load_jsonl(Path(args.dataset))
    train_rows = [row for row in rows if row.get("split") == "train"]
    valid_rows = [row for row in rows if row.get("split") == "valid"]
    if args.limit_train:
        train_rows = train_rows[: args.limit_train]
    if args.limit_valid:
        valid_rows = valid_rows[: args.limit_valid]
    train_ds = SilverDataset(train_rows, tokenizer, args.max_length, args.prompt_version)
    valid_ds = SilverDataset(valid_rows, tokenizer, args.max_length, args.prompt_version)
    print(
        json.dumps(
            {
                "train_rows": len(train_rows),
                "train_examples": len(train_ds),
                "valid_rows": len(valid_rows),
                "valid_examples": len(valid_ds),
                "train_skipped": train_ds.skipped[:5],
                "valid_skipped": valid_ds.skipped[:5],
            },
            ensure_ascii=False,
        ),
        flush=True,
    )

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    model = AutoModelForCausalLM.from_pretrained(
        args.model_dir,
        quantization_config=bnb_config,
        device_map={"": 0},
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
    )
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    model.config.use_cache = False

    lora_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora_config)
    inner_model = getattr(getattr(model, "base_model", None), "model", None)
    if inner_model is not None and hasattr(inner_model, "enable_input_require_grads"):
        inner_model.enable_input_require_grads()
    print(
        json.dumps(
            {
                "gradient_checkpointing": bool(getattr(model, "is_gradient_checkpointing", False)),
                "use_cache": bool(getattr(model.config, "use_cache", False)),
                "memory_after_model_gb": round(torch.cuda.memory_allocated() / 1e9, 2),
            }
        ),
        flush=True,
    )
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    print(json.dumps({"trainable_params": trainable_params, "total_params": total_params, "ratio": round(trainable_params / total_params, 6)}), flush=True)

    train_loader = DataLoader(
        train_ds,
        batch_size=args.per_device_batch_size,
        shuffle=True,
        drop_last=True,
        collate_fn=lambda batch: collate(batch, tokenizer.pad_token_id),
    )
    valid_loader = DataLoader(
        valid_ds,
        batch_size=args.per_device_batch_size,
        shuffle=False,
        drop_last=False,
        collate_fn=lambda batch: collate(batch, tokenizer.pad_token_id),
    )
    steps_per_epoch = max(1, len(train_loader) // args.gradient_accumulation_steps)
    total_steps = steps_per_epoch * args.epochs
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.learning_rate,
        betas=(0.9, 0.999),
        weight_decay=args.weight_decay,
    )
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(total_steps * args.warmup_ratio),
        num_training_steps=total_steps,
    )
    print(
        json.dumps(
            {
                "steps_per_epoch": steps_per_epoch,
                "total_steps": total_steps,
                "train_batches": len(train_loader),
                "valid_batches": len(valid_loader),
                "max_length": args.max_length,
            }
        ),
        flush=True,
    )

    history: list[dict] = []
    best_valid = float("inf")
    global_step = 0
    start = time.time()

    def evaluate() -> float:
        model.eval()
        losses = []
        with torch.no_grad():
            for batch in valid_loader:
                batch = {key: value.cuda() for key, value in batch.items()}
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    output = model(**batch, use_cache=False)
                losses.append(float(output.loss.detach().cpu()))
        model.train()
        if inner_model is not None and hasattr(inner_model, "enable_input_require_grads"):
            inner_model.enable_input_require_grads()
        return sum(losses) / max(1, len(losses))

    for epoch in range(1, args.epochs + 1):
        epoch_start = time.time()
        optimizer.zero_grad(set_to_none=True)
        running = 0.0
        micro_count = 0
        for step, batch in enumerate(train_loader, start=1):
            batch = {key: value.cuda() for key, value in batch.items()}
            with torch.autocast("cuda", dtype=torch.bfloat16):
                output = model(**batch, use_cache=False)
                loss = output.loss / args.gradient_accumulation_steps
            loss.backward()
            running += float(output.loss.detach().cpu())
            micro_count += 1
            if step % args.gradient_accumulation_steps == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1
                if global_step % args.log_every == 0 or global_step == total_steps:
                    avg = running / max(1, micro_count)
                    print(
                        json.dumps(
                            {
                                "epoch": epoch,
                                "step": global_step,
                                "total_steps": total_steps,
                                "last_micro_batch_loss": round(avg, 5),
                                "lr": round(scheduler.get_last_lr()[0], 8),
                                "elapsed_sec": round(time.time() - start, 1),
                                "max_memory_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
                            }
                        ),
                        flush=True,
                    )
                    running = 0.0
                    micro_count = 0
        valid_loss = evaluate()
        record = {
            "epoch": epoch,
            "global_step": global_step,
            "valid_loss": round(valid_loss, 6),
            "epoch_seconds": round(time.time() - epoch_start, 1),
            "elapsed_seconds": round(time.time() - start, 1),
        }
        history.append(record)
        print(json.dumps({"epoch_done": record}, ensure_ascii=False), flush=True)
        (out_dir / "training_history.json").write_text(json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")
        model.train()
        if valid_loss < best_valid:
            best_valid = valid_loss
            model.save_pretrained(out_dir / "best_adapter")
            tokenizer.save_pretrained(out_dir / "tokenizer")
            print(json.dumps({"saved_best": str(out_dir / "best_adapter"), "valid_loss": best_valid}), flush=True)

    model.save_pretrained(out_dir / "last_adapter")
    tokenizer.save_pretrained(out_dir / "tokenizer")
    summary = {
        "args": vars(args),
        "trainable_params": trainable_params,
        "total_params": total_params,
        "trainable_ratio": trainable_params / total_params,
        "train_rows": len(train_rows),
        "valid_rows": len(valid_rows),
        "train_examples": len(train_ds),
        "valid_examples": len(valid_ds),
        "steps_per_epoch": steps_per_epoch,
        "total_steps": total_steps,
        "history": history,
        "best_valid_loss": best_valid,
        "elapsed_seconds": round(time.time() - start, 1),
        "max_memory_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
        "best_adapter": str(out_dir / "best_adapter"),
        "last_adapter": str(out_dir / "last_adapter"),
    }
    (out_dir / "training_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"done": True, "best_valid_loss": best_valid, "elapsed_seconds": summary["elapsed_seconds"]}), flush=True)


if __name__ == "__main__":
    main()
