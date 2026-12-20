# -*- coding: utf-8 -*-
"""Full-corpus inference with a merged Qwen2.5-7B LoRA student (vLLM backend)."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
from stage1_model_quantify import build_messages, validate_output  # noqa: E402


def load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--prompt-version", default="student-v1")
    parser.add_argument("--model-id", default="Qwen/Qwen2.5-7B-Instruct+LoRA-silver-merged")
    parser.add_argument("--lora-adapter", default="")
    parser.add_argument("--max-new-tokens", type=int, default=120)
    parser.add_argument("--chunk-size", type=int, default=512)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    parser.add_argument("--max-model-len", type=int, default=2048)
    parser.add_argument("--max-num-seqs", type=int, default=128)
    parser.add_argument("--enforce-eager", action="store_true", help="disable torch.compile/CUDA graphs (also avoids missing Python headers)")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    valid_path = out_dir / "model_quant.jsonl"
    error_path = out_dir / "model_quant_errors.jsonl"
    sample_path = out_dir / "sample_input.jsonl"
    done: set[str] = set()
    for path in (valid_path, error_path):
        if path.exists():
            for row in load_jsonl(path):
                done.add(str(row.get("content_hash") or ""))
    items = load_jsonl(Path(args.input))
    if args.limit:
        items = items[: args.limit]
    pending = [item for item in items if str(item.get("content_hash") or "") not in done]
    print(
        json.dumps(
            {
                "start": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                "input": len(items),
                "done": len(done),
                "pending": len(pending),
                "model_dir": args.model_dir,
                "prompt_version": args.prompt_version,
                "chunk_size": args.chunk_size,
            },
            ensure_ascii=False,
        ),
        flush=True,
    )
    if not pending:
        return

    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, trust_remote_code=True)
    tokenizer.padding_side = "left"
    prompts = []
    for item in pending:
        messages = build_messages(item, args.prompt_version)
        prompts.append(tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True))

    llm = LLM(
        model=args.model_dir,
        tokenizer=args.model_dir,
        dtype="bfloat16",
        trust_remote_code=True,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=args.max_model_len,
        max_num_seqs=args.max_num_seqs,
        disable_log_stats=True,
        enforce_eager=args.enforce_eager,
    )
    sampling = SamplingParams(
        temperature=0.0,
        max_tokens=args.max_new_tokens,
        stop=["<|im_end|>"],
        skip_special_tokens=True,
    )

    start = time.time()
    total = len(pending)
    written = 0
    with valid_path.open("a", encoding="utf-8") as valid_handle, error_path.open("a", encoding="utf-8") as error_handle:
        for offset in range(0, total, args.chunk_size):
            chunk_items = pending[offset:offset + args.chunk_size]
            chunk_prompts = prompts[offset:offset + args.chunk_size]
            outputs = llm.generate(chunk_prompts, sampling, use_tqdm=False)
            for item, result in zip(chunk_items, outputs):
                raw_text = result.outputs[0].text if result.outputs else ""
                record, status = validate_output(item, raw_text)
                if record is None:
                    error_handle.write(
                        json.dumps(
                            {
                                "content_hash": item.get("content_hash"),
                                "status": status,
                                "raw": raw_text[:1000],
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
                else:
                    record["model_id"] = args.model_id
                    record["model_dir"] = args.model_dir
                    record["prompt_version"] = args.prompt_version
                    if args.lora_adapter:
                        record["lora_adapter"] = args.lora_adapter
                    record["inference_backend"] = "vllm"
                    valid_handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                written += 1
            valid_handle.flush()
            error_handle.flush()
            elapsed = time.time() - start
            print(
                json.dumps(
                    {
                        "written": written,
                        "total": total,
                        "elapsed_sec": round(elapsed, 1),
                        "docs_per_sec": round(written / max(elapsed, 0.1), 3),
                        "last_chunk": offset + len(chunk_items),
                    }
                ),
                flush=True,
            )
    with sample_path.open("w", encoding="utf-8") as handle:
        for item in items:
            handle.write(json.dumps(item, ensure_ascii=False) + "\n")
    print(json.dumps({"done": True, "written": written, "elapsed_sec": round(time.time() - start, 1)}), flush=True)


if __name__ == "__main__":
    main()
