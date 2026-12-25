# -*- coding: utf-8 -*-
"""Evaluate a saved M2 adapter on valid sample and actual-K16 test subset."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from stage5.data import load_config
from stage5.m2_train import build_m2_data, eval_prob, metrics_from_probs

BASE = Path('/cold_disk/gaolinfei/pulse-stock')


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--adapter', default=str(Path('/cold_disk/gaolinfei/pulse-stock/data/stage5/m2/best_adapter')))
    ap.add_argument('--tag', default='')
    args = ap.parse_args()
    cfg = load_config(BASE / 'code/amis/stage5/config.yaml')
    df = build_m2_data(cfg)
    rng = np.random.default_rng(20261225)
    va_idx = rng.choice(df.index[df['split'] == 'valid'].to_numpy(), size=1000, replace=False)
    va = df.loc[va_idx].copy()
    te = df[(df['split'] == 'test') & (df['kit_source'] == 'actual')].copy()
    print('eval rows', len(va), len(te), flush=True)
    model_dir = str(BASE / 'models/Qwen2.5-7B-Instruct')
    tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = 'left'
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
    model = AutoModelForCausalLM.from_pretrained(model_dir, quantization_config=quant, device_map={'': 0}, trust_remote_code=True)
    adapter = Path(args.adapter)
    model = PeftModel.from_pretrained(model, str(adapter))
    model.eval()
    out = BASE / 'data/stage5/m2'
    metrics = {}
    for name, part in [('valid', va), ('test_actual', te)]:
        p = eval_prob(model, tokenizer, part, batch_size=8)
        pred = part[['stock_code', 'anchor_date', 'anchor_ts', 'split', 'kit_source', 'label_dir', 'label_fwd_40bar_ret', 'm0_p_fusion']].copy()
        pred['p_up'] = p
        suffix = f'_{args.tag}' if args.tag else ''
        pred.to_parquet(out / f'm2_{name}_predictions{suffix}.parquet', index=False)
        metrics[name] = metrics_from_probs(pred['label_dir'], pred['p_up'], pred['anchor_date'], pred['label_fwd_40bar_ret'])
        print(name, metrics[name], flush=True)
    (out / 'm2_eval_metrics.json').write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
