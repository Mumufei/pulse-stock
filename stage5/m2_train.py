# -*- coding: utf-8 -*-
"""M2: feature-first QLoRA predictor (M0 P_fusion + extracted T/K/market features).

Small-scale experiment for comparison with M1: Qwen2.5-7B LoRA reads a short
structured feature card and outputs a binary future-40bar direction label.
Train/valid are sampled from the official train/valid splits; the full test
split is used for final evaluation only. The model never sees raw news text
or labels in its prompt.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
from sklearn.metrics import roc_auc_score
from scipy.stats import spearmanr
from torch.utils.data import DataLoader, Dataset
from transformers import (AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig,
                          get_cosine_schedule_with_warmup)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from stage5.data import load_config, load_panel, paths
from stage5.swarm import cross_sectional_z

BASE = Path('/cold_disk/gaolinfei/pulse-stock')
Z_FEATURES = [
    'kit_ret_mean', 'kit_p_up', 'kit_realized_vol', 'kit_q25', 'kit_q75',
    'S_ext_model', 'I_ext_model', 'D_ext_model', 'text_model_coverage',
    'text_n_model', 'm30_ret_5bar', 'm30_vol_20bar', 'm30_rsi12', 'd_ret_20d',
]
FEATURE_LABELS = {
    'kit_ret_mean': 'KiT mean return', 'kit_p_up': 'KiT P_up',
    'kit_realized_vol': 'KiT realized vol', 'kit_q25': 'KiT q25', 'kit_q75': 'KiT q75',
    'S_ext_model': 'text sentiment S', 'I_ext_model': 'text impact I',
    'D_ext_model': 'text disagreement D', 'text_model_coverage': 'text coverage',
    'text_n_model': 'text count', 'm30_ret_5bar': '30m ret 5bar',
    'm30_vol_20bar': '30m vol 20bar', 'm30_rsi12': '30m RSI12', 'd_ret_20d': 'daily ret 20d',
}


def build_m2_data(cfg: dict) -> pd.DataFrame:
    panel = load_panel(cfg).copy()
    # M0 formula score, with explicit auto-KiT values already in the panel.
    med = float(pd.to_numeric(panel.loc[panel['split'] == 'train', 'kit_realized_vol'], errors='coerce').median())
    rv = pd.to_numeric(panel['kit_realized_vol'], errors='coerce')
    ret = pd.to_numeric(panel['kit_ret_mean'], errors='coerce')
    pup = pd.to_numeric(panel['kit_p_up'], errors='coerce')
    s = pd.to_numeric(panel['S_ext_model'], errors='coerce').fillna(0.0)
    i = pd.to_numeric(panel['I_ext_model'], errors='coerce').fillna(0.0)
    d = pd.to_numeric(panel['D_ext_model'], errors='coerce').fillna(0.0)
    z_in = 1.5 * ret / (rv * np.sqrt(40.0) + 1e-9) + 2.0 * (pup - 0.5)
    z_ext = 0.8 * s * i / (1.0 + d)
    gate = 1.0 / (1.0 + np.maximum(0.0, rv / (med + 1e-12) - 1.0))
    p = 1.0 / (1.0 + np.exp(-np.clip(gate * (z_in + z_ext), -8, 8)))
    panel['m0_p_fusion'] = pd.Series(p).fillna(0.5).to_numpy()
    z = cross_sectional_z(panel, Z_FEATURES)
    for c in Z_FEATURES:
        panel[c + '_z'] = z[c].to_numpy(float)
    panel['label_bin'] = panel['label_dir'].astype(int)
    return panel


def feature_text(row) -> str:
    lines = [
        '你是A股多模态预测模型。以下特征均在锚点前提取。',
        '请判断该股票未来40根30分钟bar的收益率是否为正：为正输出1，否则输出0。只输出一个数字。',
        f"M0 fusion P_fusion = {float(row['m0_p_fusion']):.4f}",
        '以下数值是同一锚点日的横截面 z 分数（-1到1，越高越大，缺失填0）：',
    ]
    for c in Z_FEATURES:
        lines.append(f"{FEATURE_LABELS[c]} z = {float(row[c + '_z']):.3f}")
    return '\n'.join(lines)


def prompt_for(row) -> list[dict]:
    return [{'role': 'user', 'content': feature_text(row)}]


class M2Dataset(Dataset):
    def __init__(self, rows: pd.DataFrame, tokenizer):
        self.examples = []
        self.prompt_lengths = []
        for r in rows.itertuples(index=False):
            row = r._asdict()
            pids = tokenizer.apply_chat_template(prompt_for(row), tokenize=True, add_generation_prompt=True)
            ans = '1' if int(row['label_bin']) else '0'
            tids = tokenizer.encode(ans, add_special_tokens=False)
            if not tids:
                tids = [tokenizer.eos_token_id]
            self.prompt_lengths.append(len(pids))
            self.examples.append((pids, tids))

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, i):
        pids, tids = self.examples[i]
        return {'prompt': torch.tensor(pids, dtype=torch.long), 'ans': torch.tensor(tids, dtype=torch.long)}


def collate(batch, pad_id, max_len):
    # input = prompt + answer; labels only on answer tokens.
    bodies = []
    for b in batch:
        ids = torch.cat([b['prompt'], b['ans']]).tolist()
        if len(ids) > max_len:
            keep = max_len - len(b['ans'])
            ids = ids[-keep:] if keep > 0 else b['ans'].tolist()[:max_len]
            labels = [-100] * (len(ids) - min(len(b['ans']), keep)) + b['ans'].tolist()[:min(len(b['ans']), max(1, keep))]
            # the truncation path is rare; use prompt tail + answer tokens
            p = b['prompt'].tolist()
            keep_p = max_len - len(b['ans'])
            ids = p[-keep_p:] + b['ans'].tolist()
            labels = [-100] * len(p[-keep_p:]) + b['ans'].tolist()
        else:
            labels = [-100] * len(b['prompt']) + b['ans'].tolist()
        bodies.append((ids, labels))
    mx = max(len(x[0]) for x in bodies)
    B = len(bodies)
    input_ids = torch.full((B, mx), pad_id, dtype=torch.long)
    attention = torch.zeros((B, mx), dtype=torch.long)
    labels = torch.full((B, mx), -100, dtype=torch.long)
    for i, (ids, lab) in enumerate(bodies):
        n = len(ids); input_ids[i, :n] = torch.tensor(ids); attention[i, :n] = 1; labels[i, :n] = torch.tensor(lab)
    return {'input_ids': input_ids, 'attention_mask': attention, 'labels': labels}


def metrics_from_probs(y, p, dates, returns=None) -> dict:
    d = pd.DataFrame({'y': np.asarray(y, int), 'p': np.asarray(p, float), 'date': np.asarray(dates),
                      'ret': np.asarray(returns if returns is not None else y, float)})
    ics = []
    for _, g in d.groupby('date'):
        if g['p'].nunique() < 2 or g['ret'].nunique() < 2:
            continue
        c = spearmanr(g['p'], g['ret']).statistic
        if np.isfinite(c):
            ics.append(c)
    return {'n': len(d), 'n_dates': int(d['date'].nunique()),
            'auc': round(float(roc_auc_score(d['y'], d['p'])), 4) if d['y'].nunique() > 1 else None,
            'direction_accuracy_05': round(float(((d['p'] > .5) == d['y'].astype(bool)).mean()), 4),
            'rank_ic_mean': round(float(np.mean(ics)), 4) if ics else None,
            'rank_ic_ir': round(float(np.mean(ics) / np.std(ics, ddof=1)), 4) if len(ics) > 1 and np.std(ics, ddof=1) > 0 else None}


def make_messages_batch(rows: pd.DataFrame, tokenizer, max_len=512):
    messages = [prompt_for(r._asdict()) for r in rows.itertuples(index=False)]
    return messages


def eval_prob(model, tokenizer, rows: pd.DataFrame, batch_size: int = 8, max_length: int = 512) -> np.ndarray:
    model.eval()
    id0 = tokenizer.encode('0', add_special_tokens=False)[-1]
    id1 = tokenizer.encode('1', add_special_tokens=False)[-1]
    out = []
    prompts = [tokenizer.apply_chat_template(prompt_for(r._asdict()), tokenize=False, add_generation_prompt=True)
               for r in rows.itertuples(index=False)]
    with torch.no_grad():
        for start in range(0, len(prompts), batch_size):
            chunk = prompts[start:start + batch_size]
            enc = tokenizer(chunk, padding=True, truncation=True, max_length=max_length, return_tensors='pt')
            enc = {k: v.cuda() for k, v in enc.items()}
            logits = model(**enc).logits[:, -1, :].float()
            l0 = logits[:, id0]; l1 = logits[:, id1]
            p = torch.softmax(torch.stack([l0, l1], 1), dim=1)[:, 1].cpu().numpy()
            out.extend(p.tolist())
    return np.array(out)


def eval_loss(model, loader) -> float:
    model.eval(); tot = 0.0; n = 0
    with torch.no_grad():
        for b in loader:
            b = {k: v.cuda() for k, v in b.items()}
            loss = model(**b).loss.item()
            tot += loss * len(b['input_ids']); n += len(b['input_ids'])
    return tot / max(n, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', default=str(Path(__file__).with_name('config.yaml')))
    ap.add_argument('--out-dir', default='/cold_disk/gaolinfei/pulse-stock/data/stage5/m2')
    ap.add_argument('--train-n', type=int, default=4000)
    ap.add_argument('--valid-n', type=int, default=1000)
    ap.add_argument('--epochs', type=int, default=2)
    ap.add_argument('--max-len', type=int, default=512)
    ap.add_argument('--batch-size', type=int, default=1)
    ap.add_argument('--grad-accum', type=int, default=16)
    ap.add_argument('--lr', type=float, default=2e-4)
    ap.add_argument('--seed', type=int, default=20261225)
    ap.add_argument('--resume', default='')
    args = ap.parse_args()
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    cfg = load_config(args.config)
    df = build_m2_data(cfg)
    rng = np.random.default_rng(args.seed)
    tr_idx = rng.choice(df.index[df['split'] == 'train'].to_numpy(), size=min(args.train_n, int((df['split'] == 'train').sum())), replace=False)
    va_idx = rng.choice(df.index[df['split'] == 'valid'].to_numpy(), size=min(args.valid_n, int((df['split'] == 'valid').sum())), replace=False)
    tr = df.loc[tr_idx].copy(); va = df.loc[va_idx].copy(); te = df[df['split'] == 'test'].copy()
    print(json.dumps({'rows': {'train': len(tr), 'valid': len(va), 'test': len(te)}, 'features': Z_FEATURES,
                      'm0_p_mean': float(df['m0_p_fusion'].mean()), 'seed': args.seed}, ensure_ascii=False), flush=True)
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed); torch.cuda.manual_seed_all(args.seed)
    torch.cuda.set_device(0)
    model_dir = str(Path(cfg['data_root']) / 'models/Qwen2.5-7B-Instruct')
    tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = 'left'
    train_ds = M2Dataset(tr, tokenizer); val_ds = M2Dataset(va, tokenizer)
    print('token lengths train mean/max', float(np.mean(train_ds.prompt_lengths)), int(np.max(train_ds.prompt_lengths)), flush=True)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=lambda b: collate(b, tokenizer.pad_token_id, args.max_len))
    val_loader = DataLoader(val_ds, batch_size=4, shuffle=False, collate_fn=lambda b: collate(b, tokenizer.pad_token_id, args.max_len))
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
    model = AutoModelForCausalLM.from_pretrained(model_dir, quantization_config=quant, device_map={'': 0}, trust_remote_code=True)
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    model.gradient_checkpointing_enable()
    lcfg = LoraConfig(task_type='CAUSAL_LM', r=16, lora_alpha=32, lora_dropout=.05, bias='none',
                      target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj'])
    if args.resume:
        model = PeftModel.from_pretrained(model, args.resume, is_trainable=True)
    else:
        model = get_peft_model(model, lcfg)
    inner_model = getattr(getattr(model, "base_model", None), "model", None)
    if inner_model is not None and hasattr(inner_model, "enable_input_require_grads"):
        inner_model.enable_input_require_grads()
    model.print_trainable_parameters()
    steps_per_epoch = len(train_loader) // args.grad_accum
    total_steps = steps_per_epoch * args.epochs
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=.01)
    sched = get_cosine_schedule_with_warmup(opt, int(total_steps * .03), total_steps)
    best_loss = float('inf'); best_dir = out / 'best_adapter'; t0 = time.time()
    for ep in range(1, args.epochs + 1):
        model.train(); opt.zero_grad(set_to_none=True); running = 0.0; count = 0
        for step, b in enumerate(train_loader, 1):
            b = {k: v.cuda() for k, v in b.items()}
            loss = model(**b).loss
            (loss / args.grad_accum).backward()
            running += float(loss.detach().cpu()); count += 1
            if step % args.grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
                if (step // args.grad_accum) % 20 == 0:
                    print(json.dumps({'epoch': ep, 'step': step // args.grad_accum, 'loss': round(running / count, 5), 'sec': round(time.time() - t0, 1)}), flush=True)
                    running = 0.0; count = 0
        vl = eval_loss(model, val_loader)
        print(json.dumps({'epoch': ep, 'valid_loss': vl, 'sec': round(time.time() - t0, 1)}), flush=True)
        if vl < best_loss:
            best_loss = vl; best_dir.mkdir(parents=True, exist_ok=True); model.save_pretrained(best_dir)
    model.load_adapter(str(best_dir), adapter_name='best'); model.set_adapter('best')
    # predictions: validation and full test
    eval_parts = {}
    for name, part in [('valid', va), ('test', te)]:
        p = eval_prob(model, tokenizer, part)
        pred = part[['stock_code', 'anchor_date', 'anchor_ts', 'split', 'label_dir', 'label_fwd_40bar_ret', 'm0_p_fusion']].copy()
        pred['p_up'] = p
        pred.to_parquet(out / f'm2_{name}_predictions.parquet', index=False)
        eval_parts[name] = metrics_from_probs(pred['label_dir'], pred['p_up'], pred['anchor_date'], pred['label_fwd_40bar_ret'])
    # train sample metrics (fit evidence)
    p_tr = eval_prob(model, tokenizer, tr)
    m_tr = metrics_from_probs(tr['label_dir'], p_tr, tr['anchor_date'], tr['label_fwd_40bar_ret'])
    summary = {'arguments': vars(args), 'feature_list': Z_FEATURES, 'train_sample': len(tr), 'valid_sample': len(va),
               'test_sample': len(te), 'best_valid_loss': best_loss, 'metrics': {'train_sample': m_tr, 'valid': eval_parts['valid'], 'test': eval_parts['test']},
               'token_lengths_train': {'mean': float(np.mean(train_ds.prompt_lengths)), 'max': int(np.max(train_ds.prompt_lengths))},
               'elapsed_sec': round(time.time() - t0, 1)}
    (out / 'm2_summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    main()
