# -*- coding: utf-8 -*-
"""M4-minimal zero-shot agent swarm (Qwen2.5-7B-Instruct + vLLM).

Base: KiT K16 Kline forecast.
Agents:
  news analyst  -> delta_news (news features only)
  R analyst     -> delta_r (rule event features only)
  researcher    -> final_delta (reads base + both analysts)
  judge         -> final_delta + feedback (reads all; no future labels)
No training; prompts contain no labels and no future information.
Evaluation: full test 14,999 rows and actual-KiT test 2,992 rows.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from stage5.data import load_config, load_panel

BASE = Path('/cold_disk/gaolinfei/pulse-stock')
WORK = BASE / 'data/stage5/m4_zero_shot'
MODEL_DIR = str(BASE / 'models/Qwen2.5-7B-Instruct')

BASE_COLS = ['kit_ret_mean', 'kit_ret_std', 'kit_p_up', 'kit_q05', 'kit_q25', 'kit_q50', 'kit_q75', 'kit_q95', 'kit_realized_vol']
NEWS_COLS = ['S_ext_model', 'I_ext_model', 'D_ext_model', 'bull_ratio_model', 'text_n_model', 'text_model_coverage']
R_BASE = ['S_ext_rule', 'I_ext_rule', 'D_ext_rule', 'bull_ratio_rule', 'text_n_used', 'text_n_window', 'text_weight_sum']


def fmt_row(row, cols):
    out = []
    for c in cols:
        try:
            v = float(row.get(c, 0.0))
            if not np.isfinite(v):
                v = 0.0
        except Exception:
            v = 0.0
        out.append(f'{c}={v:.5f}')
    return ', '.join(out)


def base_text(row):
    return (f"KiT K16未来40根30分钟K线预测(mean/quantile): "
            f"kit_ret_mean={float(row.get('kit_ret_mean', 0.0)):.6f}, "
            f"kit_ret_std={float(row.get('kit_ret_std', 0.0)):.6f}, "
            f"kit_p_up={float(row.get('kit_p_up', 0.0)):.4f}, "
            f"kit_q05={float(row.get('kit_q05', 0.0)):.6f}, "
            f"kit_q25={float(row.get('kit_q25', 0.0)):.6f}, "
            f"kit_q50={float(row.get('kit_q50', 0.0)):.6f}, "
            f"kit_q75={float(row.get('kit_q75', 0.0)):.6f}, "
            f"kit_q95={float(row.get('kit_q95', 0.0)):.6f}, "
            f"kit_realized_vol={float(row.get('kit_realized_vol', 0.0)):.6f}; "
            f"kit_source={row.get('kit_source', 'unknown')}.")


def build_messages(row, role, news=None, r=None, research=None, judge=False):
    b = base_text(row)
    if role == 'news':
        user = (f"{b}\n\n你是新闻分析师。你只能依据下面的新闻特征，不能使用财报/R事件，也不能使用未来信息。\n"
                f"新闻特征：{fmt_row(row, NEWS_COLS)}。\n"
                "请判断新闻相对KiT均值应上调/下调多少。delta以Kit的标准差为单位，范围[-2,2]。\n"
                "只输出一个JSON对象，不要代码块、不要解释："
                '{"delta": float, "confidence": float, "reason": "不超过20字"}')
        return [{'role': 'system', 'content': '你是一个谨慎、只基于给定信息的A股新闻分析师。'}, {'role': 'user', 'content': user}]
    if role == 'r':
        cols = [c for c in row.index if c.startswith('rule_event_')]
        user = (f"{b}\n\n你是财报分析师。你只能依据下面的R事件/财报规则特征，不能使用新闻特征，也不能使用未来信息。\n"
                f"R特征：{fmt_row(row, cols)}。\n"
                "请判断R信息相对KiT均值应上调/下调多少。delta以Kit的标准差为单位，范围[-2,2]。\n"
                "只输出一个JSON对象，不要代码块、不要解释："
                '{"delta": float, "confidence": float, "reason": "不超过20字"}')
        return [{'role': 'system', 'content': '你是一个谨慎、只基于给定信息的A股财报/事件分析师。'}, {'role': 'user', 'content': user}]
    if role == 'research':
        user = (f"{b}\n\n你是研判师。你收到新闻分析师和财报分析师的修正。\n"
                f"新闻分析师：delta={news['delta']:.4f}, confidence={news['confidence']:.4f}, reason={news.get('reason','')}\n"
                f"财报分析师：delta={r['delta']:.4f}, confidence={r['confidence']:.4f}, reason={r.get('reason','')}\n"
                "请综合Base和两位分析师的意见，判断未来40根30分钟K线的最终修正。delta以Kit的标准差为单位，范围[-2,2]。\n"
                "注意分歧，不要简单相加。\n只输出一个JSON对象："
                '{"delta": float, "confidence": float, "reason": "不超过25字"}')
        return [{'role': 'system', 'content': '你是一个审慎的A股研判师，需要处理分析师之间的分歧。'}, {'role': 'user', 'content': user}]
    # judge
    user = (f"{b}\n\n你是裁判。你看不到未来结果；请评估三个角色的过程质量，并给出最终裁决。\n"
            f"新闻分析师：delta={news['delta']:.4f}, confidence={news['confidence']:.4f}, reason={news.get('reason','')}\n"
            f"财报分析师：delta={r['delta']:.4f}, confidence={r['confidence']:.4f}, reason={r.get('reason','')}\n"
            f"研判师：delta={research['delta']:.4f}, confidence={research['confidence']:.4f}, reason={research.get('reason','')}\n"
            "评估：新闻/财报是否越权、证据是否支持、研判是否过度自信或忽略分歧；给出0-1分数。\n"
            "裁决final_delta以Kit标准差为单位，范围[-2,2]。\n"
            "只输出一个JSON对象，不要代码块："
            '{"news_score": float, "r_score": float, "research_score": float, "final_delta": float, "confidence": float, "feedback": "不超过40字"}')
    return [{'role': 'system', 'content': '你是一个严格但不过度干预的裁判，只根据已有证据评估角色。'}, {'role': 'user', 'content': user}]


def extract_json(text):
    if not text:
        return None
    text = text.strip()
    m = re.search(r'\{.*\}', text, re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except Exception:
        return None


def parse_role(raw, role):
    obj = extract_json(raw)
    if obj is None:
        return ({'delta': 0.0, 'confidence': 0.0, 'reason': 'parse_fail'}, False) if role != 'judge' else ({'news_score': 0.0, 'r_score': 0.0, 'research_score': 0.0, 'final_delta': 0.0, 'confidence': 0.0, 'feedback': 'parse_fail'}, False)
    try:
        d = float(obj.get('delta', 0.0)) if role != 'judge' else float(obj.get('final_delta', 0.0))
        conf = float(obj.get('confidence', 0.0))
        d = max(-2.0, min(2.0, d)); conf = max(0.0, min(1.0, conf))
        if role == 'judge':
            return {'news_score': float(obj.get('news_score', 0.0)), 'r_score': float(obj.get('r_score', 0.0)),
                    'research_score': float(obj.get('research_score', 0.0)), 'final_delta': d,
                    'confidence': conf, 'feedback': str(obj.get('feedback', ''))[:120]}, True
        return {'delta': d, 'confidence': conf, 'reason': str(obj.get('reason', ''))[:80]}, True
    except Exception:
        return ({'delta': 0.0, 'confidence': 0.0, 'reason': 'parse_fail'}, False) if role != 'judge' else ({'news_score': 0.0, 'r_score': 0.0, 'research_score': 0.0, 'final_delta': 0.0, 'confidence': 0.0, 'feedback': 'parse_fail'}, False)


def rank_ic(y, p, dates):
    d = pd.DataFrame({'p': np.asarray(p), 'y': np.asarray(y), 'date': np.asarray(dates)})
    ics = []
    for _, g in d.groupby('date'):
        if g['p'].nunique() > 1 and g['y'].nunique() > 1:
            c = spearmanr(g['p'], g['y']).statistic
            if np.isfinite(c): ics.append(float(c))
    return float(np.mean(ics)) if ics else None


def metrics(df, score):
    y = df['label_fwd_40bar_ret'].to_numpy(float); p = df[score].to_numpy(float); dates = df['anchor_date'].to_numpy()
    return {'n': int(len(df)), 'n_dates': int(df['anchor_date'].nunique()), 'rank_ic_mean': round(rank_ic(y, p, dates), 4) if rank_ic(y, p, dates) is not None else None,
            'auc': round(float(roc_auc_score((y > 0).astype(int), p)), 4) if len(np.unique(y > 0)) > 1 else None,
            'direction_accuracy': round(float(((p > 0) == (y > 0)).mean()), 4)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--max-new-tokens', type=int, default=160)
    ap.add_argument('--chunk-size', type=int, default=512)
    args = ap.parse_args()
    WORK.mkdir(parents=True, exist_ok=True)
    cfg = load_config(BASE / 'code/amis/stage5/config.yaml')
    panel = load_panel(cfg)
    test = panel[panel['split'] == 'test'].copy().reset_index(drop=True)
    if args.limit:
        test = test.iloc[:args.limit].copy()
    test['m4_id'] = np.arange(len(test))
    test['base_pred'] = pd.to_numeric(test['kit_ret_mean'], errors='coerce').fillna(0.0)
    test['base_std'] = pd.to_numeric(test['kit_ret_std'], errors='coerce').fillna(0.0).clip(lower=1e-6)
    print(json.dumps({'test_rows': len(test), 'actual_k16': int((test['kit_source'] == 'actual').sum())}), flush=True)
    # Build all prompts.
    prompts = {}
    prompts['news'] = [build_messages(r, 'news') for _, r in test.iterrows()]
    prompts['r'] = [build_messages(r, 'r') for _, r in test.iterrows()]
    # vLLM
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, trust_remote_code=True)
    llm = LLM(model=MODEL_DIR, tokenizer=MODEL_DIR, dtype='bfloat16', trust_remote_code=True,
              gpu_memory_utilization=0.82, max_model_len=2048, max_num_seqs=128, disable_log_stats=True, enforce_eager=True)
    sampling = SamplingParams(temperature=0.0, max_tokens=args.max_new_tokens, stop=['<|im_end|>'], skip_special_tokens=True)

    def run_stage(name, msgs, role, records):
        out = []
        t0 = time.time()
        for start in range(0, len(msgs), args.chunk_size):
            chunk = msgs[start:start + args.chunk_size]
            prompt_texts = [tokenizer.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in chunk]
            outputs = llm.generate(prompt_texts, sampling, use_tqdm=False)
            for j, res in enumerate(outputs):
                raw = res.outputs[0].text if res.outputs else ''
                obj, ok = parse_role(raw, role)
                obj['ok'] = ok; obj['raw'] = raw[:500]; obj['id'] = start + j
                out.append(obj)
            print(json.dumps({'stage': name, 'done': min(start + len(chunk), len(msgs)), 'total': len(msgs), 'sec': round(time.time() - t0, 1)}), flush=True)
        return out

    news = run_stage('news', prompts['news'], 'news', None)
    r = run_stage('r', prompts['r'], 'r', None)
    # Research prompts use parsed agents.
    prompts['research'] = []
    for i, row in test.iterrows():
        prompts['research'].append(build_messages(row, 'research', news=news[i], r=r[i]))
    research = run_stage('research', prompts['research'], 'research', None)
    # Judge prompts.
    prompts['judge'] = []
    for i, row in test.iterrows():
        prompts['judge'].append(build_messages(row, 'judge', news=news[i], r=r[i], research=research[i]))
    judge = run_stage('judge', prompts['judge'], 'judge', None)
    # Save role outputs.
    for name, data in [('news', news), ('r', r), ('research', research), ('judge', judge)]:
        (WORK / f'm4_{name}.jsonl').write_text('\n'.join(json.dumps(x, ensure_ascii=False) for x in data), encoding='utf-8')
    # Merge and compute final predicted returns.
    for i in range(len(test)):
        test.loc[i, 'news_delta'] = news[i]['delta']; test.loc[i, 'news_conf'] = news[i]['confidence']
        test.loc[i, 'r_delta'] = r[i]['delta']; test.loc[i, 'r_conf'] = r[i]['confidence']
        test.loc[i, 'research_delta'] = research[i]['delta']; test.loc[i, 'research_conf'] = research[i]['confidence']
        test.loc[i, 'judge_delta'] = judge[i]['final_delta']; test.loc[i, 'judge_conf'] = judge[i]['confidence']
        test.loc[i, 'judge_feedback'] = judge[i].get('feedback', '')
    for name, delta_col, conf_col in [('news', 'news_delta', 'news_conf'), ('r', 'r_delta', 'r_conf'), ('research', 'research_delta', 'research_conf'), ('judge', 'judge_delta', 'judge_conf')]:
        test[name + '_pred'] = test['base_pred'] + test[delta_col] * test['base_std']
    # Evaluation.
    scores = {'base': 'base_pred', 'news_agent': 'news_pred', 'r_agent': 'r_pred', 'research_agent': 'research_pred', 'judge_final': 'judge_pred'}
    result = {'design': {'base': 'KiT K16 kit_ret_mean / kit_ret_std; delta units = Kit std', 'news': 'Qwen7B zero-shot, news features only', 'r': 'Qwen7B zero-shot, R rule-event features only', 'research': 'Qwen7B zero-shot, base + news/R delta', 'judge': 'Qwen7B zero-shot, process scores + final_delta; no future labels', 'training': 'none; zero-shot'},
              'rows': {'test': len(test), 'actual_k16': int((test['kit_source'] == 'actual').sum())},
              'parse_ok': {'news': int(sum(x['ok'] for x in news)), 'r': int(sum(x['ok'] for x in r)), 'research': int(sum(x['ok'] for x in research)), 'judge': int(sum(x['ok'] for x in judge))},
              'metrics': {}, 'judge_role_scores': {'news': np.mean([float(x.get('news_score', 0)) for x in judge]), 'r': np.mean([float(x.get('r_score', 0)) for x in judge]), 'research': np.mean([float(x.get('research_score', 0)) for x in judge])}}
    for subset_name, sub in [('full_test', test), ('actual_test', test[test['kit_source'] == 'actual'])]:
        result['metrics'][subset_name] = {name: metrics(sub, col) for name, col in scores.items()}
        # M1 comparison on the same rows
        import pyarrow  # noqa
        agg = pd.read_parquet(BASE / 'data/stage5/aggregate.parquet')
        mm = sub[['stock_code', 'anchor_date']].merge(agg[['stock_code', 'anchor_date', 'mu_swarm']], on=['stock_code', 'anchor_date'], how='left')
        m1 = metrics(sub.assign(m1_score=mm['mu_swarm'].to_numpy()), 'm1_score')
        result['metrics'][subset_name]['M1_equal_swarm'] = m1
    test.to_csv(WORK / 'm4_test_predictions.csv', index=False)
    (WORK / 'm4_results.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
