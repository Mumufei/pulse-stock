# -*- coding: utf-8 -*-
"""M4-minimal structured swarm prototype (local fallback).

Base: KiT K16 forecast.
Shallow agents: news analyst (text features), R analyst (rule event features),
research (meta combination), judge (validation-based credibility weighting).
This is a non-LLM structured stand-in for the prompt swarm; it is run locally
because the remote server was unreachable.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

ROOT = Path(r'F:\20_projects\40-多模态机器学习课程作业')
OUT = ROOT / 'output' / 'stage5' / 'm4_minimal'
OUT.mkdir(parents=True, exist_ok=True)
ALPHAS = (0.01, 0.1, 1.0, 10.0, 100.0, 1000.0)


def rank_ic(y, p, dates):
    if len(y) == 0: return None
    ics = []
    d = pd.DataFrame({'p': np.asarray(p), 'y': np.asarray(y), 'date': np.asarray(dates)})
    for _, g in d.groupby('date'):
        if g['p'].nunique() > 1 and g['y'].nunique() > 1:
            c = spearmanr(g['p'], g['y']).statistic
            if np.isfinite(c): ics.append(float(c))
    return round(float(np.mean(ics)), 4) if ics else None


def metrics(y, p, dates):
    return {'n': int(len(y)), 'rank_ic_mean': rank_ic(y, p, dates),
            'auc': round(float(roc_auc_score((np.asarray(y) > 0).astype(int), p)), 4) if len(np.unique(np.asarray(y) > 0)) > 1 else None,
            'direction_accuracy': round(float(((np.asarray(p) > 0) == (np.asarray(y) > 0)).mean()), 4)}


def fit_select(Xtr, Xva, ytr, yva, dates_va):
    best = None
    sc = StandardScaler().fit(Xtr)
    Xtrs, Xvas = sc.transform(Xtr), sc.transform(Xva)
    for a in ALPHAS:
        m = Ridge(alpha=a).fit(Xtrs, ytr)
        p = m.predict(Xvas); ic = rank_ic(yva, p, dates_va)
        if best is None or (ic if ic is not None else -9) > best[0]:
            best = (ic if ic is not None else -9, a, m, sc)
    return best[1], best[2], best[3]


def apply_model(model, sc, X):
    return model.predict(sc.transform(X))


def main():
    meta = pd.read_csv(ROOT / 'output' / 'stage5' / 'n0_v0' / 'meta.csv', dtype={'stock_code': str})
    kit = pd.read_csv(ROOT / 'output' / 'stage0_full_model' / 'kit_stats_k16q25_300.csv', dtype={'stock_code': str})
    ev = pd.read_csv(ROOT / 'output' / 'stage0_full_model' / 'text_event_features_300.csv', dtype={'stock_code': str})
    tx = pd.read_csv(ROOT / 'output' / 'stage0_full_model' / 'text_r2_features_300.csv', dtype={'stock_code': str})
    for d in (kit, ev, tx): d['anchor_date'] = d['anchor_date'].astype(str)
    m = meta.merge(kit, on=['stock_code', 'anchor_date'], how='inner', suffixes=('', '_k')).merge(ev, on=['stock_code', 'anchor_date'], how='inner').merge(tx, on=['stock_code', 'anchor_date'], how='inner')
    m = m[m['kit_source'] == 'actual'].copy()
    # Fill label from N0 meta; verify labels.
    print('merged', m.shape, m['split'].value_counts().to_dict(), flush=True)
    base_cols = ['kit_ret_mean', 'kit_p_up', 'kit_realized_vol']
    news_cols = ['S_ext_r2', 'I_ext_r2', 'D_ext_r2', 'bull_ratio_r2', 'text_n_r2', 'text_coverage_r2']
    r_cols = [c for c in m.columns if c.startswith('rule_event_')]
    y = m['label_fwd_40bar_ret'].to_numpy(float)
    b = m['kit_ret_mean'].to_numpy(float)
    tr = m['split'] == 'train'; va = m['split'] == 'valid'; te = m['split'] == 'test'
    Xb = m[base_cols].apply(pd.to_numeric, errors='coerce').fillna(0).to_numpy(float)
    Xn = np.column_stack([Xb, m[news_cols].apply(pd.to_numeric, errors='coerce').fillna(0).to_numpy(float)])
    Xr = np.column_stack([Xb, m[r_cols].apply(pd.to_numeric, errors='coerce').fillna(0).to_numpy(float)])
    # Selection and full fits.
    a_n, mn, sn = fit_select(Xn[tr], Xn[va], y[tr], y[va], m.loc[va, 'anchor_date'])
    a_r, mr, sr = fit_select(Xr[tr], Xr[va], y[tr], y[va], m.loc[va, 'anchor_date'])
    # OOF predictions for the researcher to avoid training on in-sample agent predictions.
    oof_n = np.zeros(len(m)); oof_r = np.zeros(len(m))
    kf = KFold(n_splits=5, shuffle=True, random_state=20261225)
    for ftr, fva in kf.split(np.where(tr)[0]):
        tr_idx = np.where(tr)[0][ftr]; va_idx = np.where(tr)[0][fva]
        _, mn_f, sn_f = fit_select(Xn[tr_idx], Xn[va_idx], y[tr_idx], y[va_idx], m.loc[va_idx, 'anchor_date'])
        _, mr_f, sr_f = fit_select(Xr[tr_idx], Xr[va_idx], y[tr_idx], y[va_idx], m.loc[va_idx, 'anchor_date'])
        oof_n[va_idx] = apply_model(mn_f, sn_f, Xn[va_idx]); oof_r[va_idx] = apply_model(mr_f, sr_f, Xr[va_idx])
    # Research meta uses base + agent OOF predictions for train; full-agent predictions for valid/test.
    pn = apply_model(mn, sn, Xn); pr = apply_model(mr, sr, Xr)
    Xmeta = np.column_stack([b, np.where(tr, oof_n, pn), np.where(tr, oof_r, pr)])
    Xmeta_tr = Xmeta[tr]; ytr = y[tr]; yva = y[va]
    a_m, mm, sm = fit_select(Xmeta_tr, Xmeta[va], ytr, yva, m.loc[va, 'anchor_date'])
    pm = apply_model(mm, sm, Xmeta)
    # Judge: score and weight on valid, then apply weights to test.
    def score(p):
        return metrics(y[va], p[va], m.loc[va, 'anchor_date'])['rank_ic_mean'] or 0
    names = ['base_kit', 'news_agent', 'r_agent', 'research_agent']; preds = [b, pn, pr, pm]
    valid_ics = {n: score(p) for n, p in zip(names, preds)}
    pos = {n: max(0.0, v) for n, v in valid_ics.items()}
    if sum(pos.values()) <= 1e-12:
        weights = {n: 0.25 for n in names}
    else:
        weights = {n: pos[n] / sum(pos.values()) for n in names}
    final = sum(weights[n] * p for n, p in zip(names, preds))
    res = {'design': {'base': 'KiT K16 kit_ret_mean', 'news_agent': 'Ridge on KiT base + text R2 features', 'r_agent': 'Ridge on KiT base + rule event features', 'research_agent': 'Ridge meta on KiT base + OOF news/R predictions', 'judge': 'validation RankIC weighting of base/news/R/research'},
           'data': {'train': int(tr.sum()), 'valid': int(va.sum()), 'test': int(te.sum()), 'features': {'base': base_cols, 'news': news_cols, 'r': r_cols}},
           'selected_alpha': {'news_agent': a_n, 'r_agent': a_r, 'research_agent': a_m},
           'valid_rank_ic': valid_ics, 'judge_weights': weights,
           'metrics': {n: {'valid': metrics(y[va], p[va], m.loc[va, 'anchor_date']), 'test': metrics(y[te], p[te], m.loc[te, 'anchor_date'])} for n, p in zip(names + ['judge_final'], preds + [final])}}
    # Save predictions for test.
    out = m.loc[te, ['stock_code', 'anchor_date', 'split', 'label_fwd_40bar_ret', 'label_dir']].copy()
    for n, p in zip(names, preds): out[n] = p[te]
    out['judge_final'] = final[te]
    out.to_csv(OUT / 'm4_minimal_test_predictions.csv', index=False)
    (OUT / 'm4_minimal_results.json').write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
