# -*- coding: utf-8 -*-
"""M3-simple: all-feature upper-bound test on real-K16 train/valid/test.

This is a fast, CPU-only diagnostic of the extracted features, not an LLM.
It asks: if we combine R/T/K/market/2h features and fit a simple model, can
we beat M1/M0 on the actual-K16 test split? Test is never used for selection.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from stage5.data import load_config, load_panel
from stage5.swarm import signal_metrics


def groups(df):
    rbase = ['S_ext_rule', 'I_ext_rule', 'D_ext_rule', 'text_n_used', 'text_n_window', 'bull_ratio_rule', 'text_weight_sum']
    event = [c for c in df.columns if c.startswith('rule_event_') and c != 'rule_event_n']
    R = [c for c in rbase + event if c in df.columns]
    T = ['S_ext_model', 'I_ext_model', 'D_ext_model', 'text_n_model', 'bull_ratio_model', 'text_model_coverage']
    K = ['kit_ret_mean', 'kit_ret_std', 'kit_p_up', 'kit_q05', 'kit_q25', 'kit_q50', 'kit_q75', 'kit_q95', 'kit_realized_vol']
    MKT = [c for c in df.columns if c.startswith(('m30_', 'h2_', 'd_', 'intraday_')) and c not in ('kit_ret_mean', 'kit_ret_std', 'kit_p_up', 'kit_q05', 'kit_q25', 'kit_q50', 'kit_q75', 'kit_q95', 'kit_realized_vol')]
    return {'R': R, 'T': T, 'K': K, 'MKT': sorted(set(MKT)), 'RTK': R + T + K}


def score_metrics(df, col):
    m = signal_metrics(df.assign(_score=df[col]), '_score')
    return {k: m.get(k) for k in ('n', 'n_dates', 'rank_ic_mean', 'rank_ic_ir', 'rank_ic_positive_ratio', 'auc', 'direction_accuracy')}


def main():
    cfg = load_config('/cold_disk/gaolinfei/pulse-stock/code/amis/stage5/config.yaml')
    df = load_panel(cfg).copy()
    df = df[df['kit_source'] == 'actual'].copy()
    # M0 formula on this actual subset (same train-median vol gate as stage4).
    med = float(pd.to_numeric(df.loc[df['split'] == 'train', 'kit_realized_vol'], errors='coerce').median())
    rv = pd.to_numeric(df['kit_realized_vol'], errors='coerce'); ret = pd.to_numeric(df['kit_ret_mean'], errors='coerce'); pup = pd.to_numeric(df['kit_p_up'], errors='coerce')
    s = pd.to_numeric(df['S_ext_model'], errors='coerce').fillna(0); i = pd.to_numeric(df['I_ext_model'], errors='coerce').fillna(0); d = pd.to_numeric(df['D_ext_model'], errors='coerce').fillna(0)
    z_in = 1.5 * ret / (rv * np.sqrt(40.0) + 1e-9) + 2.0 * (pup - .5)
    z_ext = .8 * s * i / (1 + d)
    gate = 1.0 / (1.0 + np.maximum(0.0, rv / (med + 1e-12) - 1.0))
    df['M0_P'] = 1.0 / (1.0 + np.exp(-np.clip(gate * (z_in + z_ext), -8, 8)))
    g = groups(df)
    g['M0'] = ['M0_P']; g['ALL'] = g['RTK'] + g['MKT'] + ['M0_P']; g['ALL_noM0'] = g['RTK'] + g['MKT']
    print(json.dumps({k: len(v) for k, v in g.items()}, ensure_ascii=False), flush=True)
    tr = df[df['split'] == 'train'].copy(); va = df[df['split'] == 'valid'].copy(); te = df[df['split'] == 'test'].copy()
    res = {'data': {'train': len(tr), 'valid': len(va), 'test': len(te)}, 'groups': {k: len(v) for k, v in g.items()},
           'm0_formula': {'valid': score_metrics(va, 'M0_P'), 'test': score_metrics(te, 'M0_P')}, 'models': {}, 'selection': 'valid RankIC'}
    for name, cols in g.items():
        cols = [c for c in cols if c in df.columns]
        Xtr = tr[cols].apply(pd.to_numeric, errors='coerce').fillna(0).to_numpy(); Xv = va[cols].apply(pd.to_numeric, errors='coerce').fillna(0).to_numpy(); Xt = te[cols].apply(pd.to_numeric, errors='coerce').fillna(0).to_numpy()
        ytr = tr['label_fwd_40bar_ret'].to_numpy(float)
        best = None
        for alpha in (.01, .1, 1.0, 10.0, 100.0, 1000.0):
            pipe = make_pipeline(StandardScaler(), Ridge(alpha=alpha))
            pipe.fit(Xtr, ytr)
            pv = pipe.predict(Xv); pt = pipe.predict(Xt)
            mv = score_metrics(va.assign(_pred=pv), '_pred'); mt = score_metrics(te.assign(_pred=pt), '_pred')
            key = mv.get('rank_ic_mean') if mv.get('rank_ic_mean') is not None else -9
            if best is None or key > best['valid_rank']:
                best = {'model': 'Ridge', 'alpha': alpha, 'valid': mv, 'test': mt, 'valid_rank': key, 'pred_test': pt}
        # HGB default small model (no hyperparameter search; valid only chooses between Ridge and HGB)
        hgb = HistGradientBoostingRegressor(max_iter=200, learning_rate=.05, max_leaf_nodes=15, l2_regularization=1.0, min_samples_leaf=20, random_state=20261225)
        hgb.fit(Xtr, ytr); pvh = hgb.predict(Xv); pth = hgb.predict(Xt)
        mh = score_metrics(va.assign(_pred=pvh), '_pred'); mth = score_metrics(te.assign(_pred=pth), '_pred')
        hcand = {'model': 'HGB', 'valid': mh, 'test': mth, 'valid_rank': mh.get('rank_ic_mean') if mh.get('rank_ic_mean') is not None else -9, 'pred_test': pth}
        if hcand['valid_rank'] > best['valid_rank']:
            best = hcand
        res['models'][name] = {'selected_by_valid': best['model'], 'alpha': best.get('alpha'), 'valid': best['valid'], 'test': best['test']}
        print(name, 'best', best['model'], 'valid', best['valid'].get('rank_ic_mean'), 'test', best['test'].get('rank_ic_mean'), 'AUC', best['test'].get('auc'), flush=True)
    # write test predictions of ALL (selected model) for transparency
    cols = g['ALL']; Xtr = tr[cols].apply(pd.to_numeric, errors='coerce').fillna(0).to_numpy(); Xte = te[cols].apply(pd.to_numeric, errors='coerce').fillna(0).to_numpy(); ytr = tr['label_fwd_40bar_ret'].to_numpy(float)
    m = res['models']['ALL']; pipe = make_pipeline(StandardScaler(), Ridge(alpha=m['alpha'])) if m['selected_by_valid'] == 'Ridge' else HistGradientBoostingRegressor(max_iter=200, learning_rate=.05, max_leaf_nodes=15, l2_regularization=1.0, min_samples_leaf=20, random_state=20261225)
    pipe.fit(Xtr, ytr); pred = pipe.predict(Xte)
    outdf = te[['stock_code', 'anchor_date', 'label_fwd_40bar_ret', 'label_dir']].copy(); outdf['M3_score'] = pred
    outdf.to_parquet('/cold_disk/gaolinfei/pulse-stock/data/stage5/m3_simple_test_predictions.parquet', index=False)
    p = Path('/cold_disk/gaolinfei/pulse-stock/data/stage5/m3_simple.json'); p.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding='utf-8')
    print('saved', p)
    print(json.dumps(res, ensure_ascii=False, indent=2)[:12000])


if __name__ == '__main__':
    main()
