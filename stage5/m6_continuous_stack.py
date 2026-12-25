# -*- coding: utf-8 -*-
"""M6-continuous and M6-stack on top of the fixed M1 36-role swarm.

M6-continuous: replace M1 action/confidence vote aggregation with continuous
role-score aggregation (equal mean and confidence-weighted mean).
M6-stack: train a lightweight meta model on the 36 M1 role scores, 36
confidences and `mu_swarm`; train only on train, select on valid, test once.
No test labels are used for fitting/selection.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from stage5.swarm import cross_sectional_z

BASE = Path('/cold_disk/gaolinfei/pulse-stock')
WORK = BASE / 'data/stage5/m6_continuous_stack'
ALPHAS = (0.01, 0.1, 1.0, 10.0, 100.0, 1000.0)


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
    ri = rank_ic(y, p, dates)
    return {'n': int(len(df)), 'n_dates': int(df['anchor_date'].nunique()),
            'rank_ic_mean': round(float(ri), 4) if ri is not None else None,
            'auc': round(float(roc_auc_score((y > 0).astype(int), p)), 4) if len(np.unique(y > 0)) > 1 else None,
            'direction_accuracy': round(float(((p > 0) == (y > 0)).mean()), 4)}


def main():
    WORK.mkdir(parents=True, exist_ok=True)
    votes = pd.read_parquet(BASE / 'data/stage5/votes.parquet')
    agg = pd.read_parquet(BASE / 'data/stage5/aggregate.parquet')
    panel = pd.read_csv(BASE / 'data/stage0_full/dataset_model/stage0_samples.csv', dtype={'stock_code': str})
    # labels from the same panel; keep only identifiers/labels/split.
    panel['stock_code'] = panel['stock_code'].str.replace(r'\.0$', '', regex=True).str.strip().str.zfill(6)
    panel['anchor_date'] = panel['anchor_date'].astype(str)
    labels = panel[['stock_code', 'anchor_date', 'split', 'label_fwd_40bar_ret', 'label_dir']].copy()
    labels = labels.merge(agg[['stock_code', 'anchor_date', 'kit_source', 'mu_swarm']], on=['stock_code', 'anchor_date'], how='left')
    # continuous aggregates over active roles.
    v = votes[votes['active'].astype(bool)].copy()
    v['wc'] = v['score'] * v['confidence']
    g = v.groupby(['stock_code', 'anchor_date'], sort=False)
    cont = g.agg(cont_equal=('score', 'mean'), cont_conf=('wc', 'sum'), cont_n=('score', 'size')).reset_index()
    conf_sum = g['confidence'].sum().rename('conf_sum').reset_index()
    cont = cont.merge(conf_sum, on=['stock_code', 'anchor_date'], how='left')
    cont['cont_conf'] = np.where(cont['conf_sum'] > 0, cont['cont_conf'] / cont['conf_sum'], cont['cont_equal'])
    labels = labels.merge(cont, on=['stock_code', 'anchor_date'], how='left')
    # M6-stack features: role score/confidence/action, wide + mu_swarm.
    v['score_a'] = np.where(v['active'], v['score'], 0.0)
    v['conf_a'] = np.where(v['active'], v['confidence'], 0.0)
    v['action_a'] = np.where(v['active'], v['action'], 0.0)
    piv_s = v.pivot(index=['stock_code', 'anchor_date'], columns='agent_id', values='score_a')
    piv_c = v.pivot(index=['stock_code', 'anchor_date'], columns='agent_id', values='conf_a')
    piv_a = v.pivot(index=['stock_code', 'anchor_date'], columns='agent_id', values='action_a')
    piv_s.columns = [f'{c}_score' for c in piv_s.columns]
    piv_c.columns = [f'{c}_conf' for c in piv_c.columns]
    piv_a.columns = [f'{c}_act' for c in piv_a.columns]
    feats = pd.concat([piv_s, piv_c, piv_a], axis=1).reset_index()
    labels = labels.merge(feats, on=['stock_code', 'anchor_date'], how='left')
    feature_cols = [c for c in labels.columns if c.endswith(('_score', '_conf', '_act'))]
    if 'mu_swarm' in labels:
        feature_cols = feature_cols + ['mu_swarm']
    # M6-stack model selection by valid RankIC.
    tr = labels[labels['split'] == 'train']; va = labels[labels['split'] == 'valid']; te = labels[labels['split'] == 'test']
    Xtr = tr[feature_cols].apply(pd.to_numeric, errors='coerce').fillna(0).to_numpy(float)
    Xva = va[feature_cols].apply(pd.to_numeric, errors='coerce').fillna(0).to_numpy(float)
    Xte = te[feature_cols].apply(pd.to_numeric, errors='coerce').fillna(0).to_numpy(float)
    ytr = tr['label_fwd_40bar_ret'].to_numpy(float)
    best = None
    for alpha in ALPHAS:
        pipe = make_pipeline(StandardScaler(), Ridge(alpha=alpha))
        pipe.fit(Xtr, ytr); pv = pipe.predict(Xva)
        ic = rank_ic(va['label_fwd_40bar_ret'].to_numpy(float), pv, va['anchor_date'].to_numpy())
        if best is None or (ic if ic is not None else -9) > best[0]:
            best = (ic if ic is not None else -9, alpha, 'Ridge', pipe)
    hgb = HistGradientBoostingRegressor(max_iter=200, learning_rate=.05, max_leaf_nodes=31, l2_regularization=1.0, random_state=20261225)
    hgb.fit(Xtr, ytr); pv = hgb.predict(Xva)
    ih = rank_ic(va['label_fwd_40bar_ret'].to_numpy(float), pv, va['anchor_date'].to_numpy())
    if (ih if ih is not None else -9) > best[0]:
        best = (ih if ih is not None else -9, None, 'HGB', hgb)
    chosen = best[3]
    labels['m6_stack'] = np.nan
    labels.loc[labels['split'] == 'train', 'm6_stack'] = chosen.predict(Xtr)
    labels.loc[labels['split'] == 'valid', 'm6_stack'] = chosen.predict(Xva)
    labels.loc[labels['split'] == 'test', 'm6_stack'] = chosen.predict(Xte)
    # Evaluate continuous candidates; choose best by valid for M6-continuous.
    res = {'design': {'M6-continuous': 'M1 36-role fixed scores; continuous aggregation; no new training',
                       'M6-stack': 'Ridge/HGB on 36 role scores + 36 confidences + 36 actions + mu_swarm; train only; valid selects; test once',
                       'M1': 'M1 action/vote aggregation (mu_swarm)',
                       'features': len(feature_cols), 'ridge_alpha': best[1], 'stack_model': best[2]},
           'metrics': {}, 'selection': {}}
    for subset_name, sub in [('full_test', labels[labels['split'] == 'test']), ('actual_k16', labels[(labels['split'] == 'test') & (labels['kit_source'] == 'actual')])]:
        res['metrics'][subset_name] = {}
        for c in ('mu_swarm', 'cont_equal', 'cont_conf', 'm6_stack'):
            res['metrics'][subset_name][c] = metrics(sub, c)
        res['selection'][subset_name] = {}
    # Continuous selection by valid.
    va = labels[labels['split'] == 'valid']
    cand_ic = {c: rank_ic(va['label_fwd_40bar_ret'].to_numpy(float), va[c].to_numpy(float), va['anchor_date'].to_numpy()) for c in ('cont_equal', 'cont_conf')}
    bestc = max(cand_ic, key=lambda c: cand_ic[c] if cand_ic[c] is not None else -9)
    res['selection']['m6_continuous_valid_ic'] = cand_ic
    res['selection']['m6_continuous_selected'] = bestc
    res['metrics']['full_test']['m6_continuous'] = res['metrics']['full_test'][bestc]
    res['metrics']['actual_k16']['m6_continuous'] = res['metrics']['actual_k16'][bestc]
    # Save test predictions and per-role-continuous summary.
    labels.to_csv(WORK / 'm6_predictions.csv', index=False)
    (WORK / 'm6_results.json').write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
