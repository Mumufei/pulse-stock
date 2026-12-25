# -*- coding: utf-8 -*-
"""M6-train-minimal: train only 36 role aggregation weights (+ intercept) on M1.

No new features, no new roles, no LLM. The M1 role score matrix is fixed;
train a Ridge regression on train, select alpha by valid RankIC, test once.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

BASE = Path('/cold_disk/gaolinfei/pulse-stock')
WORK = BASE / 'data/stage5/m6_train'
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
    panel['stock_code'] = panel['stock_code'].str.replace(r'\.0$', '', regex=True).str.strip().str.zfill(6)
    panel['anchor_date'] = panel['anchor_date'].astype(str)
    labels = panel[['stock_code', 'anchor_date', 'split', 'label_fwd_40bar_ret', 'label_dir']].copy()
    labels = labels.merge(agg[['stock_code', 'anchor_date', 'kit_source', 'mu_swarm']], on=['stock_code', 'anchor_date'], how='left')
    v = votes[votes['active'].astype(bool)].copy()
    piv = v.pivot_table(index=['stock_code', 'anchor_date'], columns='agent_id', values='score', aggfunc='mean').reset_index()
    labels = labels.merge(piv, on=['stock_code', 'anchor_date'], how='left')
    features = [c for c in labels.columns if c not in ['stock_code', 'anchor_date', 'split', 'label_fwd_40bar_ret', 'label_dir', 'kit_source', 'mu_swarm']]
    labels[features] = labels[features].fillna(0.0)
    tr = labels[labels['split'] == 'train']; va = labels[labels['split'] == 'valid']; te = labels[labels['split'] == 'test']
    Xtr = tr[features].to_numpy(float); Xva = va[features].to_numpy(float); Xte = te[features].to_numpy(float)
    ytr = tr['label_fwd_40bar_ret'].to_numpy(float)
    best = None
    for alpha in ALPHAS:
        pipe = make_pipeline(StandardScaler(), Ridge(alpha=alpha))
        pipe.fit(Xtr, ytr); pv = pipe.predict(Xva)
        ic = rank_ic(va['label_fwd_40bar_ret'].to_numpy(float), pv, va['anchor_date'].to_numpy())
        if best is None or (ic if ic is not None else -9) > best[0]:
            best = (ic if ic is not None else -9, alpha, pipe)
    _, alpha, pipe = best
    labels['m6_train'] = np.nan
    labels.loc[labels['split'] == 'train', 'm6_train'] = pipe.predict(Xtr)
    labels.loc[labels['split'] == 'valid', 'm6_train'] = pipe.predict(Xva)
    labels.loc[labels['split'] == 'test', 'm6_train'] = pipe.predict(Xte)
    # coefficients in standardized space; intercept.
    coef = pipe.named_steps['ridge'].coef_
    intercept = pipe.named_steps['ridge'].intercept_
    wdf = pd.DataFrame({'role': features, 'coef_standardized': coef}).sort_values('coef_standardized', key=lambda s: s.abs(), ascending=False)
    wdf.to_csv(WORK / 'm6_train_weights.csv', index=False)
    res = {'design': {'M6-train': 'train only 36 M1 role aggregation weights + intercept (Ridge)', 'features': len(features), 'raw_data': 'not used', 'new_roles': 'none', 'new_features': 'none'},
           'alpha': alpha, 'intercept': float(intercept),
           'metrics': {}, 'top_weights': wdf.head(10).to_dict(orient='records')}
    for name, sub in [('full_test', labels[labels['split'] == 'test']), ('actual_k16', labels[(labels['split'] == 'test') & (labels['kit_source'] == 'actual')])]:
        res['metrics'][name] = {'M1_mu_swarm': metrics(sub, 'mu_swarm'), 'M6_train': metrics(sub, 'm6_train')}
    labels[['stock_code', 'anchor_date', 'split', 'kit_source', 'label_fwd_40bar_ret', 'label_dir', 'mu_swarm', 'm6_train']].to_csv(WORK / 'm6_train_predictions.csv', index=False)
    (WORK / 'm6_train_results.json').write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
