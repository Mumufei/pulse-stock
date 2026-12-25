# -*- coding: utf-8 -*-
"""Audit whether the feature values actually vary and carry signal by split."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from stage5.data import load_config
from stage5.m2_train import build_m2_data, Z_FEATURES, metrics_from_probs


def main():
    cfg = load_config('/cold_disk/gaolinfei/pulse-stock/code/amis/stage5/config.yaml')
    df = build_m2_data(cfg)
    features = ['m0_p_fusion'] + [c + '_z' for c in Z_FEATURES]
    out = {'features': features, 'z_features': Z_FEATURES, 'by_split': {}, 'linear_probe': {}}
    for split in ('train', 'valid', 'test'):
        for actual in (False, True):
            key = split + ('_actual' if actual else '_all')
            a = df[df['split'] == split]
            if actual:
                a = a[a['kit_source'] == 'actual']
            rows = {}
            for f in features:
                vals = a[f] if f in a else a[f[:-2] + '_z']
                m = metrics_from_probs(a['label_dir'], vals, a['anchor_date'], a['label_fwd_40bar_ret'])
                rawcol = f[:-2] if f.endswith('_z') else f
                rawcov = float(pd.to_numeric(a[rawcol], errors='coerce').notna().mean()) if rawcol in a else None
                rows[f] = {'n': m['n'], 'n_dates': m['n_dates'], 'raw_nonnull_rate': rawcov,
                           'mean': round(float(vals.mean()), 4), 'std': round(float(vals.std()), 4),
                           'nonzero_z_rate': round(float((vals != 0).mean()), 4) if f.endswith('_z') else None,
                           'auc': m['auc'], 'rank_ic_mean': m['rank_ic_mean'], 'rank_ic_ir': m['rank_ic_ir']}
            out['by_split'][key] = rows
    # A simple linear probe on the same 4,000/1,000 random samples as M2.
    rng = np.random.default_rng(20261225)
    tr_idx = rng.choice(df.index[df['split'] == 'train'].to_numpy(), size=4000, replace=False)
    va_idx = rng.choice(df.index[df['split'] == 'valid'].to_numpy(), size=1000, replace=False)
    tr, va = df.loc[tr_idx], df.loc[va_idx]
    te = df[(df['split'] == 'test') & (df['kit_source'] == 'actual')]
    Xtr = tr[features].astype(float).fillna(0).to_numpy(); Xva = va[features].astype(float).fillna(0).to_numpy(); Xte = te[features].astype(float).fillna(0).to_numpy()
    scaler = StandardScaler().fit(Xtr)
    for name, X, y, dates, rets in [('valid_sample', Xva, va['label_dir'], va['anchor_date'], va['label_fwd_40bar_ret']),
                                    ('test_actual', Xte, te['label_dir'], te['anchor_date'], te['label_fwd_40bar_ret'])]:
        clf = LogisticRegression(C=1.0, max_iter=2000).fit(scaler.transform(Xtr), tr['label_dir'])
        p = clf.predict_proba(scaler.transform(X))[:, 1]
        out['linear_probe'][name] = metrics_from_probs(y, p, dates, rets)
    out['note'] = 'Univariate audit: each z feature is the cross-sectional z used in M2. RankIC uses label_fwd_40bar_ret; AUC uses label_dir.'
    (Path('/cold_disk/gaolinfei/pulse-stock/data/stage5/m2') / 'feature_audit.json').write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(out['linear_probe'], ensure_ascii=False, indent=2))
    for k in ('train_actual', 'valid_actual', 'test_actual'):
        print('\n', k)
        for f in ['m0_p_fusion'] + [c + '_z' for c in Z_FEATURES]:
            print(f, out['by_split'][k][f]['rank_ic_mean'], out['by_split'][k][f]['auc'], out['by_split'][k][f]['std'])


if __name__ == '__main__':
    main()
