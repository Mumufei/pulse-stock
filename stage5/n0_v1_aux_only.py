# -*- coding: utf-8 -*-
"""Aux-only diagnostic for N0-v1: use R/T/K/M0 features, no K-line sequence.

This answers whether the attached information can predict future Kline when
Kline input is unavailable. It is a diagnostic, not a replacement model.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from stage5.n0_v0 import probe
from stage5.n0_v1 import N0, forecast_metrics, train_model

BASE = Path('/cold_disk/gaolinfei/pulse-stock')
WORK = BASE / 'data/stage5/n0_v1'


def main():
    z = np.load(WORK / 'sequences.npz', allow_pickle=True)
    seq = z['seq']; tab = z['tab']; fut = z['fut']; has = z['has']
    tab_cols = list(z['tab_cols']); meta = pd.read_csv(WORK / 'meta.csv', dtype={'stock_code': str})
    # 87 = R18 + T6 + K9 + MKT53 + M0_P1. Aux = R/T/K/M0_P; MKT are Kline-derived.
    aux_idx = [i for i, c in enumerate(tab_cols) if not c.startswith(('m30_', 'h2_', 'd_', 'intraday_'))]
    print('aux features', len(aux_idx), [tab_cols[i] for i in aux_idx][:8], flush=True)
    tab_aux = tab[:, aux_idx]
    tr = np.where(has & (meta['split'].to_numpy() == 'train'))[0]
    va = np.where(has & (meta['split'].to_numpy() == 'valid'))[0]
    te = np.where(has & (meta['kit_source'].to_numpy() == 'actual') & (meta['split'].to_numpy() == 'test'))[0]
    device = torch.device('cpu'); torch.set_num_threads(8)
    seq_zero = torch.zeros_like(torch.tensor(seq))
    info = train_model('aux_only', True, seq_zero, torch.tensor(tab_aux), torch.tensor(fut), tr, va, device, 10, 256, len(aux_idx), 40, 20261225)
    ck = torch.load(WORK / 'aux_only.pt', map_location=device)
    model = N0(len(aux_idx), use_tab=True, horizon=40).to(device); model.load_state_dict(ck['state_dict']); model.eval()
    fc = {'valid': forecast_metrics(model, seq_zero, torch.tensor(tab_aux), torch.tensor(fut), va, device, z['seq_mean'], z['seq_std'], z['fut_mean'], z['fut_std']),
          'test_actual': forecast_metrics(model, seq_zero, torch.tensor(tab_aux), torch.tensor(fut), te, device, z['seq_mean'], z['seq_std'], z['fut_mean'], z['fut_std'])}
    zfull = np.full((len(meta), 64), np.nan, dtype=np.float32)
    with torch.no_grad():
        all_idx = np.where(has)[0]
        zs = []
        for start in range(0, len(all_idx), 512):
            j = all_idx[start:start + 512]
            zz, _ = model(seq_zero[torch.tensor(j)], torch.tensor(tab_aux)[torch.tensor(j)])
            zs.append(zz.numpy())
        zfull[all_idx] = np.concatenate(zs, 0)
    res = {'aux_features': len(aux_idx), 'features_columns': [tab_cols[i] for i in aux_idx], 'model': info, 'forecast': fc,
           'probe': probe(zfull, meta, 'aux_only'), 'note': 'Kline sequence is zero; R/T/K/M0 features only. MKT group excluded because it is Kline-derived.'}
    (WORK / 'aux_only_results.json').write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({'model': info, 'forecast': fc, 'probe': res['probe']}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
