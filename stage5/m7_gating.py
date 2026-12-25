# -*- coding: utf-8 -*-
"""M7-gating: regime-conditioned soft gating over the fixed M1 36-role scores.

Gate features: volatility / trend / RSI / news coverage / KiT + cross-sectional
market context. Experts: 36 fixed M1 role scores. Train only the small gate
network (MSE and ListNet variants), select by valid RankIC, evaluate test once.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from stage5.data import load_config, load_panel

BASE = Path('/cold_disk/gaolinfei/pulse-stock')
WORK = BASE / 'data/stage5/m7_gating'
GATE_COLS = ['kit_realized_vol', 'd_vol20_ann', 'm30_vol_20bar', 'h2_vol_20',
             'm30_ret_20bar', 'h2_ret_20', 'd_ret_20d', 'm30_rsi12', 'h2_rsi12', 'd_rsi12',
             'text_n_model', 'text_model_coverage', 'kit_ret_mean', 'kit_p_up', 'm30_ret_5bar']


class GateNet(nn.Module):
    def __init__(self, d_gate, n_roles, hidden=16):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_gate, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Linear(hidden, n_roles))
        # near-uniform initialization; small output layer
        nn.init.normal_(self.net[-1].weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.net[-1].bias)
    def forward(self, x, s):
        w = torch.softmax(self.net(x), dim=1)
        return (w * s).sum(dim=1), w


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


def evaluate(model, x, s):
    model.eval()
    with torch.no_grad():
        pred, w = model(x, s)
    return pred.numpy(), w.numpy()


def main():
    WORK.mkdir(parents=True, exist_ok=True)
    votes = pd.read_parquet(BASE / 'data/stage5/votes.parquet')
    agg = pd.read_parquet(BASE / 'data/stage5/aggregate.parquet')
    cfg = load_config(BASE / 'code/amis/stage5/config.yaml')
    panel = load_panel(cfg)
    base = panel[['stock_code', 'anchor_date', 'split', 'kit_source', 'label_fwd_40bar_ret', 'label_dir'] + GATE_COLS].copy()
    base = base.merge(agg[['stock_code', 'anchor_date', 'mu_swarm']], on=['stock_code', 'anchor_date'], how='left')
    v = votes[votes['active'].astype(bool)].copy()
    piv = v.pivot_table(index=['stock_code', 'anchor_date'], columns='agent_id', values='score', aggfunc='mean').reset_index()
    base = base.merge(piv, on=['stock_code', 'anchor_date'], how='left')
    role_cols = [c for c in piv.columns if c not in ('stock_code', 'anchor_date')]
    base[role_cols] = base[role_cols].fillna(0.0)
    # Cross-sectional market context by anchor date.
    for c in ['d_ret_20d', 'kit_realized_vol', 'text_n_model', 'm30_vol_20bar']:
        base[f'mkt_med_{c}'] = base.groupby('anchor_date')[c].transform('median')
    gate_cols = GATE_COLS + [f'mkt_med_{c}' for c in ['d_ret_20d', 'kit_realized_vol', 'text_n_model', 'm30_vol_20bar']]
    base['kit_actual'] = (base['kit_source'] == 'actual').astype(float)
    gate_cols = gate_cols + ['kit_actual']
    # Normalize gate features on train only; clip.
    tr_mask = base['split'] == 'train'
    gm = base.loc[tr_mask, gate_cols].apply(pd.to_numeric, errors='coerce').fillna(0).to_numpy(float)
    gmean = gm.mean(0); gstd = gm.std(0) + 1e-6
    X = ((base[gate_cols].apply(pd.to_numeric, errors='coerce').fillna(0).to_numpy(float) - gmean) / gstd).clip(-8, 8).astype(np.float32)
    S = base[role_cols].to_numpy(np.float32)
    y = base['label_fwd_40bar_ret'].to_numpy(float)
    splits = base['split'].to_numpy()
    dates = base['anchor_date'].to_numpy()
    device = torch.device('cpu'); torch.set_num_threads(8)
    xt = torch.tensor(X); st = torch.tensor(S); yt = torch.tensor(y, dtype=torch.float32)
    tr_idx = np.where(splits == 'train')[0]; va_idx = np.where(splits == 'valid')[0]; te_idx = np.where(splits == 'test')[0]
    res = {'design': {'experts': 'M1 36 fixed role scores', 'gate_inputs': gate_cols, 'gate_net': 'Linear(d,16)+LN+GELU+Linear(16,36) → softmax', 'training': 'gate network only; MSE and ListNet variants; valid RankIC selection; test once'},
           'metrics': {}, 'variants': {}, 'gate_inputs': gate_cols}
    models = {}
    # MSE variant: random mini-batches.
    for mode in ('mse', 'listnet'):
        torch.manual_seed(20261225); np.random.seed(20261225)
        model = GateNet(len(gate_cols), len(role_cols)).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)
        epochs = 12
        for ep in range(epochs):
            model.train()
            if mode == 'mse':
                perm = np.random.permutation(tr_idx)
                for start in range(0, len(perm), 512):
                    ii = perm[start:start + 512]
                    pred, _ = model(xt[torch.tensor(ii)], st[torch.tensor(ii)])
                    loss = nn.functional.mse_loss(pred, yt[torch.tensor(ii)])
                    opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            else:
                # one optimizer step per anchor date: ListNet over cross-section.
                dtr = pd.Series(dates[tr_idx]).value_counts()
                for d in dtr.index:
                    ii = tr_idx[dates[tr_idx] == d]
                    pred, _ = model(xt[torch.tensor(ii)], st[torch.tensor(ii)])
                    # rank target distribution
                    q = torch.softmax(torch.tensor(rankdata(y[ii], method='average') / max(len(ii), 1), dtype=torch.float32) * 5.0, dim=0)
                    logp = torch.log_softmax(pred, dim=0)
                    loss = -(q * logp).sum()
                    opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            # evaluate valid
            va_pred, _ = evaluate(model, xt[torch.tensor(va_idx)], st[torch.tensor(va_idx)])
            vac = rank_ic(y[va_idx], va_pred, dates[va_idx])
            if (ep + 1) in (4, 8, 12):
                print(json.dumps({'mode': mode, 'epoch': ep + 1, 'valid_rank_ic': round(vac, 4) if vac is not None else None}), flush=True)
        models[mode] = model
        res['variants'][mode] = {}
        for name, idx in [('full_test', te_idx), ('actual_k16', te_idx[(base.loc[te_idx, 'kit_source'] == 'actual').to_numpy()])]:
            pred, w = evaluate(model, xt[torch.tensor(idx)], st[torch.tensor(idx)])
            sub = base.loc[idx].copy(); sub['m7'] = pred
            res['variants'][mode][name] = {'metrics': metrics(sub, 'm7'), 'gate_weights_mean_std': w.mean(0).tolist()[:5]}
        # valid metric
        vp, _ = evaluate(model, xt[torch.tensor(va_idx)], st[torch.tensor(va_idx)])
        res['variants'][mode]['valid'] = {'rank_ic_mean': round(rank_ic(y[va_idx], vp, dates[va_idx]), 4) if rank_ic(y[va_idx], vp, dates[va_idx]) is not None else None}
    # Choose best by valid IC; but both use same train; report both, no test selection.
    # Final M7 = listnet (ranking-aligned); card will report both.
    bestmode = max(res['variants'], key=lambda m: res['variants'][m]['valid']['rank_ic_mean'] or -9)
    model = models[bestmode]
    base['m7'] = np.nan
    for idx in (tr_idx, va_idx, te_idx):
        p, _ = evaluate(model, xt[torch.tensor(idx)], st[torch.tensor(idx)]); base.loc[idx, 'm7'] = p
    for name, sub in [('full_test', base[base['split'] == 'test']), ('actual_k16', base[(base['split'] == 'test') & (base['kit_source'] == 'actual')])]:
        res['metrics'][name] = {'M1_mu_swarm': metrics(sub, 'mu_swarm'), 'M7_gating': metrics(sub, 'm7')}
    res['selected_variant_by_valid'] = bestmode
    base[['stock_code', 'anchor_date', 'split', 'kit_source', 'label_fwd_40bar_ret', 'label_dir', 'mu_swarm', 'm7']].to_csv(WORK / 'm7_predictions.csv', index=False)
    (WORK / 'm7_results.json').write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
