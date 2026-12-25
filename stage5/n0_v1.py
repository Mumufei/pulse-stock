# -*- coding: utf-8 -*-
"""N0-v1: future-Kline forecasting (simplest future-focused variant).

N0-1 sees the past 40 bars and 87 extracted features, outputs z.
N0-2 receives only z and predicts the next 40 bars (ret, range, log-volume).
No future information is used as input. Future return labels are used only
in the frozen linear-probe validation; N0 itself is trained on future Kline.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from scipy.stats import spearmanr
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from stage5.data import load_config, load_panel
from stage5.m3_simple import groups
from stage5.n0_v0 import _read_bars, probe as linear_probe

BASE = Path('/cold_disk/gaolinfei/pulse-stock')
WORK = BASE / 'data/stage5/n0_v1'
WINDOW = 40
SEQ_DIM = 3


class N0Encoder(nn.Module):
    def __init__(self, tab_dim: int, use_tab: bool = True, hidden: int = 64, z_dim: int = 64):
        super().__init__()
        self.use_tab = use_tab
        self.tab_proj = nn.Sequential(nn.Linear(tab_dim, 32), nn.LayerNorm(32), nn.GELU(), nn.Linear(32, 16), nn.GELU()) if use_tab else None
        self.gru = nn.GRU(SEQ_DIM + (16 if use_tab else 0), hidden, batch_first=True)
        self.z = nn.Sequential(nn.Linear(hidden, z_dim), nn.LayerNorm(z_dim), nn.GELU())

    def forward(self, seq, tab):
        if self.use_tab:
            tp = self.tab_proj(tab).unsqueeze(1).expand(-1, seq.size(1), -1)
            x = torch.cat([seq, tp], dim=2)
        else:
            x = seq
        h, _ = self.gru(x)
        return self.z(h[:, -1, :])


class N0Decoder(nn.Module):
    def __init__(self, z_dim: int = 64, horizon: int = WINDOW, out_dim: int = SEQ_DIM):
        super().__init__()
        self.horizon = horizon; self.out_dim = out_dim
        self.net = nn.Sequential(nn.Linear(z_dim, 128), nn.GELU(), nn.Linear(128, 128), nn.GELU(), nn.Linear(128, horizon * out_dim))

    def forward(self, z):
        return self.net(z).view(z.size(0), self.horizon, self.out_dim)


class N0(nn.Module):
    def __init__(self, tab_dim: int, use_tab: bool = True, horizon: int = WINDOW, hidden: int = 64, z_dim: int = 64):
        super().__init__()
        self.encoder = N0Encoder(tab_dim, use_tab=use_tab, hidden=hidden, z_dim=z_dim)
        self.decoder = N0Decoder(z_dim=z_dim, horizon=horizon)

    def forward(self, seq, tab):
        z = self.encoder(seq, tab)
        return z, self.decoder(z)


class ForecastDataset(Dataset):
    def __init__(self, seq, tab, fut, idx):
        self.seq = torch.tensor(seq[idx], dtype=torch.float32)
        self.tab = torch.tensor(tab[idx], dtype=torch.float32)
        self.fut = torch.tensor(fut[idx], dtype=torch.float32)

    def __len__(self): return len(self.seq)
    def __getitem__(self, i): return self.seq[i], self.tab[i], self.fut[i]


def build_future_data(cfg: dict, horizon: int) -> dict:
    df = load_panel(cfg).copy()
    med = float(pd.to_numeric(df.loc[(df['split'] == 'train') & (df['kit_source'] == 'actual'), 'kit_realized_vol'], errors='coerce').median())
    rv = pd.to_numeric(df['kit_realized_vol'], errors='coerce'); ret = pd.to_numeric(df['kit_ret_mean'], errors='coerce'); pup = pd.to_numeric(df['kit_p_up'], errors='coerce')
    s = pd.to_numeric(df['S_ext_model'], errors='coerce').fillna(0); i = pd.to_numeric(df['I_ext_model'], errors='coerce').fillna(0); d = pd.to_numeric(df['D_ext_model'], errors='coerce').fillna(0)
    z_in = 1.5 * ret / (rv * np.sqrt(40.0) + 1e-9) + 2.0 * (pup - .5)
    z_ext = .8 * s * i / (1 + d)
    gate = 1.0 / (1.0 + np.maximum(0.0, rv / (med + 1e-12) - 1.0))
    df['M0_P'] = pd.Series(1.0 / (1.0 + np.exp(-np.clip(gate * (z_in + z_ext), -8, 8)))).fillna(0.5).to_numpy()
    g = groups(df); g['M0'] = ['M0_P']; g['ALL'] = g['RTK'] + g['MKT'] + ['M0_P']
    tab_cols = [c for c in g['ALL'] if c in df.columns]
    print('tab_cols', len(tab_cols), flush=True)
    n = len(df)
    seqs = np.zeros((n, WINDOW, SEQ_DIM), dtype=np.float32)
    futs = np.zeros((n, horizon, SEQ_DIM), dtype=np.float32)
    has = np.zeros(n, dtype=bool)
    for code, idx in df.groupby('stock_code', sort=False).groups.items():
        b = _read_bars(BASE / f'data/stage0_full/raw_market/{code}_30m_full.json')
        if b is None: continue
        ts = b['ts'].to_numpy(dtype='datetime64[ns]')
        anchor_ts = pd.to_datetime(df.loc[idx, 'anchor_ts'], utc=True).to_numpy(dtype='datetime64[ns]')
        pos = np.searchsorted(ts, anchor_ts, side='right') - 1
        f = b[['ret', 'rng', 'lvol']].to_numpy(np.float32)
        for row, p in zip(idx.to_numpy(), pos):
            if p >= WINDOW - 1 and p + horizon < len(f):
                seqs[row] = f[p - WINDOW + 1:p + 1]
                futs[row] = f[p + 1:p + 1 + horizon]
                has[row] = True
    print('sequence+future coverage', int(has.sum()), '/', n, flush=True)
    tr = has & (df['split'].to_numpy() == 'train')
    seq_mean = seqs[tr].reshape(-1, SEQ_DIM).mean(0); seq_std = seqs[tr].reshape(-1, SEQ_DIM).std(0) + 1e-6
    fut_mean = futs[tr].reshape(-1, SEQ_DIM).mean(0); fut_std = futs[tr].reshape(-1, SEQ_DIM).std(0) + 1e-6
    seqs = np.clip((seqs - seq_mean) / seq_std, -8, 8).astype(np.float32)
    futs = np.clip((futs - fut_mean) / fut_std, -8, 8).astype(np.float32)
    tab = df[tab_cols].apply(pd.to_numeric, errors='coerce').fillna(0.0).to_numpy(np.float32)
    tab_mean = tab[tr].mean(0); tab_std = tab[tr].std(0) + 1e-6
    tab = np.clip((tab - tab_mean) / tab_std, -8, 8).astype(np.float32)
    meta = df[['stock_code', 'anchor_date', 'anchor_ts', 'split', 'kit_source', 'label_fwd_40bar_ret', 'label_dir']].copy()
    meta['has_seq'] = has
    meta.to_csv(WORK / 'meta.csv', index=False)
    np.savez_compressed(WORK / 'sequences.npz', seq=seqs, tab=tab, fut=futs, has=has,
                        seq_mean=seq_mean, seq_std=seq_std, fut_mean=fut_mean, fut_std=fut_std,
                        tab_cols=np.array(tab_cols), horizon=horizon)
    return {'df': df, 'seq': seqs, 'tab': tab, 'fut': futs, 'has': has, 'meta': meta,
            'seq_mean': seq_mean, 'seq_std': seq_std, 'fut_mean': fut_mean, 'fut_std': fut_std,
            'tab_cols': tab_cols}


def train_model(name, use_tab, seq, tab, fut, tr_idx, va_idx, device, epochs, batch, tab_dim, horizon, seed):
    torch.manual_seed(seed); np.random.seed(seed)
    model = N0(tab_dim, use_tab=use_tab, horizon=horizon).to(device)
    tr_loader = DataLoader(ForecastDataset(seq, tab, fut, tr_idx), batch_size=batch, shuffle=True, num_workers=0)
    va_loader = DataLoader(ForecastDataset(seq, tab, fut, va_idx), batch_size=batch, shuffle=False, num_workers=0)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    lossfn = nn.MSELoss(); best = 1e9; t0 = time.time()
    for ep in range(1, epochs + 1):
        model.train(); tot = 0.0; nb = 0
        for s, t, y in tr_loader:
            s, t, y = s.to(device), t.to(device), y.to(device)
            _, pred = model(s, t); loss = lossfn(pred, y)
            opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
            tot += float(loss); nb += 1
        sched.step(); model.eval(); vtot = 0.0; vnb = 0
        with torch.no_grad():
            for s, t, y in va_loader:
                s, t, y = s.to(device), t.to(device), y.to(device)
                _, pred = model(s, t); vtot += float(lossfn(pred, y)); vnb += 1
        vl = vtot / max(vnb, 1)
        print(json.dumps({'model': name, 'epoch': ep, 'train_mse': round(tot / max(nb, 1), 5), 'valid_mse': round(vl, 5), 'sec': round(time.time() - t0, 1)}), flush=True)
        if vl < best:
            best = vl; torch.save({'state_dict': model.state_dict(), 'tab_dim': tab_dim, 'use_tab': use_tab, 'epoch': ep, 'valid_mse': vl}, WORK / f'{name}.pt')
    return {'valid_mse': best, 'epochs': epochs, 'seconds': round(time.time() - t0, 1)}


def forecast_metrics(model, seq, tab, fut, idx, device, seq_mean, seq_std, fut_mean, fut_std, batch=256):
    model.eval(); preds = []
    with torch.no_grad():
        for start in range(0, len(idx), batch):
            j = torch.tensor(idx[start:start + batch], dtype=torch.long)
            _, pred = model(seq[j].to(device), tab[j].to(device))
            preds.append(pred.cpu().numpy())
    pred = np.concatenate(preds, 0)
    tgt = fut[idx].numpy()
    mse = float(((pred - tgt) ** 2).mean())
    per = ((pred - tgt) ** 2).mean(axis=(0, 1))
    # naive persistence in the future target's normalized scale
    last_norm = seq[idx, -1, :].numpy()
    last_raw = last_norm * seq_std + seq_mean
    persist = np.clip((last_raw - fut_mean) / fut_std, -8, 8)[:, None, :].repeat(tgt.shape[1], 1)
    pmse = float(((persist - tgt) ** 2).mean())
    return {'n': int(len(idx)), 'mse': mse, 'r2': 1.0 - mse, 'mse_per_dim': [float(x) for x in per],
            'persistence_mse': pmse, 'persistence_r2': 1.0 - pmse}


def cum_return_signal(pred, meta, idx):
    # Sum predicted future returns; rank against the known future 40bar return.
    s = pred[:, :, 0].sum(axis=1).numpy()
    y = meta.iloc[idx]['label_fwd_40bar_ret'].to_numpy(float)
    dates = meta.iloc[idx]['anchor_date'].to_numpy()
    d = pd.DataFrame({'p': s, 'y': y, 'date': dates})
    ics = []
    for _, g in d.groupby('date'):
        if g['p'].nunique() > 1 and g['y'].nunique() > 1:
            c = spearmanr(g['p'], g['y']).statistic
            if np.isfinite(c): ics.append(float(c))
    auc = float(roc_auc_score((d['y'] > 0).astype(int), d['p'])) if (d['y'] > 0).any() and (d['y'] <= 0).any() else None
    return {'n': len(d), 'rank_ic_mean': round(float(np.mean(ics)), 4) if ics else None,
            'auc': round(auc, 4) if auc is not None else None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--epochs', type=int, default=10)
    ap.add_argument('--batch', type=int, default=256)
    ap.add_argument('--horizon', type=int, default=40)
    ap.add_argument('--seed', type=int, default=20261225)
    args = ap.parse_args()
    WORK.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(8); device = torch.device('cpu')
    cfg = load_config(BASE / 'code/amis/stage5/config.yaml')
    data = build_future_data(cfg, args.horizon)
    seq, tab, fut, has, meta = data['seq'], data['tab'], data['fut'], data['has'], data['meta']
    tr_idx = np.where(has & (meta['split'].to_numpy() == 'train'))[0]
    va_idx = np.where(has & (meta['split'].to_numpy() == 'valid'))[0]
    te_actual_idx = np.where(has & (meta['kit_source'].to_numpy() == 'actual') & (meta['split'].to_numpy() == 'test'))[0]
    print('rows', len(tr_idx), len(va_idx), len(te_actual_idx), 'horizon', args.horizon, flush=True)
    results = {'design': {'N0-1': 'early-fusion GRU over past 40 bars + 87 tabular features; z=64', 'N0-2': 'decoder receives z only; predicts next 40 bars (ret, range, log volume)', 'horizon': args.horizon, 'window': WINDOW, 'labels_used_in_N0': False},
               'data': {'rows_with_sequence': int(has.sum()), 'train': len(tr_idx), 'valid': len(va_idx), 'test_actual': len(te_actual_idx), 'tab_features': len(data['tab_cols'])},
               'forecast': {}, 'probes': {}, 'models': {}}
    seq_t = torch.tensor(seq); tab_t = torch.tensor(tab); fut_t = torch.tensor(fut)
    for name, use_tab in [('all', True), ('kline_only', False)]:
        print('TRAIN', name, flush=True)
        info = train_model(name, use_tab, seq_t, tab_t, fut_t, tr_idx, va_idx, device, args.epochs, args.batch, 87, args.horizon, args.seed)
        ck = torch.load(WORK / f'{name}.pt', map_location=device)
        model = N0(87, use_tab=use_tab, horizon=args.horizon).to(device); model.load_state_dict(ck['state_dict']); model.eval()
        results['models'][name] = info
        results['forecast'][name] = {
            'valid': forecast_metrics(model, seq_t, tab_t, fut_t, va_idx, device, data['seq_mean'], data['seq_std'], data['fut_mean'], data['fut_std']),
            'test_actual': forecast_metrics(model, seq_t, tab_t, fut_t, te_actual_idx, device, data['seq_mean'], data['seq_std'], data['fut_mean'], data['fut_std']),
        }
        # Probe frozen N0-1; use empty z slots as NaN in full meta shape.
        zfull = np.full((len(meta), 64), np.nan, dtype=np.float32)
        with torch.no_grad():
            # encode all rows with valid sequences, batched
            all_idx = np.where(has)[0]
            zs = []
            for start in range(0, len(all_idx), 512):
                j = all_idx[start:start + 512]; z, _ = model(torch.tensor(seq[j]), torch.tensor(tab[j])); zs.append(z.numpy())
            zfull[all_idx] = np.concatenate(zs, 0)
        results['probes'][name] = linear_probe(zfull, meta, name)
        # N0-2 cumulative-return signal on test actual
        with torch.no_grad():
            _, pred = model(seq_t[torch.tensor(te_actual_idx)], tab_t[torch.tensor(te_actual_idx)])
        results['forecast'][name]['test_actual_predicted_cum_return'] = cum_return_signal(pred.detach().cpu(), meta, te_actual_idx)
        print(json.dumps({'forecast': results['forecast'][name], 'probe': results['probes'][name]}, ensure_ascii=False), flush=True)
    results['probes']['raw_87_features'] = linear_probe(tab, meta, 'raw')
    (WORK / 'results.json').write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
