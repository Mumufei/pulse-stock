# -*- coding: utf-8 -*-
"""N0-v0: split feature extractor (N0-1) and reconstructor (N0-2).

N0-1 is an early-fusion encoder over a 40-bar 30m Kline window (last 8 bars
masked) and the 87 extracted tabular features. N0-2 decodes only z to the
masked 8 bars. The task is self-supervised; future-return labels are used
ONLY after freezing N0-1, to run a linear probe for validation.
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
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from stage5.data import load_config, load_panel
from stage5.m3_simple import groups

BASE = Path('/cold_disk/gaolinfei/pulse-stock')
WORK = BASE / 'data/stage5/n0_v0'
N_MASK = 8
WINDOW = 40
SEQ_DIM = 3  # ret, high-low range, log volume


class N0Encoder(nn.Module):
    """N0-1: early-fusion encoder producing latent z."""
    def __init__(self, tab_dim: int, use_tab: bool = True, hidden: int = 64, z_dim: int = 64):
        super().__init__()
        self.use_tab = use_tab
        self.tab_proj = nn.Sequential(nn.Linear(tab_dim, 32), nn.LayerNorm(32), nn.GELU(), nn.Linear(32, 16), nn.GELU()) if use_tab else None
        self.gru = nn.GRU(SEQ_DIM + (16 if use_tab else 0) + 1, hidden, batch_first=True)
        self.z = nn.Sequential(nn.Linear(hidden, z_dim), nn.LayerNorm(z_dim), nn.GELU())

    def forward(self, seq, tab):
        # seq: (B,40,3) normalized PIT features; tab: (B,tab_dim) standardized.
        x = seq.clone()
        x[:, -N_MASK:, :] = 0.0
        mask = torch.zeros((seq.size(0), seq.size(1), 1), device=seq.device)
        mask[:, -N_MASK:, :] = 1.0
        if self.use_tab:
            tp = self.tab_proj(tab).unsqueeze(1).expand(-1, seq.size(1), -1)
            x = torch.cat([x, mask, tp], dim=2)
        else:
            x = torch.cat([x, mask], dim=2)
        h, _ = self.gru(x)
        return self.z(h[:, -1, :])


class N0Decoder(nn.Module):
    """N0-2: decoder; receives only z, reconstructs the 8 masked bars."""
    def __init__(self, z_dim: int = 64, out_bars: int = N_MASK, out_dim: int = SEQ_DIM):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(z_dim, 128), nn.GELU(), nn.Linear(128, 64), nn.GELU(), nn.Linear(64, out_bars * out_dim))
        self.out_bars = out_bars; self.out_dim = out_dim

    def forward(self, z):
        return self.net(z).view(z.size(0), self.out_bars, self.out_dim)


class N0(nn.Module):
    def __init__(self, tab_dim: int, use_tab: bool = True, hidden: int = 64, z_dim: int = 64):
        super().__init__()
        self.encoder = N0Encoder(tab_dim, use_tab=use_tab, hidden=hidden, z_dim=z_dim)
        self.decoder = N0Decoder(z_dim=z_dim)

    def forward(self, seq, tab):
        z = self.encoder(seq, tab)
        return z, self.decoder(z)


class SeqDataset(Dataset):
    def __init__(self, seq, tab, y, idx):
        self.seq = torch.tensor(seq[idx], dtype=torch.float32)
        self.tab = torch.tensor(tab[idx], dtype=torch.float32)
        self.y = torch.tensor(y[idx], dtype=torch.float32)

    def __len__(self):
        return len(self.seq)

    def __getitem__(self, i):
        return self.seq[i], self.tab[i], self.y[i]


def _read_bars(path: Path) -> pd.DataFrame | None:
    if not path.exists():
        return None
    raw = json.loads(path.read_text(encoding='utf-8'))
    pts = raw.get('points', raw) if isinstance(raw, dict) else raw
    if not pts:
        return None
    b = pd.DataFrame(pts)
    b['ts'] = pd.to_datetime(b['time']).dt.tz_localize('Asia/Shanghai').dt.tz_convert('UTC')
    for c in ('open', 'high', 'low', 'close', 'volume'):
        b[c] = pd.to_numeric(b[c], errors='coerce')
    b = b.dropna(subset=['ts', 'close']).sort_values('ts').drop_duplicates('ts').reset_index(drop=True)
    close = b['close'].replace(0, np.nan)
    ret = b['close'].pct_change(fill_method=None).fillna(0.0)
    rng = ((b['high'] - b['low']) / close).fillna(0.0)
    lvol = np.log1p(b['volume'].fillna(0.0).clip(lower=0.0))
    b['ret'] = ret.clip(-0.5, 0.5); b['rng'] = rng.clip(0, 0.5); b['lvol'] = lvol
    return b


def build_sequences(cfg: dict) -> dict:
    df = load_panel(cfg).copy()
    # M0 P_fusion on the actual K16 formula scale.
    med = float(pd.to_numeric(df.loc[(df['split'] == 'train') & (df['kit_source'] == 'actual'), 'kit_realized_vol'], errors='coerce').median())
    rv = pd.to_numeric(df['kit_realized_vol'], errors='coerce'); ret = pd.to_numeric(df['kit_ret_mean'], errors='coerce'); pup = pd.to_numeric(df['kit_p_up'], errors='coerce')
    s = pd.to_numeric(df['S_ext_model'], errors='coerce').fillna(0); i = pd.to_numeric(df['I_ext_model'], errors='coerce').fillna(0); d = pd.to_numeric(df['D_ext_model'], errors='coerce').fillna(0)
    z_in = 1.5 * ret / (rv * np.sqrt(40.0) + 1e-9) + 2.0 * (pup - .5)
    z_ext = .8 * s * i / (1 + d)
    gate = 1.0 / (1.0 + np.maximum(0.0, rv / (med + 1e-12) - 1.0))
    df['M0_P'] = pd.Series(1.0 / (1.0 + np.exp(-np.clip(gate * (z_in + z_ext), -8, 8)))).fillna(0.5).to_numpy()
    g = groups(df)
    g['M0'] = ['M0_P']
    g['ALL'] = g['RTK'] + g['MKT'] + ['M0_P']
    tab_cols = [c for c in g['ALL'] if c in df.columns]
    print('tab_cols', len(tab_cols), flush=True)
    n = len(df)
    seqs = np.zeros((n, WINDOW, SEQ_DIM), dtype=np.float32)
    ys = np.zeros((n, N_MASK, SEQ_DIM), dtype=np.float32)
    has = np.zeros(n, dtype=bool)
    for code, idx in df.groupby('stock_code', sort=False).groups.items():
        b = _read_bars(BASE / f'data/stage0_full/raw_market/{code}_30m_full.json')
        if b is None:
            continue
        ts = b['ts'].to_numpy(dtype='datetime64[ns]')
        anchor_ts = pd.to_datetime(df.loc[idx, 'anchor_ts'], utc=True).to_numpy(dtype='datetime64[ns]')
        pos = np.searchsorted(ts, anchor_ts, side='right') - 1
        f = b[['ret', 'rng', 'lvol']].to_numpy(np.float32)
        for row, p in zip(idx.to_numpy(), pos):
            if p >= WINDOW - 1:
                seqs[row] = f[p - WINDOW + 1:p + 1]
                ys[row] = f[p - N_MASK + 1:p + 1]
                has[row] = True
    print('sequence coverage', int(has.sum()), '/', n, flush=True)
    # scale using train only; final arrays are normalized.
    tr = has & (df['split'].to_numpy() == 'train')
    seq_mean = seqs[tr].reshape(-1, SEQ_DIM).mean(0); seq_std = seqs[tr].reshape(-1, SEQ_DIM).std(0) + 1e-6
    seqs = np.clip((seqs - seq_mean) / seq_std, -8, 8).astype(np.float32)
    ys = np.clip((ys - seq_mean) / seq_std, -8, 8).astype(np.float32)
    tab = df[tab_cols].apply(pd.to_numeric, errors='coerce').fillna(0.0).to_numpy(np.float32)
    tab_mean = tab[tr].mean(0); tab_std = tab[tr].std(0) + 1e-6
    tab = np.clip((tab - tab_mean) / tab_std, -8, 8).astype(np.float32)
    meta = df[['stock_code', 'anchor_date', 'anchor_ts', 'split', 'kit_source', 'label_fwd_40bar_ret', 'label_dir']].copy()
    meta['has_seq'] = has
    meta['row_idx'] = np.arange(n)
    meta.to_csv(WORK / 'meta.csv', index=False)
    np.savez_compressed(WORK / 'sequences.npz', seq=seqs, tab=tab, y=ys, has=has, row_idx=np.arange(n), tab_cols=np.array(tab_cols), seq_mean=seq_mean, seq_std=seq_std)
    return {'df': df, 'seq': seqs, 'tab': tab, 'y': ys, 'has': has, 'meta': meta, 'tab_cols': tab_cols}


def get_inputs(seq):
    x = seq.clone(); x[:, -N_MASK:, :] = 0.0
    mask = torch.zeros((seq.size(0), seq.size(1), 1), device=seq.device); mask[:, -N_MASK:, :] = 1.0
    return x, mask


def reconstruct(model, seq, tab, y, idx, device, batch=256):
    model.eval(); sse = np.zeros(SEQ_DIM); n = 0
    with torch.no_grad():
        for start in range(0, len(idx), batch):
            j = idx[start:start + batch]
            z, pred = model(seq[j].to(device), tab[j].to(device))
            tgt = y[j]
            diff = (pred.cpu() - tgt).numpy().astype(np.float64)
            sse += (diff ** 2).sum(axis=(0, 1)); n += diff.shape[0] * diff.shape[1]
    mse = sse / max(n, 1)
    return {'mse': float(mse.mean()), 'r2': float(1.0 - mse.mean()), 'mse_per_dim': [float(v) for v in mse]}


def encode_z(model, seq, tab, idx, device, batch=512):
    model.eval(); out = []
    with torch.no_grad():
        for start in range(0, len(idx), batch):
            j = idx[start:start + batch]
            z, _ = model(seq[j].to(device), tab[j].to(device))
            out.append(z.cpu().numpy())
    return np.concatenate(out, 0) if out else np.zeros((0, 64), np.float32)


def train_model(name, use_tab, seq, tab, y, tr_idx, va_idx, device, epochs, batch, tab_dim, seed):
    torch.manual_seed(seed); np.random.seed(seed)
    model = N0(tab_dim, use_tab=use_tab).to(device)
    ds_tr = SeqDataset(seq, tab, y, tr_idx); ds_va = SeqDataset(seq, tab, y, va_idx)
    tr_loader = DataLoader(ds_tr, batch_size=batch, shuffle=True, num_workers=0)
    va_loader = DataLoader(ds_va, batch_size=batch, shuffle=False, num_workers=0)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    lossfn = nn.MSELoss(); best = 1e9; t0 = time.time()
    for ep in range(1, epochs + 1):
        model.train(); tot = 0.0; nb = 0
        for s, t, yy in tr_loader:
            s, t, yy = s.to(device), t.to(device), yy.to(device)
            z, pred = model(s, t)
            loss = lossfn(pred, yy)
            opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
            tot += float(loss); nb += 1
        sched.step(); model.eval(); vtot = 0.0; vnb = 0
        with torch.no_grad():
            for s, t, yy in va_loader:
                s, t, yy = s.to(device), t.to(device), yy.to(device)
                _, pred = model(s, t); vtot += float(lossfn(pred, yy)); vnb += 1
        vl = vtot / max(vnb, 1)
        print(json.dumps({'model': name, 'epoch': ep, 'train_mse': round(tot / max(nb, 1), 5), 'valid_mse': round(vl, 5), 'sec': round(time.time() - t0, 1)}), flush=True)
        if vl < best:
            best = vl; torch.save({'state_dict': model.state_dict(), 'tab_dim': tab_dim, 'use_tab': use_tab, 'epoch': ep, 'valid_mse': vl}, WORK / f'{name}.pt')
    return {'valid_mse': best, 'epochs': epochs, 'seconds': round(time.time() - t0, 1)}


def probe(z, meta, name, alpha_grid=(0.01, 0.1, 1.0, 10.0, 100.0, 1000.0)):
    # actual K16 rows only; train/valid/test chronological split.
    keep = (meta['kit_source'] == 'actual')
    if 'has_seq' in meta.columns:
        keep &= meta['has_seq'].astype(bool)
    a = meta[keep].copy()
    a['z_idx'] = np.arange(len(meta))[keep.to_numpy()]
    tr = a[a['split'] == 'train']; va = a[a['split'] == 'valid']; te = a[a['split'] == 'test']
    Xtr = z[tr['z_idx'].to_numpy()]; Xva = z[va['z_idx'].to_numpy()]; Xte = z[te['z_idx'].to_numpy()]
    sc = StandardScaler().fit(Xtr)
    Xtr = sc.transform(Xtr); Xva = sc.transform(Xva); Xte = sc.transform(Xte)
    best = None
    for alpha in alpha_grid:
        m = Ridge(alpha=alpha).fit(Xtr, tr['label_fwd_40bar_ret'].to_numpy(float))
        pv = m.predict(Xva); pt = m.predict(Xte)
        def met(y, p, dates):
            ics = []
            dd = pd.DataFrame({'p': p, 'y': y, 'date': dates.to_numpy()})
            for _, g in dd.groupby('date'):
                if g['p'].nunique() > 1 and g['y'].nunique() > 1:
                    c = spearmanr(g['p'], g['y']).statistic
                    if np.isfinite(c): ics.append(float(c))
            return {'n': len(dd), 'n_dates': int(dd['date'].nunique()),
                    'rank_ic_mean': round(float(np.mean(ics)), 4) if ics else None,
                    'rank_ic_ir': round(float(np.mean(ics) / (np.std(ics, ddof=1) + 1e-12)), 4) if len(ics) > 1 else None,
                    'auc': round(float(roc_auc_score(g_y, p)), 4) if (g_y := (dd['y'] > 0).astype(int)).nunique() > 1 else None,
                    'direction_accuracy': round(float(((p > 0) == (dd['y'] > 0)).mean()), 4)}
        mv = met(va['label_fwd_40bar_ret'].to_numpy(float), pv, va['anchor_date']); mt = met(te['label_fwd_40bar_ret'].to_numpy(float), pt, te['anchor_date'])
        if best is None or (mv['rank_ic_mean'] if mv['rank_ic_mean'] is not None else -9) > best['valid_rank']:
            best = {'alpha': alpha, 'valid': mv, 'test': mt, 'valid_rank': mv['rank_ic_mean']}
    return {'probe_alpha_selected_by_valid': best['alpha'], 'valid': best['valid'], 'test': best['test']}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--epochs', type=int, default=10)
    ap.add_argument('--batch', type=int, default=256)
    ap.add_argument('--seed', type=int, default=20261225)
    ap.add_argument('--rebuild', action='store_true')
    args = ap.parse_args()
    WORK.mkdir(parents=True, exist_ok=True)
    cfg = load_config(BASE / 'code/amis/stage5/config.yaml')
    torch.set_num_threads(8)
    device = torch.device('cpu')
    data = build_sequences(cfg) if (args.rebuild or not (WORK / 'sequences.npz').exists()) else None
    if data is None:
        z = np.load(WORK / 'sequences.npz', allow_pickle=True)
        seq, tab, y, has = z['seq'], z['tab'], z['y'], z['has']
        tab_cols = list(z['tab_cols']); meta = pd.read_csv(WORK / 'meta.csv', dtype={'stock_code': str})
    else:
        seq, tab, y, has, meta, tab_cols = data['seq'], data['tab'], data['y'], data['has'], data['meta'], data['tab_cols']
    tr_idx = np.where(has & (meta['split'].to_numpy() == 'train'))[0]
    va_idx = np.where(has & (meta['split'].to_numpy() == 'valid'))[0]
    te_idx = np.where(has)[0]
    print('model rows', len(tr_idx), len(va_idx), len(te_idx), 'tab', len(tab_cols), flush=True)
    results = {'design': {'N0-1': 'early-fusion encoder: GRU over 40 bars + 87 tabular features, z=64', 'N0-2': 'decoder receives z only; reconstructs 8 masked bars (ret, range, log volume)', 'window': WINDOW, 'mask': N_MASK, 'seq_dim': SEQ_DIM},
               'data': {'rows_with_seq': int(has.sum()), 'train': len(tr_idx), 'valid': len(va_idx), 'tab_features': len(tab_cols), 'labels_used_in_N0': False},
               'reconstruction': {}, 'probes': {}, 'models': {}}
    checks = {}
    for name, use_tab in [('all', True), ('kline_only', False)]:
        print('TRAIN', name, use_tab, flush=True)
        info = train_model(name, use_tab, torch.tensor(seq), torch.tensor(tab), torch.tensor(y), tr_idx, va_idx, device, args.epochs, args.batch, len(tab_cols), args.seed)
        cinfo = torch.load(WORK / f'{name}.pt', map_location=device)
        model = N0(len(tab_cols), use_tab=use_tab).to(device)
        model.load_state_dict(cinfo['state_dict']); model.eval()
        checks[name] = {'train': reconstruct(model, torch.tensor(seq), torch.tensor(tab), torch.tensor(y), tr_idx, device),
                        'valid': reconstruct(model, torch.tensor(seq), torch.tensor(tab), torch.tensor(y), va_idx, device)}
        # test actual reconstruction, using only actual K16 test rows.
        actual = meta['kit_source'].to_numpy() == 'actual'
        test_actual = np.where(has & actual & (meta['split'].to_numpy() == 'test'))[0]
        checks[name]['test_actual'] = reconstruct(model, torch.tensor(seq), torch.tensor(tab), torch.tensor(y), test_actual, device)
        z = encode_z(model, torch.tensor(seq), torch.tensor(tab), np.where(has)[0], device)
        zfull = np.full((len(meta), z.shape[1]), np.nan, dtype=np.float32); zfull[np.where(has)[0]] = z
        np.savez_compressed(WORK / f'z_{name}.npz', z=zfull)
        results['models'][name] = info; results['reconstruction'][name] = checks[name]
        results['probes'][name] = probe(zfull, meta, name)
        print(json.dumps({'reconstruction': checks[name], 'probe': results['probes'][name]}, ensure_ascii=False), flush=True)
    # raw-feature Ridge probe on exactly the same actual rows
    results['probes']['raw_87_features'] = probe(np.nan_to_num(tab.astype(float), nan=0.0), meta, 'raw')
    results['acceptance'] = {'criterion': 'frozen N0-1 linear probe on actual K16 test: RankIC > 0 and AUC > 0.5; reconstruction should also beat mean baseline'}
    (WORK / 'results.json').write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
