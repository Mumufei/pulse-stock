# -*- coding: utf-8 -*-
"""Evaluate M2 feature-first QLoRA predictions and run the same top30 backtest."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from stage5.backtest import run_backtest
from stage5.data import load_config, load_panel, paths
from stage5.m2_train import metrics_from_probs
from stage5.swarm import signal_metrics


def main():
    base = Path('/cold_disk/gaolinfei/pulse-stock')
    out = base / 'data/stage5/m2'
    cfg = load_config(base / 'code/amis/stage5/config.yaml')
    panel = load_panel(cfg)
    test = pd.read_parquet(out / 'm2_test_predictions.parquet')
    valid = pd.read_parquet(out / 'm2_valid_predictions.parquet')
    # M2 metrics on full test (and actual-K16 subset)
    outj = {'m2': {}, 'm1': {}, 'm0_formula': {}}
    outj['m2']['valid'] = metrics_from_probs(valid['label_dir'], valid['p_up'], valid['anchor_date'], valid['label_fwd_40bar_ret'])
    outj['m2']['test'] = metrics_from_probs(test['label_dir'], test['p_up'], test['anchor_date'], test['label_fwd_40bar_ret'])
    test_k = test.merge(panel[['stock_code', 'anchor_date', 'kit_source']].drop_duplicates(), on=['stock_code', 'anchor_date'], how='left')
    for src in ('actual', 'proxy'):
        g = test_k[test_k['kit_source'] == src]
        outj['m2'][f'test_{src}'] = metrics_from_probs(g['label_dir'], g['p_up'], g['anchor_date'], g['label_fwd_40bar_ret']) if len(g) else {'n': 0}
    # M0 P_fusion on the full test (same formula / auto Kit inputs) and the actual subset.
    outj['m0_formula']['test'] = metrics_from_probs(test['label_dir'], test['m0_p_fusion'], test['anchor_date'], test['label_fwd_40bar_ret'])
    m0_table = test.assign(mu_swarm=test['m0_p_fusion'])
    # M1 stored aggregate, restricted to the same test and same actual-K16 subset.
    agg = pd.read_parquet(base / 'data/stage5/aggregate.parquet')
    m1 = agg.merge(test[['stock_code', 'anchor_date']], on=['stock_code', 'anchor_date'], how='inner')
    outj['m1']['test'] = signal_metrics(m1, 'mu_swarm') if len(m1) else {'n': 0}
    for src in ('actual', 'proxy'):
        g = m1.merge(panel[['stock_code', 'anchor_date', 'kit_source']].drop_duplicates(), on=['stock_code', 'anchor_date'], how='left')
        g = g[g['kit_source'] == src]
        outj['m1'][f'test_{src}'] = signal_metrics(g, 'mu_swarm') if len(g) else {'n': 0}
    # M2 backtest: same top30 / 5-day / 13:30 / fee engine, selecting by p_up.
    agg_m2 = test[['stock_code', 'anchor_date']].copy()
    agg_m2['mu_swarm'] = test['p_up'].to_numpy(float)
    agg_m2['action'] = 'BUY'; agg_m2['target_weight'] = 1.0
    mm, eq, trades, bench = run_backtest(agg_m2, panel, cfg, paths(cfg)['raw_market'])
    eq.to_csv(out / 'm2_backtest_equity.csv', index=False)
    trades.to_csv(out / 'm2_trades.csv', index=False)
    outj['m2']['backtest'] = mm
    (out / 'm2_metrics.json').write_text(json.dumps(outj, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(outj, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    main()
