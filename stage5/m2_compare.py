# -*- coding: utf-8 -*-
"""Compare M2 (feature-first Qwen LoRA) with M0 formula and M1 on the same actual-K16 test rows."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from stage5.m2_train import metrics_from_probs
from stage5.swarm import signal_metrics

BASE = Path('/cold_disk/gaolinfei/pulse-stock')


def main():
    out = BASE / 'data/stage5/m2'
    test = pd.read_parquet(out / 'm2_test_actual_predictions.parquet')
    valid = pd.read_parquet(out / 'm2_valid_predictions.parquet')
    res = {
        'm2': {
            'valid_sample': metrics_from_probs(valid['label_dir'], valid['p_up'], valid['anchor_date'], valid['label_fwd_40bar_ret']),
            'test_actual': metrics_from_probs(test['label_dir'], test['p_up'], test['anchor_date'], test['label_fwd_40bar_ret']),
        },
        'm0_formula': metrics_from_probs(test['label_dir'], test['m0_p_fusion'], test['anchor_date'], test['label_fwd_40bar_ret']),
    }
    agg = pd.read_parquet(BASE / 'data/stage5/aggregate.parquet')
    m1 = agg.merge(test[['stock_code', 'anchor_date', 'label_fwd_40bar_ret', 'label_dir']],
                   on=['stock_code', 'anchor_date'], how='inner')
    res['m1'] = signal_metrics(m1, 'mu_swarm')
    (out / 'm2_compare.json').write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
