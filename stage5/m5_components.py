# -*- coding: utf-8 -*-
"""Extra components for the M5 ablation: M1 vote aggregation on only the 6 news or 6 R roles."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from stage5.data import load_config, load_panel
from stage5.swarm import build_role_cards
from stage5.m5_ablation import m1_aggregate, metrics

BASE = Path('/cold_disk/gaolinfei/pulse-stock')
WORK = BASE / 'data/stage5/m5_ablation'


def main():
    cfg = load_config(BASE / 'code/amis/stage5/config.yaml')
    panel = load_panel(cfg)
    cards = build_role_cards()
    news6 = [c for c in cards if c['archetype'] == 'SENTIMENT']
    r6 = [c for c in cards if c['archetype'] == 'VALUE_EVENT']
    a_news = m1_aggregate(panel, news6, cfg).rename(columns={'mu_swarm': 'm1_news6'})
    a_r = m1_aggregate(panel, r6, cfg).rename(columns={'mu_swarm': 'm1_r6'})
    p = panel.merge(a_news, on=['stock_code', 'anchor_date'], how='left').merge(a_r, on=['stock_code', 'anchor_date'], how='left')
    test = p[p['split'] == 'test']; actual = test[test['kit_source'] == 'actual']
    res = {}
    for name, sub in [('full_test', test), ('actual_k16', actual)]:
        res[name] = {k: metrics(sub, k) for k in ('m1_news6', 'm1_r6')}
    (WORK / 'm5_component_results.json').write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
