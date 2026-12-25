# -*- coding: utf-8 -*-
"""M5-minimal 6+6 M1-style team swarm (rule-based; features only).

Base: KiT K16 kit_ret_mean.
News team: 6 M1 SENTIMENT role cards, news features only, equal-team aggregate.
R team: 6 M1 VALUE_EVENT role cards, R event features only, equal-team aggregate.
Research: one fixed combination of Base + news team + R team.
Judge: valid-RankIC reputation weighting of Base/news/R/research; test locked.
No gradient training; no raw text; no future labels in role inputs.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from stage5.data import load_config, load_panel
from stage5.swarm import build_role_cards, cross_sectional_z

BASE = Path('/cold_disk/gaolinfei/pulse-stock')
WORK = BASE / 'data/stage5/m5_minimal'
NEWS_ALLOW = {'S_ext_model', 'I_ext_model', 'D_ext_model', 'bull_ratio_model', 'text_n_model', 'text_model_coverage',
              'S_ext_rule', 'I_ext_rule', 'D_ext_rule', 'bull_ratio_rule', 'text_n_used', 'text_n_window', 'text_weight_sum'}
R_ALLOW = {'rule_event_EARNINGS', 'rule_event_ORDER_CONTRACT', 'rule_event_CAPEX_CAPACITY', 'rule_event_FINANCING',
           'rule_event_SHAREHOLDER', 'rule_event_DIVIDEND_BUYBACK', 'rule_event_REGULATION_RISK',
           'rule_event_POLICY_INDUSTRY', 'rule_event_RESEARCH_RATING', 'rule_event_OTHER'}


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
    cfg = load_config(BASE / 'code/amis/stage5/config.yaml')
    panel = load_panel(cfg)
    cards = build_role_cards()
    news_cards = [c for c in cards if c['archetype'] == 'SENTIMENT']  # exactly 6 (3 timescales × 2 risk)
    r_cards = [c for c in cards if c['archetype'] == 'VALUE_EVENT']    # exactly 6
    # Modality-only feature weights; normalize L1 so team score scales are comparable.
    def filter_weights(card, allow):
        w = {k: v for k, v in card['score_weights'].items() if k in allow}
        s = sum(abs(v) for v in w.values())
        return {k: v / s for k, v in w.items()} if s > 0 else {}
    news_cards = [dict(c, score_weights=filter_weights(c, NEWS_ALLOW)) for c in news_cards]
    r_cards = [dict(c, score_weights=filter_weights(c, R_ALLOW)) for c in r_cards]
    all_features = sorted({f for c in news_cards + r_cards for f in c['score_weights']})
    z = cross_sectional_z(panel, all_features)
    base_z = cross_sectional_z(panel, ['kit_ret_mean'])['kit_ret_mean'].to_numpy(float)
    n = len(panel)

    def team_scores(team_cards, active_col=None):
        scores = np.zeros((len(team_cards), n), dtype=float)
        for i, c in enumerate(team_cards):
            names = list(c['score_weights'].keys())
            w = np.array([c['score_weights'][x] for x in names], dtype=float)
            s = np.clip((z[names].to_numpy(float) * w[None, :]).sum(axis=1), -1, 1)
            scores[i] = s
        if active_col is not None:
            active = pd.to_numeric(panel[active_col], errors='coerce').fillna(0).to_numpy() > 0
            mean = scores[:, active].mean(axis=0) if active.any() else np.zeros(active.sum())
            out = np.zeros(n); out[active] = mean
            return out
        return scores.mean(axis=0)
    news_team = team_scores(news_cards, active_col='text_n_model') if (pd.to_numeric(panel['text_n_model'], errors='coerce').fillna(0) > 0).any() else team_scores(news_cards)
    r_team = team_scores(r_cards)
    # M1-style fixed research: equal weight of Base, news team, R team.
    research = (base_z + news_team + r_team) / 3.0
    panel = panel.copy()
    for col, val in [('base_z', base_z), ('news_team', news_team), ('r_team', r_team), ('research_score', research)]:
        panel[col] = val
    # Judge: valid-RankIC reputation weights; no test labels.
    va = panel[panel['split'] == 'valid']
    cand = {'base': 'base_z', 'news_team': 'news_team', 'r_team': 'r_team', 'research': 'research_score'}
    vics = {k: (rank_ic(va['label_fwd_40bar_ret'].to_numpy(float), va[v].to_numpy(float), va['anchor_date'].to_numpy()) or 0.0) for k, v in cand.items()}
    pos = {k: max(0.0, v) for k, v in vics.items()}
    if sum(pos.values()) <= 1e-12:
        weights = {k: 0.25 for k in cand}
    else:
        weights = {k: pos[k] / sum(pos.values()) for k in pos}
    panel['judge_score'] = sum(weights[k] * panel[cand[k]].to_numpy(float) for k in cand)
    # Evaluation.
    test = panel[panel['split'] == 'test'].copy()
    actual = test[test['kit_source'] == 'actual'].copy()
    scores = {'base': 'base_z', 'news_team': 'news_team', 'r_team': 'r_team', 'research': 'research_score', 'judge_final': 'judge_score'}
    res = {'design': {'base': 'KiT K16 kit_ret_mean (cross-sectional z)', 'news_team': '6 M1 SENTIMENT role cards, news features only, equal team average', 'r_team': '6 M1 VALUE_EVENT role cards, R events only, equal team average', 'research': 'one fixed equal average: (Base + news team + R team)/3', 'judge': 'valid-RankIC reputation-weighted average of Base/news/R/research; no test labels', 'training': 'none; M1-style fixed rules / valid reputation; no gradient', 'raw_data': 'not used; features only'},
           'features': {'news': sorted({k for c in news_cards for k in c['score_weights']}), 'r': sorted({k for c in r_cards for k in c['score_weights']})},
           'valid_rank_ic': vics, 'judge_weights': weights, 'metrics': {}}
    for name, sub in [('full_test', test), ('actual_k16', actual)]:
        res['metrics'][name] = {k: metrics(sub, col) for k, col in scores.items()}
        # M1 equal baseline (mu_swarm) and M4 zero-shot reference.
        agg = pd.read_parquet(BASE / 'data/stage5/aggregate.parquet')
        mm = sub[['stock_code', 'anchor_date']].merge(agg[['stock_code', 'anchor_date', 'mu_swarm']], on=['stock_code', 'anchor_date'], how='left')
        res['metrics'][name]['M1_equal_swarm'] = metrics(sub.assign(m1_score=mm['mu_swarm'].to_numpy()), 'm1_score')
    panel[['stock_code', 'anchor_date', 'split', 'kit_source', 'label_fwd_40bar_ret', 'label_dir', 'base_z', 'news_team', 'r_team', 'research_score', 'judge_score']].to_csv(WORK / 'm5_scores.csv', index=False)
    (WORK / 'm5_results.json').write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
