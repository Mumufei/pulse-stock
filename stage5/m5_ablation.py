# -*- coding: utf-8 -*-
"""M5 ablation: isolate modality filtering vs role subset vs team aggregation.

M1-full   : 36 M1 roles, all features, M1-style votes.
M1-12     : only SENTIMENT + VALUE_EVENT (12 roles), all features, M1-style votes.
M1-moda   : M1 roles restricted to news/R features (non-empty roles only), M1-style votes.
M5-team-full : 6 news + 6 R team, full M1 feature weights, equal team aggregation.
M5-team-moda : current M5 6+6 with news/R-only/L1-normalized weights (reference).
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
from stage5.swarm import build_role_cards, build_votes, aggregate_votes, cross_sectional_z

BASE = Path('/cold_disk/gaolinfei/pulse-stock')
WORK = BASE / 'data/stage5/m5_ablation'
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
    return {'n': int(len(df)), 'n_dates': int(df['anchor_date'].nunique()),
            'rank_ic_mean': round(float(rank_ic(y, p, dates)), 4) if rank_ic(y, p, dates) is not None else None,
            'auc': round(float(roc_auc_score((y > 0).astype(int), p)), 4) if len(np.unique(y > 0)) > 1 else None,
            'direction_accuracy': round(float(((p > 0) == (y > 0)).mean()), 4)}


def filter_card(card, allow, normalize=False):
    w = {k: v for k, v in card['score_weights'].items() if k in allow}
    if normalize:
        s = sum(abs(v) for v in w.values())
        if s > 0: w = {k: v / s for k, v in w.items()}
    return dict(card, score_weights=w)


def m1_aggregate(panel, cards, cfg):
    votes = build_votes(panel, cards)
    rw = {c['agent_id']: 1.0 for c in cards}
    agg = aggregate_votes(votes, panel, rw, cfg['aggregation'], seed=20261225, min_active_roles=5)
    return agg[['stock_code', 'anchor_date', 'mu_swarm']]


def team_scores(panel, cards, active_col=None, normalize=True):
    z = cross_sectional_z(panel, sorted({f for c in cards for f in c['score_weights']}))
    n = len(panel); scores = np.zeros((len(cards), n))
    for i, c in enumerate(cards):
        names = list(c['score_weights'].keys()); w = np.array([c['score_weights'][x] for x in names], dtype=float)
        scores[i] = np.clip((z[names].to_numpy(float) * w[None, :]).sum(axis=1), -1, 1)
    if active_col:
        active = pd.to_numeric(panel[active_col], errors='coerce').fillna(0).to_numpy() > 0
        out = np.zeros(n); out[active] = scores[:, active].mean(axis=0); return out
    return scores.mean(axis=0)


def main():
    WORK.mkdir(parents=True, exist_ok=True)
    cfg = load_config(BASE / 'code/amis/stage5/config.yaml')
    panel = load_panel(cfg)
    cards = build_role_cards()
    cards12 = [c for c in cards if c['archetype'] in ('SENTIMENT', 'VALUE_EVENT')]
    # Filtered M1 roles: non-empty feature roles only.
    cards_a = [filter_card(c, NEWS_ALLOW | R_ALLOW, normalize=True) for c in cards]
    cards_a = [c for c in cards_a if c['score_weights']]
    cards_n = [c for c in cards if c['archetype'] == 'SENTIMENT']
    cards_r = [c for c in cards if c['archetype'] == 'VALUE_EVENT']
    cards_n_full = [filter_card(c, NEWS_ALLOW, normalize=False) for c in cards_n]
    cards_r_full = [filter_card(c, R_ALLOW, normalize=False) for c in cards_r]
    print(json.dumps({'cards': {'m1_full': len(cards), 'm1_12': len(cards12), 'm1_moda_nonempty': len(cards_a), 'news': len(cards_n), 'r': len(cards_r)}}), flush=True)
    # M1-style results.
    agg_full = pd.read_parquet(BASE / 'data/stage5/aggregate.parquet')[['stock_code', 'anchor_date', 'mu_swarm']].rename(columns={'mu_swarm': 'm1_full'})
    agg_12 = m1_aggregate(panel, cards12, cfg).rename(columns={'mu_swarm': 'm1_12'})
    agg_a = m1_aggregate(panel, cards_a, cfg).rename(columns={'mu_swarm': 'm1_moda'})
    z = cross_sectional_z(panel, ['kit_ret_mean'])['kit_ret_mean'].to_numpy(float)
    team_n = team_scores(panel, cards_n, active_col='text_n_model')
    team_r = team_scores(panel, cards_r)
    base_z = z
    research_full = (base_z + team_n + team_r) / 3.0
    panel = panel.copy()
    panel['base_z'] = base_z; panel['news_team_full'] = team_n; panel['r_team_full'] = team_r
    panel['research_full'] = research_full
    panel = panel.merge(agg_full, on=['stock_code', 'anchor_date'], how='left').merge(agg_12, on=['stock_code', 'anchor_date'], how='left').merge(agg_a, on=['stock_code', 'anchor_date'], how='left')
    # Judge for M5-team-full: valid IC weights over base/news/R/research.
    va = panel[panel['split'] == 'valid']
    cand = {'base': 'base_z', 'news_team': 'news_team_full', 'r_team': 'r_team_full', 'research': 'research_full'}
    vics = {k: (rank_ic(va['label_fwd_40bar_ret'].to_numpy(float), va[c].to_numpy(float), va['anchor_date'].to_numpy()) or 0.0) for k, c in cand.items()}
    pos = {k: max(0.0, v) for k, v in vics.items()}
    weights = {k: pos[k] / sum(pos.values()) for k in pos} if sum(pos.values()) > 1e-12 else {k: .25 for k in pos}
    panel['m5_full_judge'] = sum(weights[k] * panel[c].to_numpy(float) for k, c in cand.items())
    # Current M5 reference metrics from saved JSON.
    m5_ref = json.loads((BASE / 'data/stage5/m5_minimal/m5_results.json').read_text(encoding='utf-8'))
    # Evaluate.
    test = panel[panel['split'] == 'test'].copy()
    actual = test[test['kit_source'] == 'actual'].copy()
    scores = {'base': 'base_z', 'news_team_full': 'news_team_full', 'r_team_full': 'r_team_full',
              'research_full': 'research_full', 'm5_full_judge': 'm5_full_judge',
              'm1_full': 'm1_full', 'm1_12': 'm1_12', 'm1_moda': 'm1_moda'}
    results = {'design': {'m1_full': 'M1 36 roles, full features, M1 votes', 'm1_12': 'M1 SENTIMENT+VALUE_EVENT only (12 roles), full features, M1 votes',
                          'm1_moda': 'M1 roles restricted to news/R features; non-empty roles; M1 votes', 'm5_team_full': 'M5 6+6 team aggregation, full M1 feature weights; research equal average + judge valid IC',
                          'm5_team_moda': 'current M5 6+6, news/R-only L1-normalized weights (reference)'},
               'valid_rank_ic_full_team': vics, 'judge_weights_full_team': weights, 'm5_ref_metrics': m5_ref['metrics'], 'metrics': {}}
    for name, sub in [('full_test', test), ('actual_k16', actual)]:
        results['metrics'][name] = {k: metrics(sub, c) for k, c in scores.items()}
        # M5 modality reference from saved JSON
        results['metrics'][name]['m5_team_moda'] = m5_ref['metrics'][name]['judge_final']
    (WORK / 'm5_ablation_results.json').write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
