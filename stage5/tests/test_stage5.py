# -*- coding: utf-8 -*-
import numpy as np
import pandas as pd
import pytest

from stage5.backtest import (can_fill, limit_prices, resolve_weight, t_plus_one_allowed,
                             trade_return_net)
from stage5.data import assert_no_label_features
from stage5.diagnose import diagnostic_report
from stage5.swarm import aggregate_votes, cross_sectional_z


def test_label_columns_are_rejected():
    assert_no_label_features(["m30_ret_5bar", "S_ext_model"])
    with pytest.raises(AssertionError):
        assert_no_label_features(["label_fwd_40bar_ret"])


def test_cross_sectional_z_is_bounded_and_missing_zero():
    df = pd.DataFrame({"anchor_date": ["2026-01-05"] * 25 + ["2026-01-06"] * 5,
                       "x": list(range(25)) + [None] * 5})
    z = cross_sectional_z(df, ["x"])
    assert z["x"].min() >= -1 and z["x"].max() <= 1
    assert z.loc[df.index[-1], "x"] == 0.0
    # a date with fewer than 20 names becomes zero
    df2 = df.iloc[:18].copy()
    z2 = cross_sectional_z(df2, ["x"])
    assert (z2["x"] == 0).all()


def test_t_plus_one_blocks_same_day_sale():
    assert not t_plus_one_allowed("2026-10-12", "2026-10-12")
    assert t_plus_one_allowed("2026-10-12", "2026-10-13")


def test_limit_up_buy_and_limit_down_sell_are_blocked():
    up, dn = limit_prices(10.0, 10.0)
    assert up == 11.0 and dn == 9.0
    assert not can_fill(11.0, 10.0, 10.0, "BUY")
    assert can_fill(10.99, 10.0, 10.0, "BUY")
    assert not can_fill(9.0, 10.0, 10.0, "SELL")
    assert can_fill(9.01, 10.0, 10.0, "SELL")


def test_fee_directions():
    # zero fees => net == gross
    g, n = trade_return_net(100.0, 110.0, 0.0, 0.0, 0.0, 0.0)
    assert g == pytest.approx(0.1) and n == pytest.approx(0.1)
    # one-way commission and stamp duty; slippage is applied both sides
    g, n = trade_return_net(100.0, 110.0, 0.001, 0.0001, 0.001, 0.0001)
    expected = (1 - 0.001 - 0.0001) * (110 * 0.9999) / (100 * 1.0001) * (1 - 0.001 - 0.0001 - 0.001) - 1
    assert n == pytest.approx(expected)
    assert n < g


def test_hold_is_not_empty_position():
    assert resolve_weight("HOLD", None, 0.25) == 0.25
    assert resolve_weight("SELL", None, 0.25) == 0.0
    assert resolve_weight("BUY", 0.30, 0.25) == 0.30


def _synthetic_vote_panel():
    base = dict(stock_code="600519", anchor_ts="2026-10-12T11:30:00+08:00",
                anchor_date="2026-10-12", split="valid")
    votes = []
    for i, (action, conf, target) in enumerate([(1, 0.9, 0.30), (1, 0.8, 0.28),
                                                (1, 0.7, 0.25), (0, 0.6, np.nan), (-1, 0.5, 0.0)]):
        votes.append({**base, "agent_id": f"A{i}", "timescale": "30M", "risk": "LOW",
                      "score": [.8, .7, .6, .1, -.5][i], "action": action,
                      "confidence": conf, "target_pos": target, "stop_loss_pct": -0.02,
                      "horizon_bars": 40, "primary_driver": "x", "driver_z": 0.3,
                      "snapshot_id": "600519_2026-10-12T11:30:00+08:00", "active": True,
                      "feature_source": "proxy"})
    votes = pd.DataFrame(votes)
    panel = pd.DataFrame([{**base, "kit_realized_vol": 0.02, "d_sigma_vol_20d": 0.02,
                           "kit_source": "proxy", "rule_event_REGULATION_RISK": 0.0,
                           "rule_event_SHAREHOLDER": 0.0}])
    return votes, panel


def test_aggregate_mu_entropy_and_hold_gate():
    votes, panel = _synthetic_vote_panel()
    agg = aggregate_votes(votes, panel, None, {"theta_entry": .2, "theta_conflict": .6,
                                                "theta_entropy": .8, "alpha": .5, "beta": .5,
                                                "take_profit_pct": .06, "max_position": 1.0,
                                                "theta_regulation": .25, "theta_shareholder": .25,
                                                "bootstrap_B": 5}, seed=20261225, min_active_roles=5)
    assert len(agg) == 1
    r = agg.iloc[0]
    assert r["n_active"] == 5 and r["n_buy"] == 3
    assert r["p_buy"] == pytest.approx((0.9 + 0.8 + 0.7) / 3.5)
    assert 0 <= r["h_norm"] <= 1 and 0 <= r["polar"] <= 1
    assert r["mu_swarm"] == pytest.approx(r["p_buy"] - r["p_sell"])
    assert r["target_weight"] >= 0
    # An all-HOLD snapshot must not crash and is a hold ticket.
    hv = votes.copy(); hv["action"] = 0; hv["target_pos"] = np.nan
    h = aggregate_votes(hv, panel, None, {"theta_entry": .2, "theta_conflict": .6, "theta_entropy": .8,
                                          "alpha": .5, "beta": .5, "take_profit_pct": .06,
                                          "max_position": 1.0, "theta_regulation": .25, "theta_shareholder": .25,
                                          "bootstrap_B": 5}, seed=20261225, min_active_roles=5)
    assert h.iloc[0]["action"] == "HOLD"
    assert pd.isna(h.iloc[0]["target_weight"])


def test_short_diagnostic_report_restates_ticket():
    row = {"stock_code": "600519", "anchor_ts": "2026-12-11T11:30:00+08:00",
           "action": "HOLD", "gate_reason": "HIGH_ENTROPY", "n_active": 36,
           "n_buy": 13, "n_hold": 19, "n_sell": 4, "mu_swarm": 0.367,
           "h_norm": 0.902, "polar": 0.308, "p_max": 0.171,
           "target_weight": float("nan"),
           "top_drivers": '[{"feature":"kit_ret_mean","direction":"positive"}]',
           "kit_source": "proxy"}
    text = diagnostic_report(row, "贵州茅台")
    assert "HOLD" in text and "HIGH_ENTROPY" in text and "贵州茅台" in text
    assert "kit_ret_mean" in text and "36" in text
