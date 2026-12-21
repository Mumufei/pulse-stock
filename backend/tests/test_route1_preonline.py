from app.route1_preonline import apply_platt, make_report, route1_score


def test_route1_formula_shape():
    features = {
        "stock_code": "000063",
        "anchor_date": "2026-09-28",
        "kit_ret_mean": 0.01,
        "kit_realized_vol": 0.02,
        "kit_p_up": 0.6,
        "S_ext_model": 0.3,
        "I_ext_model": 0.5,
        "D_ext_model": 0.2,
        "model_event_EARNINGS": 0.7,
    }
    score = route1_score(features, train_vol_median=0.02)
    assert 0.0 <= score["p_fusion"] <= 1.0
    assert score["vol_gate"] == 1.0
    assert score["z_in"] > 0
    assert "P_fusion" in make_report(features, score)
    assert 0.0 <= apply_platt(score["p_fusion"], -0.02, 0.27) <= 1.0
