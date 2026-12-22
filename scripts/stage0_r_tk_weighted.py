# -*- coding: utf-8 -*-
"""Weighted fusion R + (T+K formula) on 300 stocks / K16.

(T+K) is the course formula P_fusion (text T model S/I/D + KiT K16 stats).
R is the R-only-A 18-dim Ridge branch (rule text + rule event composition).
For a weight w in {0.00,0.05,...,1.00}: score = w*rank(R) + (1-w)*rank(T+K P_fusion).
Ranks are per anchor date. We select only on valid; test/rolling are report-only.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

BASE = Path("/cold_disk/gaolinfei/pulse-stock")
DM = BASE / "data/stage0_full/dataset_model"
sys.path.insert(0, str(BASE / "code/amis/scripts"))
from stage0_baseline_metrics import evaluate_scores, prepare_features  # noqa: E402

EVENT_TYPES = ["EARNINGS", "ORDER_CONTRACT", "CAPEX_CAPACITY", "FINANCING", "SHAREHOLDER",
               "DIVIDEND_BUYBACK", "REGULATION_RISK", "POLICY_INDUSTRY", "RESEARCH_RATING", "OTHER"]


def load():
    d = pd.read_csv(DM / "stage0_samples.csv", dtype={"stock_code": str})
    k = pd.read_csv(DM / "kit_stats_k16q25_300.csv", dtype={"stock_code": str})
    e = pd.read_csv(DM / "text_event_features_300.csv", dtype={"stock_code": str})
    for x in (d, k, e):
        x["anchor_date"] = x["anchor_date"].astype(str)
    k = k.drop(columns=["split"])
    f = d.merge(k, on=["stock_code", "anchor_date"], how="inner", validate="one_to_one")
    f = f.merge(e, on=["stock_code", "anchor_date"], how="left", validate="one_to_one")
    return f


def alpha_select(tr, va, cols):
    xt = prepare_features(tr, cols)[0]; xv = prepare_features(va, cols)[0]
    med = xt.median(numeric_only=True).fillna(0.0); xt = xt.fillna(med); xv = xv.fillna(med)
    mu = xt.mean(); sd = xt.std(axis=0); sd[sd == 0] = 1.0
    xt = (xt - mu) / sd; xv = (xv - mu) / sd
    y = tr["label_fwd_40bar_ret"]
    best = None
    for a in (0.01, 0.1, 1.0, 10.0, 100.0):
        m = Ridge(alpha=a).fit(xt, y)
        met = evaluate_scores(va.assign(_pred=m.predict(xv)), "_pred")
        key = met.get("rank_ic_mean") or -9
        if best is None or key > best[0]: best = (key, a)
    return best[1]


def r_pred(tr, te, cols, alpha):
    xt = prepare_features(tr, cols)[0]; xe = prepare_features(te, cols)[0]
    med = xt.median(numeric_only=True).fillna(0.0); xt = xt.fillna(med); xe = xe.fillna(med)
    mu = xt.mean(); sd = xt.std(axis=0); sd[sd == 0] = 1.0
    xt = (xt - mu) / sd; xe = (xe - mu) / sd
    m = Ridge(alpha=alpha).fit(xt, tr["label_fwd_40bar_ret"])
    return m.predict(xe)


def formula_p(te, med):
    ret = te["kit_ret_mean"].to_numpy(float); rv = te["kit_realized_vol"].to_numpy(float); pup = te["kit_p_up"].to_numpy(float)
    s = te["S_ext_model"].fillna(0).to_numpy(float); i = te["I_ext_model"].fillna(0).to_numpy(float); d = te["D_ext_model"].fillna(0).to_numpy(float)
    z_in = 1.5 * ret / (rv * np.sqrt(40.0) + 1e-9) + 2.0 * (pup - 0.5)
    z_ext = 0.8 * s * i / (1.0 + d)
    gate = 1.0 / (1.0 + np.maximum(0.0, rv / (med + 1e-12) - 1.0))
    z = gate * (z_in + z_ext)
    p = 1.0 / (1.0 + np.exp(-np.clip(z, -8, 8)))
    return p, z_in, z_ext, gate


def rank(df, pred):
    return df.assign(_r=pred).groupby("anchor_date")["_r"].rank(pct=True).to_numpy()


def ev(df, pred):
    m = evaluate_scores(df.assign(_pred=pred), "_pred")
    return {k: m.get(k) for k in ("n", "n_dates", "rank_ic_mean", "rank_ic_ir", "rank_ic_positive_ratio", "pooled_rank_ic", "direction_accuracy", "auc")}


def rcols():
    base = ["S_ext_rule", "I_ext_rule", "D_ext_rule", "text_n_used", "text_n_window", "bull_ratio_rule", "text_weight_sum"]
    return base + [f"rule_event_{x}" for x in EVENT_TYPES] + ["rule_event_entropy"]


def main():
    f = load()
    tr = f[f["split"] == "train"].copy(); va = f[f["split"] == "valid"].copy(); te = f[f["split"] == "test"].copy()
    rcols_ = rcols()
    alpha = alpha_select(tr, va, rcols_)
    rp = r_pred(tr, te, rcols_, alpha)
    rpv = r_pred(tr, va, rcols_, alpha)
    med = float(tr["kit_realized_vol"].median())
    pp, zin_t, zext_t, gate_t = formula_p(te, med)
    ppv, _, _, _ = formula_p(va, med)
    rk_r_t = rank(te, rp); rk_p_t = rank(te, pp)
    rk_r_v = rank(va, rpv); rk_p_v = rank(va, ppv)
    # rolling: same folds / fixed R alpha; formula median from fold train
    dates = sorted(f["anchor_date"].unique())
    rolls = []
    for start in range(12, len(dates), 3):
        trd = dates[:start - 1]; ted = dates[start:start + 3]
        trr = f[f["anchor_date"].isin(trd)]; tee = f[f["anchor_date"].isin(ted)]
        rpr = r_pred(trr, tee, rcols_, alpha)
        ppr, _, _, _ = formula_p(tee, float(trr["kit_realized_vol"].median()))
        d = tee.copy(); d["r_rank"] = rank(tee, rpr); d["tk_rank"] = rank(tee, ppr); rolls.append(d)
    rdf = pd.concat(rolls, ignore_index=True)
    ws = [round(i * 0.05, 2) for i in range(21)]
    rows = []
    for w in ws:
        # w is weight of R; 1-w weight of T+K
        valid_score = w * rk_r_v + (1 - w) * rk_p_v
        test_score = w * rk_r_t + (1 - w) * rk_p_t
        roll_score = w * rdf["r_rank"].to_numpy(float) + (1 - w) * rdf["tk_rank"].to_numpy(float)
        rows.append({"w_R": w, "w_TK": round(1 - w, 2), "valid": ev(va, valid_score), "test": ev(te, test_score), "rolling": ev(rdf, roll_score)})
    best_valid = max(rows, key=lambda r: (r["valid"].get("rank_ic_mean") or -9))
    best_test = max(rows, key=lambda r: (r["test"].get("rank_ic_mean") or -9))
    out = {"alpha_R": alpha, "R_columns": rcols_, "weights": ws,
           "single_R_test": ev(te, rp), "single_TK_test": ev(te, pp), "rows": rows,
           "best_by_valid": best_valid["w_R"], "best_by_test": best_test["w_R"]}
    p = DM / "r_tk_weighted_grid.json"
    p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"alpha": alpha, "best_valid_w": best_valid["w_R"],
                      "best_valid": {"valid": best_valid["valid"]["rank_ic_mean"], "test": best_valid["test"]["rank_ic_mean"], "rolling": best_valid["rolling"]["rank_ic_mean"]},
                      "best_test_w": best_test["w_R"],
                      "best_test": {"valid": best_test["valid"]["rank_ic_mean"], "test": best_test["test"]["rank_ic_mean"], "rolling": best_test["rolling"]["rank_ic_mean"]}},
                     ensure_ascii=False, indent=2))
    for w in (0.0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0):
        r = next(x for x in rows if abs(x["w_R"] - w) < 1e-9)
        print("W", w, "valid", round(r["valid"]["rank_ic_mean"], 4), "test", round(r["test"]["rank_ic_mean"], 4), "roll", round(r["rolling"]["rank_ic_mean"], 4))


if __name__ == "__main__":
    main()
