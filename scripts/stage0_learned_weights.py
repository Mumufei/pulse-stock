# -*- coding: utf-8 -*-
"""Conservative learned-weight experiment.

1) Market compression: group mean vs PCA1 within each of 7 domain groups;
   group weights are learned by Ridge on 7 group scores.
2) Final fusion: weights learned from valid ranks with nonnegative Ridge and
   shrinkage toward equal weights.
Test is never used for any fit/selection.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

BASE = Path("/cold_disk/gaolinfei/pulse-stock")
sys.path.insert(0, str(BASE / "code/amis/scripts"))
from stage0_baseline_metrics import evaluate_scores  # noqa: E402


def load_frame():
    frame = pd.read_csv(BASE / "data/stage0_full/dataset_model/stage0_samples.csv", dtype={"stock_code": str})
    stats = pd.read_csv(BASE / "data/stage0_full/dataset_model/kit_stats/kit_stats.csv", dtype={"stock_code": str})
    frame["anchor_date"] = frame["anchor_date"].astype(str)
    stats["anchor_date"] = stats["anchor_date"].astype(str)
    frame = frame.merge(stats[["stock_code", "anchor_date", "kit_ret_mean", "kit_ret_std", "kit_p_up",
                                "kit_q05", "kit_q50", "kit_q95", "kit_realized_vol", "kit_n_paths", "kit_steps"]],
                        on=["stock_code", "anchor_date"], how="inner", validate="one_to_one")
    return frame


def groups():
    return {
        "trend_30m": ["m30_ret_5bar", "m30_ret_20bar", "m30_ret_60bar", "m30_ma5_gap", "m30_ma20_gap",
                      "m30_ma60_gap", "m30_boll_pos", "m30_dif_norm", "m30_dea_norm", "m30_macd_norm"],
        "trend_daily": ["d_ret_1d", "d_ret_5d", "d_ret_20d", "d_ret_60d", "d_ma5_gap", "d_ma20_gap",
                        "d_ma60_gap", "d_boll_pos", "d_dif_norm", "d_dea_norm", "d_macd_norm"],
        "oscillator": ["m30_rsi6", "m30_rsi12", "m30_rsi24", "d_rsi6", "d_rsi12", "d_rsi24"],
        "volatility": ["m30_amplitude", "m30_vol_20bar", "intraday_day_range", "d_vol20_ann",
                       "d_max_dd_60d", "d_sigma_vol_20d"],
        "liquidity": ["m30_volume_ratio", "d_turnover_5d"],
        "intraday": ["m30_change_pct", "intraday_gap", "intraday_morning_ret"],
        "regime": ["z_in_proxy", "d_mu_ret_20d", "d_p_up_20d", "m30_up_ratio_20bar", "d_up_ratio_20d"],
    }


def blocks(frame):
    return {
        "R": ["S_ext_rule", "I_ext_rule", "D_ext_rule", "text_n_used", "text_n_window", "bull_ratio_rule", "text_weight_sum"],
        "T": ["S_ext_model", "I_ext_model", "D_ext_model", "text_n_model", "bull_ratio_model", "text_model_coverage"],
        "K": ["kit_ret_mean", "kit_ret_std", "kit_p_up", "kit_q05", "kit_q50", "kit_q95", "kit_realized_vol"],
        "M": [c for c in frame.columns if c.startswith(("m30_", "intraday_", "d_"))] + ["z_in_proxy"],
    }


def ridge_fit(train, valid, test, Xtr, Xva, Xte, alpha_grid=(0.01, 0.1, 1.0, 10.0, 100.0)):
    sc = StandardScaler().fit(Xtr)
    Xtr = sc.transform(Xtr); Xva = sc.transform(Xva); Xte = sc.transform(Xte)
    ytr = train["label_fwd_40bar_ret"].to_numpy(float)
    best = None
    for alpha in alpha_grid:
        m = Ridge(alpha=alpha).fit(Xtr, ytr)
        pv = m.predict(Xva)
        met = evaluate_scores(valid.assign(_pred=pv), "_pred")
        key = met.get("rank_ic_mean")
        if key is None: key = -9
        if best is None or key > best[0]:
            best = (key, alpha, m)
    _, alpha, model = best
    pv = model.predict(Xva); pe = model.predict(Xte)
    return {"alpha": alpha, "valid": evaluate_scores(valid.assign(_pred=pv), "_pred"),
            "test": evaluate_scores(test.assign(_pred=pe), "_pred"),
            "valid_pred": pv, "test_pred": pe, "model": model}


def preprocess_block(train, valid, test, cols):
    def get(df):
        x = df[cols].apply(pd.to_numeric, errors="coerce")
        return x
    xt, xv, xe = get(train), get(valid), get(test)
    med = xt.median().fillna(0.0)
    xt = xt.fillna(med).to_numpy(float); xv = xv.fillna(med).to_numpy(float); xe = xe.fillna(med).to_numpy(float)
    sc = StandardScaler().fit(xt)
    return sc.transform(xt), sc.transform(xv), sc.transform(xe)


def build_group_scores(train, valid, test, cols, method):
    xt, xv, xe = preprocess_block(train, valid, test, cols)
    gs = []
    for group, gcols in groups().items():
        idx = [cols.index(c) for c in gcols]
        if method == "mean":
            gtr = xt[:, idx].mean(axis=1); gva = xv[:, idx].mean(axis=1); gte = xe[:, idx].mean(axis=1)
        elif method == "pca1":
            pc = PCA(n_components=1, random_state=42).fit(xt[:, idx])
            gtr = pc.transform(xt[:, idx])[:, 0]; gva = pc.transform(xv[:, idx])[:, 0]; gte = pc.transform(xe[:, idx])[:, 0]
        else:
            raise ValueError(method)
        gs.append((gtr, gva, gte))
    Xtr = np.column_stack([x[0] for x in gs]); Xva = np.column_stack([x[1] for x in gs]); Xte = np.column_stack([x[2] for x in gs])
    # standardize group scores across train
    sc = StandardScaler().fit(Xtr)
    return sc.transform(Xtr), sc.transform(Xva), sc.transform(Xte)


def ranks(frame, pred):
    return frame.assign(_r=pred).groupby("anchor_date")["_r"].rank(pct=True).to_numpy()


def equal_rank(valid, test, preds, weights):
    w = np.asarray(weights, dtype=float); w = w / w.sum()
    rv = [ranks(valid, p["valid_pred"]) for p in preds]
    rt = [ranks(test, p["test_pred"]) for p in preds]
    sv = sum(w[i] * rv[i] for i in range(len(preds)))
    st = sum(w[i] * rt[i] for i in range(len(preds)))
    return {"valid": evaluate_scores(valid.assign(_pred=sv), "_pred"),
            "test": evaluate_scores(test.assign(_pred=st), "_pred")}


def fit_fusion_weights(valid, preds):
    # fit on valid ranks only; no test
    X = np.column_stack([ranks(valid, p["valid_pred"]) for p in preds])
    y = valid["label_fwd_40bar_ret"].to_numpy(float)
    m = Ridge(alpha=1.0, positive=True, fit_intercept=True).fit(X, y)
    w = np.maximum(m.coef_, 0.0)
    if w.sum() <= 1e-12:
        w = np.ones(X.shape[1])
    return w / w.sum()


def main():
    frame = load_frame()
    bl = blocks(frame)
    train = frame[frame["split"] == "train"].copy()
    valid = frame[frame["split"] == "valid"].copy()
    test = frame[frame["split"] == "test"].copy()
    keys = ["R", "T", "K"]
    base = {}
    for k in keys:
        xt, xv, xe = preprocess_block(train, valid, test, bl[k])
        base[k] = ridge_fit(train, valid, test, xt, xv, xe)
    summary = {
        "protocol": "train-only base; valid alpha; test never used; learned fusion on valid ranks",
        "rows": {"train": len(train), "valid": len(valid), "test": len(test)},
        "baseline_RTK_equal": equal_rank(valid, test, [base[k] for k in keys], [1, 1, 1]),
        "market_variants": {},
        "no_market_learned_fusion": {},
    }

    # R+T+K learned fusion (no market)
    w_rtk = fit_fusion_weights(valid, [base[k] for k in keys])
    summary["no_market_learned_fusion"]["weights"] = {"R": float(w_rtk[0]), "T": float(w_rtk[1]), "K": float(w_rtk[2])}
    for lam in (0.0, 0.25, 0.5, 0.75, 1.0):
        w = lam * w_rtk + (1 - lam) * np.ones(3) / 3
        summary["no_market_learned_fusion"][f"shrink_{lam}"] = equal_rank(valid, test, [base[k] for k in keys], w)

    # market variants
    for method in ("mean", "pca1"):
        Xtr, Xva, Xte = build_group_scores(train, valid, test, bl["M"], method)
        mres = ridge_fit(train, valid, test, Xtr, Xva, Xte)
        preds = [base[k] for k in keys] + [mres]
        # equal 4-way
        entry = {
            "market": method,
            "market_only": {"valid": mres["valid"], "test": mres["test"]},
            "equal_4way": equal_rank(valid, test, preds, [1, 1, 1, 1]),
        }
        w = fit_fusion_weights(valid, preds)
        entry["learned_weights"] = {"R": float(w[0]), "T": float(w[1]), "K": float(w[2]), "M": float(w[3])}
        for lam in (0.0, 0.25, 0.5, 0.75, 1.0):
            ww = lam * w + (1 - lam) * np.ones(4) / 4
            entry[f"shrink_{lam}"] = equal_rank(valid, test, preds, ww)
        summary["market_variants"][method] = entry
        print(json.dumps({
            "market": method,
            "market_test": mres["test"].get("rank_ic_mean"),
            "equal_test": entry["equal_4way"]["test"].get("rank_ic_mean"),
            "learned_w": entry["learned_weights"],
            "shrink_0.5_test": entry["shrink_0.5"]["test"].get("rank_ic_mean"),
            "shrink_1_test": entry["shrink_1.0"]["test"].get("rank_ic_mean"),
        }, ensure_ascii=False), flush=True)

    out = BASE / "data/stage0_full/dataset_model/learned_weights.json"
    out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"out": str(out)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
