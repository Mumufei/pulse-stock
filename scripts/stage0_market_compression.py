# -*- coding: utf-8 -*-
"""Compress market block M and test whether it helps the R+T+K rank fusion.

Fair setup: same rows, train-only fitting, valid alpha/weight selection, test untouched.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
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


def blocks(frame):
    return {
        "R": ["S_ext_rule", "I_ext_rule", "D_ext_rule", "text_n_used", "text_n_window", "bull_ratio_rule", "text_weight_sum"],
        "T": ["S_ext_model", "I_ext_model", "D_ext_model", "text_n_model", "bull_ratio_model", "text_model_coverage"],
        "K": ["kit_ret_mean", "kit_ret_std", "kit_p_up", "kit_q05", "kit_q50", "kit_q95", "kit_realized_vol"],
        "M": [c for c in frame.columns if c.startswith(("m30_", "intraday_", "d_"))] + ["z_in_proxy"],
    }


def group_columns():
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


def ridge_fit_predict(train, valid, test, Xtr, Xva, Xte):
    sc = StandardScaler().fit(Xtr)
    Xtr = sc.transform(Xtr); Xva = sc.transform(Xva); Xte = sc.transform(Xte)
    ytr = train["label_fwd_40bar_ret"].to_numpy(float)
    best = None
    for alpha in (0.01, 0.1, 1.0, 10.0, 100.0):
        m = Ridge(alpha=alpha).fit(Xtr, ytr)
        pv = m.predict(Xva)
        met = evaluate_scores(valid.assign(_pred=pv), "_pred")
        key = met.get("rank_ic_mean")
        if key is None: key = -9
        if best is None or key > best[0]:
            best = (key, alpha, m)
    _, alpha, model = best
    pv = model.predict(Xva); pe = model.predict(Xte)
    return {
        "alpha": alpha,
        "valid": evaluate_scores(valid.assign(_pred=pv), "_pred"),
        "test": evaluate_scores(test.assign(_pred=pe), "_pred"),
        "valid_pred": pv, "test_pred": pe,
    }


def prep_arrays(train, valid, test, cols):
    xt = train[cols].apply(pd.to_numeric, errors="coerce")
    xv = valid[cols].apply(pd.to_numeric, errors="coerce")
    xe = test[cols].apply(pd.to_numeric, errors="coerce")
    med = xt.median().fillna(0.0)
    xt = xt.fillna(med).to_numpy(float); xv = xv.fillna(med).to_numpy(float); xe = xe.fillna(med).to_numpy(float)
    sc = StandardScaler().fit(xt)
    return sc.transform(xt), sc.transform(xv), sc.transform(xe)


def ranks(frame, preds):
    return frame.assign(_r=preds).groupby("anchor_date")["_r"].rank(pct=True).to_numpy()


def weighted_rank(valid, test, base_r, base_m, w_m):
    rv = {k: ranks(valid, v["valid_pred"]) for k, v in base_r.items()}
    rt = {k: ranks(test, v["test_pred"]) for k, v in base_r.items()}
    mv = ranks(valid, base_m["valid_pred"]); mt = ranks(test, base_m["test_pred"])
    bv = (rv["R"] + rv["T"] + rv["K"]) / 3.0
    bt = (rt["R"] + rt["T"] + rt["K"]) / 3.0
    return {
        "valid": evaluate_scores(valid.assign(_pred=w_m * mv + (1 - w_m) * bv), "_pred"),
        "test": evaluate_scores(test.assign(_pred=w_m * mt + (1 - w_m) * bt), "_pred"),
    }


def main():
    frame = load_frame()
    bl = blocks(frame)
    train = frame[frame["split"] == "train"].copy()
    valid = frame[frame["split"] == "valid"].copy()
    test = frame[frame["split"] == "test"].copy()
    ytr = train["label_fwd_40bar_ret"].to_numpy(float)

    # R/T/K base scores (same protocol as fair comparison)
    base = {}
    for key in ("R", "T", "K"):
        xt, xv, xe = prep_arrays(train, valid, test, bl[key])
        base[key] = ridge_fit_predict(train, valid, test, xt, xv, xe)
    rtk = weighted_rank(valid, test, base, base["R"], 0.0)  # w_m=0
    summary = {
        "rows": {"train": len(train), "valid": len(valid), "test": len(test)},
        "baseline_RTK": rtk,
        "market_variants": {},
    }

    # market variants: raw, PCA k, domain factor 7
    variants = {}
    # raw
    xt, xv, xe = prep_arrays(train, valid, test, bl["M"])
    variants["raw_43"] = (ridge_fit_predict(train, valid, test, xt, xv, xe), "43 raw")
    # PCA
    for k in (2, 4, 6, 8, 10, 12):
        xt, xv, xe = prep_arrays(train, valid, test, bl["M"])
        pc = PCA(n_components=k, random_state=42).fit(xt)
        variants[f"pca_{k}"] = (ridge_fit_predict(train, valid, test, pc.transform(xt), pc.transform(xv), pc.transform(xe)), f"{k} PCA")
    # domain factors (group means of standardized features)
    groups = group_columns()
    xt, xv, xe = prep_arrays(train, valid, test, bl["M"])
    cols = bl["M"]
    idx = {c: i for i, c in enumerate(cols)}
    def build_groups(X):
        return np.column_stack([X[:, [idx[c] for c in groups[g]]].mean(axis=1) for g in groups])
    variants["domain_7"] = (ridge_fit_predict(train, valid, test, build_groups(xt), build_groups(xv), build_groups(xe)), "7 domain factors")

    weights = [0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.75, 1.0]
    for name, (mres, label) in variants.items():
        # equal 4-way rank
        equal = weighted_rank(valid, test, base, mres, 0.25)
        best = None
        for w in weights:
            r = weighted_rank(valid, test, base, mres, w)
            if best is None or (r["valid"].get("rank_ic_mean") or -9) > (best["weighted"]["valid"].get("rank_ic_mean") or -9):
                best = {"w_m": w, "weighted": r}
        summary["market_variants"][name] = {
            "label": label,
            "market_only": {"valid": mres["valid"], "test": mres["test"]},
            "equal_4way": equal,
            "best_valid_weight": best,
        }
        print(json.dumps({
            "variant": name, "market_test": mres["test"].get("rank_ic_mean"),
            "equal_test": equal["test"].get("rank_ic_mean"),
            "best_w": best["w_m"], "weighted_valid": best["weighted"]["valid"].get("rank_ic_mean"),
            "weighted_test": best["weighted"]["test"].get("rank_ic_mean"),
        }, ensure_ascii=False), flush=True)

    out = BASE / "data/stage0_full/dataset_model/market_compression.json"
    out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"out": str(out), "baseline_test": rtk["test"].get("rank_ic_mean")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
