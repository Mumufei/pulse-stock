# -*- coding: utf-8 -*-
"""Ablation: modality combinations and fusion mechanics on the scheme-1 subset.

Question: is the poor result due to the concatenation fusion itself?
Uses the same 187-stock / 5-day non-overlapping subset as route1_kit_fusion.
"""
from __future__ import annotations

import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

BASE = Path("/cold_disk/gaolinfei/pulse-stock")
sys.path.insert(0, str(BASE / "code/amis/scripts"))
from stage0_baseline_metrics import evaluate_scores, fit_ridge, prepare_features  # noqa: E402


def load_frame():
    frame = pd.read_csv(BASE / "data/stage0_full/dataset_model/stage0_samples.csv", dtype={"stock_code": str})
    stats = pd.read_csv(BASE / "data/stage0_full/dataset_model/kit_stats/kit_stats.csv", dtype={"stock_code": str})
    frame["anchor_date"] = frame["anchor_date"].astype(str)
    stats["anchor_date"] = stats["anchor_date"].astype(str)
    frame = frame.merge(stats[["stock_code", "anchor_date", "kit_ret_mean", "kit_ret_std", "kit_p_up",
                                "kit_q05", "kit_q50", "kit_q95", "kit_realized_vol", "kit_n_paths", "kit_steps"]],
                        on=["stock_code", "anchor_date"], how="inner", validate="one_to_one")
    return frame


def block_columns(frame):
    market = [c for c in frame.columns if c.startswith(("m30_", "intraday_", "d_"))] + ["z_in_proxy"]
    rule = ["S_ext_rule", "I_ext_rule", "D_ext_rule", "text_n_used", "text_n_window", "bull_ratio_rule", "text_weight_sum"]
    model = ["S_ext_model", "I_ext_model", "D_ext_model", "text_n_model", "bull_ratio_model", "text_model_coverage"]
    kit = ["kit_ret_mean", "kit_ret_std", "kit_p_up", "kit_q05", "kit_q50", "kit_q95", "kit_realized_vol"]
    return {"M": market, "R": rule, "T": model, "K": kit}


def fit_ridge_predict(train, valid, test, cols):
    x_train_raw, cols = prepare_features(train, cols)
    x_valid_raw, _ = prepare_features(valid, cols)
    x_test_raw, _ = prepare_features(test, cols)
    med = x_train_raw.median(numeric_only=True).fillna(0.0)
    xtr = x_train_raw.fillna(med).to_numpy(float)
    xva = x_valid_raw.fillna(med).to_numpy(float)
    xte = x_test_raw.fillna(med).to_numpy(float)
    mean = xtr.mean(axis=0)
    std = xtr.std(axis=0)
    std[std == 0] = 1.0
    xtr = (xtr - mean) / std
    xva = (xva - mean) / std
    xte = (xte - mean) / std
    ytr = train["label_fwd_40bar_ret"].to_numpy(float)
    yva = valid["label_fwd_40bar_ret"].to_numpy(float)
    best = None
    for alpha in (0.01, 0.1, 1.0, 10.0, 100.0):
        m = Ridge(alpha=alpha).fit(xtr, ytr)
        pv = m.predict(xva)
        tmp = valid.assign(_pred=pv)
        met = evaluate_scores(tmp, "_pred")
        key = met.get("rank_ic_mean")
        if key is None:
            key = met.get("pooled_rank_ic") or -9
        if best is None or key > best[0]:
            best = (key, alpha, pv)
    _, alpha, pv = best
    m_all = Ridge(alpha=alpha).fit(np.vstack([xtr, xva]), np.concatenate([ytr, yva]))
    pt = m_all.predict(xte)
    v_metrics = evaluate_scores(valid.assign(_pred=pv), "_pred")
    t_metrics = evaluate_scores(test.assign(_pred=pt), "_pred")
    return {"alpha": alpha, "valid": v_metrics, "test": t_metrics, "valid_pred": pv, "test_pred": pt}


def main():
    frame = load_frame()
    train = frame[frame["split"] == "train"].copy()
    valid = frame[frame["split"] == "valid"].copy()
    test = frame[frame["split"] == "test"].copy()
    blocks = block_columns(frame)
    summary = {
        "rows": {"train": len(train), "valid": len(valid), "test": len(test)},
        "blocks": {k: len(v) for k, v in blocks.items()},
        "single": {},
        "concatenation": {},
        "decision_fusion": {},
        "block_weight": {},
        "pca_concatenation": {},
    }

    # 1) single modalities
    for key, cols in blocks.items():
        r = fit_ridge_predict(train, valid, test, cols)
        summary["single"][key] = {"cols": len(cols), "alpha": r["alpha"], "valid": r["valid"], "test": r["test"]}

    # 2) all non-empty combinations (feature concatenation)
    for n in range(2, 5):
        for combo in combinations(("M", "R", "T", "K"), n):
            cols = sum((blocks[k] for k in combo), [])
            r = fit_ridge_predict(train, valid, test, cols)
            summary["concatenation"]["+".join(combo)] = {
                "n_features": len(cols), "alpha": r["alpha"],
                "valid": r["valid"], "test": r["test"],
            }

    # 3) decision-level fusion: equal-weight z-score average and rank average
    base_pred = {}
    for key, cols in blocks.items():
        r = fit_ridge_predict(train, valid, test, cols)
        base_pred[key] = r
    for combo in (("M", "T"), ("M", "R", "T"), ("M", "R", "T", "K"), ("T", "K"),
                  ("R", "T"), ("R", "T", "K"), ("M", "K"), ("R", "K"), ("M", "R")):
        # z-score average using train+valid means/stds (valid preds from the refit are in-sample; diagnostic only)
        z_valid, z_test = [], []
        for key in combo:
            pv = base_pred[key]["valid_pred"]; pt = base_pred[key]["test_pred"]
            # centre/scale by valid predictions; test uses the same scale
            mu = float(np.mean(pv)); sd = float(np.std(pv)); sd = sd if sd > 0 else 1.0
            z_valid.append((pv - mu) / sd); z_test.append((pt - mu) / sd)
        name = "+".join(combo)
        rank_valid = sum(
            valid.assign(_r=base_pred[k]["valid_pred"]).groupby("anchor_date")["_r"].rank(pct=True).to_numpy()
            for k in combo
        )
        rank_test = sum(
            test.assign(_r=base_pred[k]["test_pred"]).groupby("anchor_date")["_r"].rank(pct=True).to_numpy()
            for k in combo
        )
        summary["decision_fusion"][name] = {
            "zavg": {
                "valid": evaluate_scores(valid.assign(_pred=np.mean(z_valid, axis=0)), "_pred")["rank_ic_mean"],
                "test": evaluate_scores(test.assign(_pred=np.mean(z_test, axis=0)), "_pred")["rank_ic_mean"],
            },
            "rank_avg": {
                "valid": float(evaluate_scores(valid.assign(_pred=rank_valid), "_pred")["rank_ic_mean"]),
                "test": float(evaluate_scores(test.assign(_pred=rank_test), "_pred")["rank_ic_mean"]),
            },
        }

    # 4) block weight: scale the market block in M+T and M+T+K by lambda
    for combo in (("M", "T"), ("M", "T", "K"), ("M", "R", "T", "K")):
        best = None
        for lam in (0.0, 0.1, 0.25, 0.5, 1.0, 1.5, 2.0):
            cols = blocks[combo[0]]
            # evaluate a Ridge where M columns are scaled by lambda; others unscaled.
            x_train_raw, c_market = prepare_features(train, cols)
            mcols = [c for c in c_market if c in blocks["M"]]
            other_cols = [c for c in blocks["M"] if False]
            # build union manually
            joined = []
            for k in combo:
                joined += blocks[k]
            x_train_raw, _ = prepare_features(train, joined)
            x_valid_raw, _ = prepare_features(valid, joined)
            x_test_raw, _ = prepare_features(test, joined)
            med = x_train_raw.median(numeric_only=True).fillna(0.0)
            xtr = x_train_raw.fillna(med).to_numpy(float)
            xva = x_valid_raw.fillna(med).to_numpy(float)
            xte = x_test_raw.fillna(med).to_numpy(float)
            idx = [joined.index(k) for k in blocks[combo[0]]]
            xtr[:, idx] *= lam; xva[:, idx] *= lam; xte[:, idx] *= lam
            mean = xtr.mean(axis=0); std = xtr.std(axis=0); std[std == 0] = 1.0
            xtr = (xtr - mean) / std; xva = (xva - mean) / std; xte = (xte - mean) / std
            ytr = train["label_fwd_40bar_ret"].to_numpy(float); yva = valid["label_fwd_40bar_ret"].to_numpy(float)
            best_a = None
            for alpha in (0.01, 0.1, 1.0, 10.0, 100.0):
                m = Ridge(alpha=alpha).fit(xtr, ytr)
                pv = m.predict(xva)
                met = evaluate_scores(valid.assign(_pred=pv), "_pred")
                key = met.get("rank_ic_mean")
                if key is None: key = -9
                if best_a is None or key > best_a[0]: best_a = (key, alpha, pv)
            _, alpha, pv = best_a
            m_all = Ridge(alpha=alpha).fit(np.vstack([xtr, xva]), np.concatenate([ytr, yva]))
            pt = m_all.predict(xte)
            vm = evaluate_scores(valid.assign(_pred=pv), "_pred")
            tm = evaluate_scores(test.assign(_pred=pt), "_pred")
            if best is None or (vm.get("rank_ic_mean") or -9) > (best["valid"].get("rank_ic_mean") or -9):
                best = {"lambda": lam, "alpha": alpha, "valid": vm, "test": tm}
        summary["block_weight"]["+".join(combo)] = best

    # 5) balanced dimensions: PCA within each block (max 6 comps), then concat
    for combo in (("M", "T"), ("M", "R", "T"), ("M", "R", "T", "K")):
        parts_tr, parts_va, parts_te = [], [], []
        for k in combo:
            cols = blocks[k]
            xt, cv = prepare_features(train, cols)
            xv, _ = prepare_features(valid, cv)
            xe, _ = prepare_features(test, cv)
            med = xt.median(numeric_only=True).fillna(0.0)
            xt = xt.fillna(med).to_numpy(float); xv = xv.fillna(med).to_numpy(float); xe = xe.fillna(med).to_numpy(float)
            sc = StandardScaler().fit(xt)
            n = min(6, xt.shape[1], xt.shape[0] - 1)
            pca = PCA(n_components=n, random_state=42).fit(sc.transform(xt))
            parts_tr.append(pca.transform(sc.transform(xt))); parts_va.append(pca.transform(sc.transform(xv))); parts_te.append(pca.transform(sc.transform(xe)))
        xt = np.hstack(parts_tr); xv = np.hstack(parts_va); xe = np.hstack(parts_te)
        ytr = train["label_fwd_40bar_ret"].to_numpy(float); yva = valid["label_fwd_40bar_ret"].to_numpy(float)
        best_a = None
        for alpha in (0.01, 0.1, 1.0, 10.0, 100.0):
            m = Ridge(alpha=alpha).fit(xt, ytr); pv = m.predict(xv)
            met = evaluate_scores(valid.assign(_pred=pv), "_pred"); key = met.get("rank_ic_mean")
            if key is None: key = -9
            if best_a is None or key > best_a[0]: best_a = (key, alpha, pv)
        _, alpha, pv = best_a
        m_all = Ridge(alpha=alpha).fit(np.vstack([xt, xv]), np.concatenate([ytr, yva]))
        pt = m_all.predict(xe)
        summary["pca_concatenation"]["+".join(combo)] = {
            "n_components": int(xt.shape[1]), "alpha": alpha,
            "valid": evaluate_scores(valid.assign(_pred=pv), "_pred"),
            "test": evaluate_scores(test.assign(_pred=pt), "_pred"),
        }

    out = BASE / "data/stage0_full/dataset_model/fusion_ablation.json"
    out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
