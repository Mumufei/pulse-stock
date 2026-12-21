# -*- coding: utf-8 -*-
"""Step 4 route 1 (PPT formula) + rolling evaluation.

- Z_in from KiT stats (kit_ret_mean, kit_realized_vol, kit_p_up)
- Z_ext from text S/I/D
- vol_gate based on KiT realized volatility vs train median
- P_fusion = sigmoid(vol_gate * (Z_in + Z_ext))
- Rolling: train windows before test minus one purge window; test chunks of 3 windows.
- Current R-only-A rank fusion is rolled with the same folding for comparison.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path("/cold_disk/gaolinfei/pulse-stock")
sys.path.insert(0, str(BASE))
sys.path.insert(0, str(BASE / "code/amis/scripts"))
from remote_abc_fusion import blocks, fit_predict, load_frame, ranks, select_alpha  # noqa: E402
from stage0_baseline_metrics import evaluate_scores  # noqa: E402


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -8, 8)))


def formula_score(frame, s_col, i_col, d_col, train_vol_median, mode="T"):
    ret = frame["kit_ret_mean"].to_numpy(float)
    rv = frame["kit_realized_vol"].to_numpy(float)
    p_up = frame["kit_p_up"].to_numpy(float)
    s = frame[f"S_ext_{mode}"].to_numpy(float) if mode in ("rule", "model") else frame["S_ext_model"].to_numpy(float)
    i = frame[f"I_ext_{mode}"].to_numpy(float) if mode in ("rule", "model") else frame["I_ext_model"].to_numpy(float)
    d = frame[f"D_ext_{mode}"].to_numpy(float) if mode in ("rule", "model") else frame["D_ext_model"].to_numpy(float)
    s = np.nan_to_num(s, nan=0.0); i = np.nan_to_num(i, nan=0.0); d = np.nan_to_num(d, nan=0.0)
    z_in = 1.5 * ret / (rv * np.sqrt(40.0) + 1e-9) + 2.0 * (p_up - 0.5)
    z_ext = 0.8 * s * i / (1.0 + d)
    vol_ratio = rv / (train_vol_median + 1e-12)
    vol_gate = 1.0 / (1.0 + np.maximum(0.0, vol_ratio - 1.0))
    p = sigmoid(vol_gate * (z_in + z_ext))
    return p, {"z_in": z_in, "z_ext": z_ext, "vol_gate": vol_gate, "vol_ratio": vol_ratio}


def brier(p, y):
    return float(np.mean((p - (y > 0).astype(float)) ** 2))


def eval_prob(frame, p):
    d = frame.copy()
    d["_pred"] = p
    met = evaluate_scores(d, "_pred")
    met["brier"] = brier(p, frame["label_fwd_40bar_ret"].to_numpy(float))
    met["mean_prob"] = float(np.mean(p))
    met["actual_up_rate"] = float((frame["label_fwd_40bar_ret"] > 0).mean())
    return met


def main():
    frame = load_frame()
    base, a_blocks = blocks(frame)
    train = frame[frame["split"] == "train"].copy()
    valid = frame[frame["split"] == "valid"].copy()
    test = frame[frame["split"] == "test"].copy()
    # fixed full-data train alpha for the frozen R-only-A rank fusion
    rank_blocks = {"R": a_blocks["R"], "T": base["T"], "K": base["K"]}
    alphas = {m: select_alpha(train, valid, rank_blocks[m]) for m in ("R", "T", "K")}
    # full split formula
    train_rv_med = float(train["kit_realized_vol"].median())
    full = {}
    for mode in ("rule", "model"):
        p, _ = formula_score(test, "S_ext_" + mode, "I_ext_" + mode, "D_ext_" + mode, train_rv_med, mode=mode)
        full[f"formula_{mode}"] = eval_prob(test, p)
        # rank fusion current candidate
    # formula valid too
    for mode in ("rule", "model"):
        p, _ = formula_score(valid, "S_ext_" + mode, "I_ext_" + mode, "D_ext_" + mode, train_rv_med, mode=mode)
        full[f"formula_{mode}_valid"] = eval_prob(valid, p)

    # window order and rolling folds
    dates = sorted(frame["anchor_date"].unique())
    chunks = []
    for start in range(12, len(dates), 3):
        chunks.append((dates[:start - 1], dates[start:start + 3]))
    rolling_rows = {"p_formula_T": [], "p_formula_R": [], "p_rank": []}
    results = {k: [] for k in rolling_rows}
    fold_meta = []
    for si, (tr_dates, te_dates) in enumerate(chunks):
        tr = frame[frame["anchor_date"].isin(tr_dates)].copy()
        te = frame[frame["anchor_date"].isin(te_dates)].copy()
        if tr.empty or te.empty:
            continue
        med = float(tr["kit_realized_vol"].median())
        pT, _ = formula_score(te, "S_ext_model", "I_ext_model", "D_ext_model", med, mode="model")
        pR, _ = formula_score(te, "S_ext_rule", "I_ext_rule", "D_ext_rule", med, mode="rule")
        # R-only A rank fusion: fit base on tr; rank test by date
        rp = []
        for m in ("R", "T", "K"):
            _, pt = fit_predict(tr, te, rank_blocks[m], alphas[m])
            rp.append(ranks(te, pt))
        pr = np.mean(rp, axis=0)
        for key, p in (("p_formula_T", pT), ("p_formula_R", pR), ("p_rank", pr)):
            d = te.copy(); d["_pred"] = p
            results[key].append(d)
        fold_meta.append({"fold": si, "train_start": str(tr_dates[0]), "train_end": str(tr_dates[-1]),
                          "test": [str(x) for x in te_dates]})
    out = {
        "formula_config": {"a1": 1.5, "a2": 2.0, "beta": 0.8, "Lh": 40,
                           "vol_gate": "1/(1+max(0, kit_realized_vol/train_median-1))"},
        "full_split": full,
        "rolling": {},
        "folds": fold_meta,
        "coverage": {"stocks": int(frame["stock_code"].nunique()), "anchors": int(frame["anchor_date"].nunique())},
    }
    for key, dfs in results.items():
        if not dfs:
            continue
        d = pd.concat(dfs, ignore_index=True)
        out["rolling"][key] = eval_prob(d, d["_pred"].to_numpy(float))
        out["rolling"][key]["rows"] = int(len(d))
        out["rolling"][key]["windows"] = int(d["anchor_date"].nunique())
    # single-split rank fusion current candidate from full test via fixed alpha
    rp = []
    for m in ("R", "T", "K"):
        _, pt = fit_predict(train, test, rank_blocks[m], alphas[m])
        rp.append(ranks(test, pt))
    pr = np.mean(rp, axis=0)
    out["full_split"]["rank_R_only_A"] = eval_prob(test, pr)
    out["alphas"] = alphas
    p = BASE / "data/stage0_full/dataset_model/step4_route1_preonline.json"
    p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
