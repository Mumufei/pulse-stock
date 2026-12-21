# -*- coding: utf-8 -*-
"""Full route-1 evaluation on the 300-stock K=16/q25 coverage table."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import brier_score_loss, roc_auc_score

BASE = Path("/cold_disk/gaolinfei/pulse-stock")
DM = BASE / "data/stage0_full/dataset_model"
sys.path.insert(0, str(BASE / "code/amis/scripts"))
from stage0_baseline_metrics import evaluate_scores, prepare_features  # noqa: E402

Lh = 40


def load_frame():
    d = pd.read_csv(DM / "stage0_samples.csv", dtype={"stock_code": str})
    k = pd.read_csv(DM / "kit_stats_k16q25_300.csv", dtype={"stock_code": str})
    for x in (d, k):
        x["anchor_date"] = x["anchor_date"].astype(str)
    k = k.drop(columns=[c for c in ["split"] if c in k.columns])
    frame = d.merge(k, on=["stock_code", "anchor_date"], how="inner", validate="one_to_one")
    frame["kit_q_spread"] = frame["kit_q95"] - frame["kit_q05"]
    frame["kit_q_skew_proxy"] = frame["kit_q50"] - frame["kit_ret_mean"]
    return frame


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -8, 8)))


def formula_parts(df, med_vol):
    ret = df["kit_ret_mean"].to_numpy(float)
    rv = df["kit_realized_vol"].to_numpy(float)
    p_up = df["kit_p_up"].to_numpy(float)
    s = np.nan_to_num(df["S_ext_model"].to_numpy(float), nan=0.0)
    i = np.nan_to_num(df["I_ext_model"].to_numpy(float), nan=0.0)
    d = np.nan_to_num(df["D_ext_model"].to_numpy(float), nan=0.0)
    z_in = 1.5 * ret / (rv * np.sqrt(Lh) + 1e-9) + 2.0 * (p_up - 0.5)
    z_ext = 0.8 * s * i / (1.0 + d)
    vol_gate = 1.0 / (1.0 + np.maximum(0.0, rv / (med_vol + 1e-12) - 1.0))
    z_total = vol_gate * (z_in + z_ext)
    return sigmoid(z_total), {"z_in": z_in, "z_ext": z_ext, "vol_gate": vol_gate, "z_total": z_total}


def eval_pred(df, pred):
    met = evaluate_scores(df.assign(_pred=pred), "_pred")
    return {k: met.get(k) for k in ("n", "n_dates", "rank_ic_mean", "rank_ic_ir", "rank_ic_positive_ratio",
                                    "pooled_rank_ic", "direction_accuracy", "auc")}


def select_alpha(tr, va, cols):
    xt = prepare_features(tr, cols)[0]; xv = prepare_features(va, cols)[0]
    med = xt.median(numeric_only=True).fillna(0.0)
    xt = xt.fillna(med); xv = xv.fillna(med)
    mu = xt.mean(); sd = xt.std(axis=0); sd[sd == 0] = 1.0
    xt = (xt - mu) / sd; xv = (xv - mu) / sd
    y = tr["label_fwd_40bar_ret"]
    best = None
    for a in (0.01, 0.1, 1.0, 10.0, 100.0):
        m = Ridge(alpha=a).fit(xt, y)
        met = evaluate_scores(va.assign(_pred=m.predict(xv)), "_pred")
        key = met.get("rank_ic_mean") or -9
        if best is None or key > best[0]:
            best = (key, a)
    return best[1]


def fit_pred(tr, te, cols, alpha, model="ridge"):
    xt = prepare_features(tr, cols)[0]; xe = prepare_features(te, cols)[0]
    med = xt.median(numeric_only=True).fillna(0.0)
    xt = xt.fillna(med); xe = xe.fillna(med)
    if model == "hgb":
        m = HistGradientBoostingRegressor(max_iter=80, learning_rate=0.05, max_leaf_nodes=15,
                                          l2_regularization=1.0, random_state=42)
    else:
        mu = xt.mean(); sd = xt.std(axis=0); sd[sd == 0] = 1.0
        xt = (xt - mu) / sd; xe = (xe - mu) / sd
        m = Ridge(alpha=alpha)
    m.fit(xt, tr["label_fwd_40bar_ret"])
    return m.predict(xe)


def rolling_eval(frame, fit_fn, folds):
    out = []
    for tr_dates, te_dates in folds:
        tr = frame[frame["anchor_date"].isin(tr_dates)]
        te = frame[frame["anchor_date"].isin(te_dates)]
        if tr.empty or te.empty:
            continue
        pred = fit_fn(tr, te, tr_dates)
        d = te.copy(); d["_pred"] = pred; out.append(d)
    return pd.concat(out, ignore_index=True)


def main():
    frame = load_frame()
    train = frame[frame["split"] == "train"].copy()
    valid = frame[frame["split"] == "valid"].copy()
    test = frame[frame["split"] == "test"].copy()
    dates = sorted(frame["anchor_date"].unique())
    folds = []
    for start in range(12, len(dates), 3):
        folds.append((dates[:start - 1], dates[start:start + 3]))
    f_in = ["kit_ret_mean", "kit_ret_std", "kit_p_up", "kit_q05", "kit_q25", "kit_q50", "kit_q75", "kit_q95",
            "kit_realized_vol", "kit_q_spread", "kit_q_skew_proxy", "intraday_gap", "m30_volume_ratio", "m30_ret_5bar"]
    f_ext = ["S_ext_model", "I_ext_model", "D_ext_model", "text_n_model", "text_model_coverage"]
    cols = f_in + f_ext
    med_vol = train["kit_realized_vol"].median()

    # formula full and rolling
    p_test, parts_test = formula_parts(test, med_vol)
    p_valid, _ = formula_parts(valid, med_vol)
    formula = {"test": eval_pred(test, p_test), "valid": eval_pred(valid, p_valid)}
    formula_roll = []
    for tr_dates, te_dates in folds:
        tr = frame[frame["anchor_date"].isin(tr_dates)]; te = frame[frame["anchor_date"].isin(te_dates)]
        p, _ = formula_parts(te, tr["kit_realized_vol"].median())
        d = te.copy(); d["_pred"] = p; formula_roll.append(d)
    formula["rolling"] = eval_pred(pd.concat(formula_roll, ignore_index=True),
                                   pd.concat(formula_roll, ignore_index=True)["_pred"].to_numpy(float))
    # calibration on valid
    yv = valid["label_dir"].to_numpy(int); yt = test["label_dir"].to_numpy(int)
    eps = 1e-6
    zv = np.log(np.clip(p_valid, eps, 1 - eps) / (1 - np.clip(p_valid, eps, 1 - eps)))
    zt = np.log(np.clip(p_test, eps, 1 - eps) / (1 - np.clip(p_test, eps, 1 - eps)))
    lr = LogisticRegression(C=1.0, max_iter=1000).fit(zv.reshape(-1, 1), yv)
    pc = lr.predict_proba(zt.reshape(-1, 1))[:, 1]
    calibration = {"intercept": float(lr.intercept_[0]), "coef": float(lr.coef_[0][0]),
                   "test_brier_raw": float(brier_score_loss(yt, p_test)),
                   "test_brier_cal": float(brier_score_loss(yt, pc)),
                   "test_auc_cal": float(roc_auc_score(yt, pc))}

    # complete f_in/f_ext Ridge: full split valid-selected alpha; rolling inner validation last train window
    alpha = select_alpha(train, valid, cols)
    ridge_test = fit_pred(train, test, cols, alpha)
    ridge_valid = fit_pred(train, valid, cols, alpha)
    ridge = {"test": eval_pred(test, ridge_test), "valid": eval_pred(valid, ridge_valid),
             "alpha": alpha}
    ridge_roll = rolling_eval(frame, lambda tr, te, td: fit_pred(
        tr, te, cols, select_alpha(tr[tr["anchor_date"] < td[-1]], tr[tr["anchor_date"] == td[-1]], cols)), folds)
    ridge["rolling"] = eval_pred(ridge_roll, ridge_roll["_pred"].to_numpy(float))

    # complete f_in/f_ext HGB
    hgb_test = fit_pred(train, test, cols, 0.0, model="hgb")
    hgb = {"test": eval_pred(test, hgb_test)}
    hgb_roll = rolling_eval(frame, lambda tr, te, td: fit_pred(tr, te, cols, 0.0, model="hgb"), folds)
    hgb["rolling"] = eval_pred(hgb_roll, hgb_roll["_pred"].to_numpy(float))

    # fallback breakdown on test formula
    fallback = set(pd.read_csv(DM / "missing_kit_instruments.csv")["stock_code"].astype(str))
    is_fb = test["stock_code"].isin(fallback)
    fallback_eval = {
        "native_187": eval_pred(test[~is_fb], p_test[~is_fb.to_numpy()]) if (~is_fb).any() else None,
        "fallback_113": eval_pred(test[is_fb], p_test[is_fb.to_numpy()]) if is_fb.any() else None,
    }
    out = {"rows": {"train": len(train), "valid": len(valid), "test": len(test)},
           "stocks": int(frame["stock_code"].nunique()),
           "anchors": int(frame["anchor_date"].nunique()),
           "formula": formula, "calibration": calibration,
           "ridge": ridge, "hgb": hgb,
           "fallback_formula": fallback_eval,
           "folds": len(folds)}
    p = DM / "step4_full_route1_300.json"
    p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
