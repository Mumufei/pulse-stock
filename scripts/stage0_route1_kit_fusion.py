# -*- coding: utf-8 -*-
"""Finish scheme 1 (post-fusion) with KiT path statistics.

Uses the same time split as stage 0 and the 187 matched stocks. All metrics
on the test split are reported; model selection uses valid RankIC only.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

BASE = Path("/cold_disk/gaolinfei/pulse-stock")
sys.path.insert(0, str(BASE / "code/amis/scripts"))
from stage0_baseline_metrics import evaluate_scores, fit_ridge  # noqa: E402
from stage0_route1_baseline import fit_hgb  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stats", default=str(BASE / "data/stage0_full/dataset_model/kit_stats/kit_stats.csv"))
    ap.add_argument("--out", default=str(BASE / "data/stage0_full/dataset_model/route1_kit_fusion.json"))
    args = ap.parse_args()
    frame = pd.read_csv(BASE / "data/stage0_full/dataset_model/stage0_samples.csv", dtype={"stock_code": str})
    stats = pd.read_csv(args.stats, dtype={"stock_code": str})
    frame["anchor_date"] = frame["anchor_date"].astype(str)
    stats["anchor_date"] = stats["anchor_date"].astype(str)
    frame = frame.merge(
        stats[["stock_code", "anchor_date", "kit_ret_mean", "kit_ret_std", "kit_p_up",
               "kit_q05", "kit_q50", "kit_q95", "kit_realized_vol", "kit_n_paths", "kit_steps"]],
        on=["stock_code", "anchor_date"], how="inner", validate="one_to_one",
    )
    train = frame[frame["split"] == "train"].copy()
    valid = frame[frame["split"] == "valid"].copy()
    test = frame[frame["split"] == "test"].copy()

    market_cols = [c for c in frame.columns if c.startswith(("m30_", "intraday_", "d_"))] + ["z_in_proxy"]
    rule_text = ["S_ext_rule", "I_ext_rule", "D_ext_rule", "text_n_used", "text_n_window", "bull_ratio_rule", "text_weight_sum"]
    model_text = ["S_ext_model", "I_ext_model", "D_ext_model", "text_n_model", "bull_ratio_model", "text_model_coverage"]
    kit = ["kit_ret_mean", "kit_ret_std", "kit_p_up", "kit_q05", "kit_q50", "kit_q95", "kit_realized_vol"]
    groups = {
        "model_text_only": model_text,
        "market_plus_model_text": market_cols + model_text,
        "market_plus_rule_model": market_cols + rule_text + model_text,
        "kit_only": kit,
        "market_plus_kit": market_cols + kit,
        "model_text_plus_kit": model_text + kit,
        "market_plus_model_text_kit": market_cols + model_text + kit,
        "market_plus_rule_model_kit": market_cols + rule_text + model_text + kit,
    }
    summary = {
        "experiment": "route1_post_fusion_with_kit_stats",
        "rows": {"train": len(train), "valid": len(valid), "test": len(test)},
        "stocks": int(frame["stock_code"].nunique()),
        "kit_paths": int(frame["kit_n_paths"].iloc[0]),
        "kit_steps": int(frame["kit_steps"].iloc[0]),
        "ridge": {},
        "hist_gradient_boosting": {},
    }
    best = []
    for name, cols in groups.items():
        r = fit_ridge(train, valid, test, cols)
        summary["ridge"][name] = {"alpha": r["alpha"], "valid": r["valid"], "test": r["test"]}
        best.append(("ridge", name, r["valid"].get("rank_ic_mean"), r["test"].get("rank_ic_mean"), None))
        h = fit_hgb(train, valid, test, cols)
        summary["hist_gradient_boosting"][name] = {"params": h["params"], "valid": h["valid"], "test": h["test"]}
        best.append(("hist_gradient_boosting", name, h["valid"].get("rank_ic_mean"), h["test"].get("rank_ic_mean"), h.get("test_predictions")))
    chosen = max(best, key=lambda x: (x[2] if x[2] is not None else -9))
    summary["best_by_valid_rank_ic"] = {
        "model": chosen[0], "feature_group": chosen[1],
        "valid_rank_ic": chosen[2], "test_rank_ic": chosen[3],
    }
    if chosen[4] is not None:
        test_pred = chosen[4]
    else:
        # Re-use ridge fit for prediction if Ridge is selected.
        r = fit_ridge(train, valid, test, groups[chosen[1]])
        # fit_ridge does not return predictions; refit the chosen ridge in-line.
        from sklearn.linear_model import Ridge
        from stage0_baseline_metrics import prepare_features
        x_train_raw, cols = prepare_features(train, groups[chosen[1]])
        x_valid_raw, _ = prepare_features(valid, cols)
        x_test_raw, _ = prepare_features(test, cols)
        medians = x_train_raw.median(numeric_only=True).fillna(0.0)
        xtr = x_train_raw.fillna(medians); xva = x_valid_raw.fillna(medians); xte = x_test_raw.fillna(medians)
        mean = xtr.mean(); std = xtr.std().replace(0, 1)
        xtr = (xtr - mean) / std; xva = (xva - mean) / std; xte = (xte - mean) / std
        model = Ridge(alpha=r["alpha"])
        model.fit(pd.concat([xtr, xva]), pd.concat([train["label_fwd_40bar_ret"], valid["label_fwd_40bar_ret"]]))
        test_pred = model.predict(xte)
    pd.DataFrame({
        "stock_code": test["stock_code"].to_numpy(),
        "anchor_ts": test["anchor_ts"].to_numpy(),
        "anchor_date": test["anchor_date"].to_numpy(),
        "split": test["split"].to_numpy(),
        "label_fwd_40bar_ret": test["label_fwd_40bar_ret"].to_numpy(),
        "prediction": test_pred,
    }).to_csv(Path(args.out).with_name("route1_kit_best_test_predictions.csv"), index=False)
    Path(args.out).write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
