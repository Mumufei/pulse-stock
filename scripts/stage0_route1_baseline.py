# -*- coding: utf-8 -*-
"""方案一：后融合（decision-level post-fusion）baseline，不含 KiT stats。

Uses the existing time split (train/valid/test) and only historical features.
Ridge/HistGradientBoosting are fit on train, selected on valid, then refit on
train+valid (Ridge) or best hyperparameters on train+valid (HGB) before test.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
from stage0_baseline_metrics import evaluate_scores, fit_ridge, prepare_features  # noqa: E402


def fit_hgb(train: pd.DataFrame, valid: pd.DataFrame, test: pd.DataFrame, feature_cols: list[str]) -> dict:
    x_train_raw, cols = prepare_features(train, feature_cols)
    x_valid_raw, _ = prepare_features(valid, cols)
    x_test_raw, _ = prepare_features(test, cols)
    y_train = train["label_fwd_40bar_ret"].to_numpy(dtype=float)
    y_valid = valid["label_fwd_40bar_ret"].to_numpy(dtype=float)

    configs = [
        {"max_leaf_nodes": 15, "learning_rate": 0.05, "max_iter": 300},
        {"max_leaf_nodes": 31, "learning_rate": 0.05, "max_iter": 300},
        {"max_leaf_nodes": 31, "learning_rate": 0.10, "max_iter": 200},
    ]
    best = None
    for config in configs:
        model = HistGradientBoostingRegressor(
            loss="squared_error",
            max_iter=config["max_iter"],
            learning_rate=config["learning_rate"],
            max_leaf_nodes=config["max_leaf_nodes"],
            l2_regularization=0.0,
            early_stopping=False,
            random_state=42,
        )
        model.fit(x_train_raw, y_train)
        valid_pred = model.predict(x_valid_raw)
        tmp = valid.copy()
        tmp["_pred"] = valid_pred
        metrics = evaluate_scores(tmp, "_pred")
        key = metrics.get("rank_ic_mean")
        if key is None:
            key = -9
        if best is None or key > best[0]:
            best = (key, config, metrics)
    _, best_config, best_valid_metrics = best
    model = HistGradientBoostingRegressor(
        loss="squared_error",
        max_iter=best_config["max_iter"],
        learning_rate=best_config["learning_rate"],
        max_leaf_nodes=best_config["max_leaf_nodes"],
        l2_regularization=0.0,
        early_stopping=False,
        random_state=42,
    )
    x_all = pd.concat([x_train_raw, x_valid_raw], axis=0)
    y_all = pd.concat([pd.Series(y_train), pd.Series(y_valid)], ignore_index=True)
    model.fit(x_all, y_all)
    test_pred = model.predict(x_test_raw)
    test_tmp = test.copy()
    test_tmp["_pred"] = test_pred
    return {
        "params": best_config,
        "features": cols,
        "valid": best_valid_metrics,
        "test": evaluate_scores(test_tmp, "_pred"),
        "test_predictions": test_pred,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="/cold_disk/gaolinfei/pulse-stock/data/stage0_full/dataset_model/stage0_samples.csv")
    parser.add_argument("--out-dir", default="/cold_disk/gaolinfei/pulse-stock/data/stage0_full/dataset_model")
    args = parser.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    frame = pd.read_csv(args.dataset, dtype={"stock_code": str})
    frame["anchor_date"] = frame["anchor_date"].astype(str)
    train = frame[frame["split"] == "train"]
    valid = frame[frame["split"] == "valid"]
    test = frame[frame["split"] == "test"]

    market_cols = [c for c in frame.columns if c.startswith(("m30_", "intraday_", "d_"))] + ["z_in_proxy"]
    rule_text = ["S_ext_rule", "I_ext_rule", "D_ext_rule", "text_n_used", "text_n_window", "bull_ratio_rule", "text_weight_sum"]
    model_text = ["S_ext_model", "I_ext_model", "D_ext_model", "text_n_model", "bull_ratio_model", "text_model_coverage"]
    groups = {
        "market_only": market_cols,
        "rule_text_only": rule_text,
        "model_text_only": model_text,
        "market_plus_rule_text": market_cols + rule_text,
        "market_plus_model_text": market_cols + model_text,
        "market_plus_rule_model": market_cols + rule_text + model_text,
        "rule_plus_model_text": rule_text + model_text,
    }

    summary = {
        "experiment": "route1_post_fusion_baseline_no_kit_stats",
        "dataset": args.dataset,
        "rows": {"train": len(train), "valid": len(valid), "test": len(test)},
        "features": {name: len(cols) for name, cols in groups.items()},
        "ridge": {},
        "hist_gradient_boosting": {},
    }
    best_models = []
    for name, cols in groups.items():
        ridge = fit_ridge(train, valid, test, cols)
        summary["ridge"][name] = {
            "alpha": ridge["alpha"],
            "valid": ridge["valid"],
            "test": ridge["test"],
        }
        best_models.append(("ridge", name, ridge["valid"].get("rank_ic_mean"), ridge["test"].get("rank_ic_mean")))
        hgb = fit_hgb(train, valid, test, cols)
        summary["hist_gradient_boosting"][name] = {
            "params": hgb["params"],
            "valid": hgb["valid"],
            "test": hgb["test"],
        }
        best_models.append(("hist_gradient_boosting", name, hgb["valid"].get("rank_ic_mean"), hgb["test"].get("rank_ic_mean")))
        if name == "market_plus_model_text":
            test_pred = hgb["test_predictions"]
            pd.DataFrame({
                "stock_code": test["stock_code"].to_numpy(),
                "anchor_ts": test["anchor_ts"].to_numpy(),
                "anchor_date": test["anchor_date"].to_numpy(),
                "split": test["split"].to_numpy(),
                "label_fwd_40bar_ret": test["label_fwd_40bar_ret"].to_numpy(),
                "prediction": test_pred,
            }).to_csv(out_dir / "route1_market_plus_model_text_test_predictions.csv", index=False)

    # Pick the best by valid RankIC (never by test).
    best = max(best_models, key=lambda item: (item[2] if item[2] is not None else -9))
    summary["best_by_valid_rank_ic"] = {
        "model": best[0],
        "feature_group": best[1],
        "valid_rank_ic": best[2],
        "test_rank_ic": best[3],
    }
    (out_dir / "route1_baseline.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
