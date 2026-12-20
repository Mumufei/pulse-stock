# -*- coding: utf-8 -*-
"""Stage 0: evaluate simple baselines on the time-split modelling dataset."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score

STAGE0 = Path(__file__).resolve().parents[2] / "stage0"


def _spearman(a: pd.Series, b: pd.Series) -> float | None:
    if len(a) < 3:
        return None
    value = a.corr(b, method="spearman")
    return None if pd.isna(value) else float(value)


def evaluate_scores(frame: pd.DataFrame, score_col: str) -> dict:
    data = frame[["anchor_date", "label_fwd_40bar_ret", "label_dir", score_col]].dropna()
    if data.empty:
        return {"n": 0}
    daily_ic = []
    for _, group in data.groupby("anchor_date"):
        if group[score_col].nunique() < 2 or group["label_fwd_40bar_ret"].nunique() < 2:
            continue
        value = _spearman(group[score_col], group["label_fwd_40bar_ret"])
        if value is not None:
            daily_ic.append(value)
    ic_mean = float(np.mean(daily_ic)) if daily_ic else None
    ic_std = float(np.std(daily_ic, ddof=1)) if len(daily_ic) > 1 else None
    pooled = _spearman(data[score_col], data["label_fwd_40bar_ret"])
    predicted_up = data[score_col] > 0
    direction_acc = float((predicted_up == data["label_dir"].astype(bool)).mean())
    auc = None
    if data["label_dir"].nunique() > 1:
        auc = float(roc_auc_score(data["label_dir"], data[score_col]))
    return {
        "n": int(len(data)),
        "n_dates": int(data["anchor_date"].nunique()),
        "days_with_ic": len(daily_ic),
        "rank_ic_mean": round(ic_mean, 4) if ic_mean is not None else None,
        "rank_ic_std": round(ic_std, 4) if ic_std is not None else None,
        "rank_ic_ir": round(ic_mean / ic_std, 4) if ic_mean is not None and ic_std else None,
        "rank_ic_positive_ratio": round(float(np.mean(np.array(daily_ic) > 0)), 4) if daily_ic else None,
        "pooled_rank_ic": round(pooled, 4) if pooled is not None else None,
        "direction_accuracy": round(direction_acc, 4),
        "auc": round(auc, 4) if auc is not None else None,
    }


def prepare_features(frame: pd.DataFrame, columns: list[str]) -> tuple[pd.DataFrame, list[str]]:
    columns = [c for c in columns if c in frame.columns]
    data = frame[columns].copy()
    # drop features that are entirely missing
    keep = [c for c in data.columns if data[c].notna().any()]
    return data[keep], keep


def fit_ridge(train: pd.DataFrame, valid: pd.DataFrame, test: pd.DataFrame, feature_cols: list[str]):
    """Fit Ridge on train, choose alpha on valid, refit on train+valid, test."""
    x_train_raw, cols = prepare_features(train, feature_cols)
    x_valid_raw, _ = prepare_features(valid, cols)
    x_test_raw, _ = prepare_features(test, cols)
    medians = x_train_raw.median(numeric_only=True).fillna(0.0)
    x_train = x_train_raw.fillna(medians).to_numpy(dtype=float)
    x_valid = x_valid_raw.fillna(medians).to_numpy(dtype=float)
    x_test = x_test_raw.fillna(medians).to_numpy(dtype=float)
    mean = x_train.mean(axis=0)
    std = x_train.std(axis=0)
    std[std == 0] = 1.0
    x_train = (x_train - mean) / std
    x_valid = (x_valid - mean) / std
    x_test = (x_test - mean) / std
    y_train = train["label_fwd_40bar_ret"].to_numpy(dtype=float)
    y_valid = valid["label_fwd_40bar_ret"].to_numpy(dtype=float)

    best = None
    for alpha in (0.01, 0.1, 1.0, 10.0, 100.0):
        model = Ridge(alpha=alpha)
        model.fit(x_train, y_train)
        pred = model.predict(x_valid)
        tmp = valid.copy()
        tmp["_pred"] = pred
        metrics = evaluate_scores(tmp, "_pred")
        key = metrics.get("rank_ic_mean")
        if key is None:
            key = metrics.get("pooled_rank_ic") or -9
        if best is None or key > best[0]:
            best = (key, alpha, metrics, pred)
    _, alpha, valid_metrics, valid_pred = best
    # refit on train+valid for test-time baseline
    x_all = np.vstack([x_train, x_valid])
    y_all = np.concatenate([y_train, y_valid])
    model = Ridge(alpha=alpha)
    model.fit(x_all, y_all)
    test_pred = model.predict(x_test)
    test_tmp = test.copy()
    test_tmp["_pred"] = test_pred
    test_metrics = evaluate_scores(test_tmp, "_pred")
    return {"alpha": alpha, "features": cols, "valid": valid_metrics, "test": test_metrics}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default=str(STAGE0 / "dataset" / "stage0_samples.csv"))
    parser.add_argument("--out-dir", default=str(STAGE0 / "dataset"))
    args = parser.parse_args()
    frame = pd.read_csv(args.dataset)
    frame["anchor_date"] = frame["anchor_date"].astype(str)
    if not frame.empty:
        text_z = 0.8 * frame["S_ext_rule"].fillna(0) * frame["I_ext_rule"].fillna(0) / (1 + frame["D_ext_rule"].fillna(0))
        frame["csi_z_rule"] = frame["z_in_proxy"] + text_z
        frame["csi_rule"] = 100.0 / (1.0 + np.exp(-frame["csi_z_rule"].clip(-8, 8)))
    market_cols = [c for c in frame.columns if c.startswith(("m30_", "intraday_", "d_"))] + ["z_in_proxy"]
    text_cols = ["S_ext_rule", "I_ext_rule", "D_ext_rule", "text_n_used", "text_n_window", "bull_ratio_rule", "text_weight_sum"]
    both_cols = market_cols + text_cols

    summary = {
        "rows": int(len(frame)),
        "splits": {},
        "label": {},
        "text_coverage": {
            "anchors_with_rule_text": int((frame["text_n_used"] > 0).sum()) if not frame.empty else 0,
            "share_with_rule_text": round(float((frame["text_n_used"] > 0).mean()), 4) if not frame.empty else 0,
            "mean_text_n_used": round(float(frame["text_n_used"].mean()), 2) if not frame.empty else 0,
            "anchors_with_model_text": int((frame["text_n_model"] > 0).sum()) if not frame.empty and "text_n_model" in frame else 0,
        },
        "metrics": {},
        "ridge": {},
    }
    for split in ("train", "valid", "test"):
        part = frame[frame["split"] == split]
        summary["splits"][split] = {
            "rows": int(len(part)),
            "dates": [str(part["anchor_date"].min()), str(part["anchor_date"].max())] if not part.empty else [],
            "stocks": int(part["stock_code"].nunique()) if not part.empty else 0,
        }
        if not part.empty:
            summary["label"][split] = {
                "mean_fwd_ret": round(float(part["label_fwd_40bar_ret"].mean()), 5),
                "std_fwd_ret": round(float(part["label_fwd_40bar_ret"].std()), 5),
                "up_rate": round(float(part["label_dir"].mean()), 4),
                "mean_fwd_vol": round(float(part["label_fwd_40bar_vol"].mean()), 5),
            }
    for split in ("valid", "test"):
        part = frame[frame["split"] == split]
        summary["metrics"][split] = {
            "z_in_proxy": evaluate_scores(part, "z_in_proxy") if not part.empty else {},
            "rule_csi_z": evaluate_scores(part, "csi_z_rule") if not part.empty else {},
            "rule_text_only_z": evaluate_scores(part.assign(rule_text_only_z=part["csi_z_rule"] - part["z_in_proxy"]), "rule_text_only_z") if not part.empty else {},
        }
    train = frame[frame["split"] == "train"]
    valid = frame[frame["split"] == "valid"]
    test = frame[frame["split"] == "test"]
    if not train.empty and not valid.empty and not test.empty:
        summary["ridge"]["market_only"] = fit_ridge(train, valid, test, market_cols)
        summary["ridge"]["text_only"] = fit_ridge(train, valid, test, text_cols)
        summary["ridge"]["market_plus_text"] = fit_ridge(train, valid, test, both_cols)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "baseline_metrics.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = ["# Stage 0 baseline metrics", ""]
    lines.append(f"- rows: {summary['rows']}")
    lines.append(f"- splits: {json.dumps(summary['splits'], ensure_ascii=False)}")
    lines.append(f"- text coverage: {json.dumps(summary['text_coverage'], ensure_ascii=False)}")
    lines.append("")
    lines.append("## Rule-score baselines")
    lines.append("")
    lines.append("| split | score | n | RankIC mean | RankIC IR | pos IC ratio | pooled RankIC | direction acc | AUC |")
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for split in ("valid", "test"):
        for name in ("z_in_proxy", "rule_text_only_z", "rule_csi_z"):
            m = summary["metrics"].get(split, {}).get(name, {})
            lines.append(
                f"| {split} | {name} | {m.get('n','—')} | {m.get('rank_ic_mean','—')} | {m.get('rank_ic_ir','—')} | {m.get('rank_ic_positive_ratio','—')} | {m.get('pooled_rank_ic','—')} | {m.get('direction_accuracy','—')} | {m.get('auc','—')} |"
            )
    lines.append("")
    lines.append("## Ridge baselines")
    lines.append("")
    lines.append("| model | alpha | split | RankIC mean | RankIC IR | pooled RankIC | direction acc | AUC |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for name, result in summary["ridge"].items():
        for split in ("valid", "test"):
            m = result.get(split, {})
            lines.append(
                f"| {name} | {result.get('alpha')} | {split} | {m.get('rank_ic_mean','—')} | {m.get('rank_ic_ir','—')} | {m.get('pooled_rank_ic','—')} | {m.get('direction_accuracy','—')} | {m.get('auc','—')} |"
            )
    (out_dir / "baseline_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("saved", out_dir / "baseline_metrics.json")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
