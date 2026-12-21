import json
import sys
from pathlib import Path

import joblib
import pandas as pd
from sklearn.linear_model import Ridge

BASE = Path("/cold_disk/gaolinfei/pulse-stock")
sys.path.insert(0, str(BASE / "code/amis/scripts"))
from stage0_baseline_metrics import prepare_features  # noqa: E402

summary = json.loads((BASE / "data/stage0_full/dataset_model/route1_kit_fusion.json").read_text(encoding="utf-8"))
chosen = summary["best_by_valid_rank_ic"]
group = chosen["feature_group"]
alpha = summary["ridge"][group]["alpha"]

frame = pd.read_csv(BASE / "data/stage0_full/dataset_model/stage0_samples.csv", dtype={"stock_code": str})
stats = pd.read_csv(BASE / "data/stage0_full/dataset_model/kit_stats/kit_stats.csv", dtype={"stock_code": str})
frame["anchor_date"] = frame["anchor_date"].astype(str)
stats["anchor_date"] = stats["anchor_date"].astype(str)
frame = frame.merge(stats[["stock_code", "anchor_date", "kit_ret_mean", "kit_ret_std", "kit_p_up",
                           "kit_q05", "kit_q50", "kit_q95", "kit_realized_vol", "kit_n_paths", "kit_steps"]],
                    on=["stock_code", "anchor_date"], how="inner", validate="one_to_one")
train = frame[frame["split"] == "train"].copy()
valid = frame[frame["split"] == "valid"].copy()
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
cols = groups[group]
train_raw, cols = prepare_features(train, cols)
valid_raw, _ = prepare_features(valid, cols)
medians = train_raw.median(numeric_only=True).fillna(0.0)
xtr = train_raw.fillna(medians)
xva = valid_raw.fillna(medians)
mean = xtr.mean()
std = xtr.std().replace(0, 1.0)
xtr = (xtr - mean) / std
xva = (xva - mean) / std
model = Ridge(alpha=alpha)
model.fit(pd.concat([xtr, xva]), pd.concat([train["label_fwd_40bar_ret"], valid["label_fwd_40bar_ret"]]))
artifact = {
    "model": model,
    "feature_group": group,
    "features": cols,
    "medians": medians.to_dict(),
    "mean": mean.to_dict(),
    "std": std.to_dict(),
    "alpha": alpha,
    "source": "route1_kit_fusion (187 matched stocks, 5-day non-overlapping anchors, K=8/S=4)",
    "valid_rank_ic": chosen["valid_rank_ic"],
    "test_rank_ic": chosen["test_rank_ic"],
}
out = BASE / "data/stage0_full/dataset_model/route1_final_model.joblib"
joblib.dump(artifact, out)
print(json.dumps({"out": str(out), "feature_group": group, "alpha": alpha, "n_features": len(cols), "valid_rank_ic": chosen["valid_rank_ic"], "test_rank_ic": chosen["test_rank_ic"]}, ensure_ascii=False, indent=2))
