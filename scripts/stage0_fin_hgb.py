# -*- coding: utf-8 -*-
"""PPT slide-13 f_in/f_ext post-fusion check with HistGradientBoosting."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

BASE = Path("/cold_disk/gaolinfei/pulse-stock")
sys.path.insert(0, str(BASE))
sys.path.insert(0, str(BASE / "code/amis/scripts"))
from remote_abc_fusion import load_frame  # noqa: E402
from remote_step4_route1 import eval_prob  # noqa: E402
from stage0_baseline_metrics import prepare_features  # noqa: E402


def fit_predict(train, target, cols):
    xt = prepare_features(train, cols)[0]
    xe = prepare_features(target, cols)[0]
    med = xt.median(numeric_only=True).fillna(0.0)
    xt = xt.fillna(med); xe = xe.fillna(med)
    m = HistGradientBoostingRegressor(max_iter=80, learning_rate=0.05, max_leaf_nodes=15,
                                      l2_regularization=1.0, random_state=42)
    m.fit(xt, train["label_fwd_40bar_ret"])
    return m.predict(xe)


def main():
    frame = load_frame()
    train = frame[frame["split"] == "train"]; valid = frame[frame["split"] == "valid"]; test = frame[frame["split"] == "test"]
    fin = ["kit_ret_mean", "kit_ret_std", "kit_p_up", "kit_q05", "kit_q50", "kit_q95", "kit_realized_vol",
           "kit_q_spread", "kit_q_skew_proxy", "intraday_gap", "m30_volume_ratio", "m30_ret_5bar"]
    fext = ["S_ext_model", "I_ext_model", "D_ext_model", "text_n_model", "text_model_coverage"]
    cols = fin + fext
    pt = fit_predict(train, test, cols)
    full = eval_prob(test, pt)
    dates = sorted(frame["anchor_date"].unique())
    rows = []
    for start in range(12, len(dates), 3):
        trd = dates[:start - 1]; ted = dates[start:start + 3]
        tr = frame[frame["anchor_date"].isin(trd)]; te = frame[frame["anchor_date"].isin(ted)]
        pe = fit_predict(tr, te, cols)
        d = te.copy(); d["_pred"] = pe; rows.append(d)
    rolling_df = pd.concat(rows, ignore_index=True)
    rolling = eval_prob(rolling_df, rolling_df["_pred"].to_numpy(float))
    out = {"features": cols, "full_test": full, "rolling": rolling,
           "rows": {"train": len(train), "valid": len(valid), "test": len(test)},
           "model": "HistGradientBoostingRegressor(max_iter=80, lr=.05, leaves=15, l2=1)"}
    p = BASE / "data/stage0_full/dataset_model/step4_fin_hgb.json"
    p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"full": {k: full.get(k) for k in ("rank_ic_mean", "rank_ic_ir", "auc")},
                      "rolling": {k: rolling.get(k) for k in ("rank_ic_mean", "rank_ic_ir", "auc")},
                      "out": str(p)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
