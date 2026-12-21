# -*- coding: utf-8 -*-
"""Platt calibration check for the Step 4 route-1 P_fusion (fit on valid, test untouched)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score

BASE = Path("/cold_disk/gaolinfei/pulse-stock")
sys.path.insert(0, str(BASE))
sys.path.insert(0, str(BASE / "code/amis/scripts"))
from remote_abc_fusion import load_frame  # noqa: E402
from remote_step4_route1 import eval_prob, formula_score  # noqa: E402


def main():
    frame = load_frame()
    train = frame[frame["split"] == "train"]
    valid = frame[frame["split"] == "valid"]
    test = frame[frame["split"] == "test"]
    med = float(train["kit_realized_vol"].median())
    pv, _ = formula_score(valid, "S_ext_model", "I_ext_model", "D_ext_model", med, mode="model")
    pt, _ = formula_score(test, "S_ext_model", "I_ext_model", "D_ext_model", med, mode="model")
    yv = valid["label_dir"].to_numpy(int); yt = test["label_dir"].to_numpy(int)
    # Platt calibration on valid logit; fit valid only
    eps = 1e-6
    zv = np.log(np.clip(pv, eps, 1 - eps) / (1 - np.clip(pv, eps, 1 - eps)))
    zt = np.log(np.clip(pt, eps, 1 - eps) / (1 - np.clip(pt, eps, 1 - eps)))
    lr = LogisticRegression(C=1.0, max_iter=1000).fit(zv.reshape(-1, 1), yv)
    pc = lr.predict_proba(zt.reshape(-1, 1))[:, 1]
    out = {
        "raw": {"valid_rankic": eval_prob(valid, pv).get("rank_ic_mean"),
                "test_rankic": eval_prob(test, pt).get("rank_ic_mean"),
                "valid_brier": eval_prob(valid, pv).get("brier"),
                "test_brier": eval_prob(test, pt).get("brier")},
        "platt": {"intercept": float(lr.intercept_[0]), "coef": float(lr.coef_[0][0]),
                  "valid_brier": float(brier_score_loss(yv, lr.predict_proba(zv.reshape(-1, 1))[:, 1])),
                  "test_brier": float(brier_score_loss(yt, pc)),
                  "test_auc": float(roc_auc_score(yt, pc)),
                  "mean_prob": float(np.mean(pc))},
    }
    out_path = BASE / "data/stage0_full/dataset_model/step4_route1_calibration.json"
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
