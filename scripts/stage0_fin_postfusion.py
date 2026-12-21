# -*- coding: utf-8 -*-
"""PPT slide-13 post-fusion check: f_in (KiT stats + recent gap/volume) + f_ext (text)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

BASE = Path("/cold_disk/gaolinfei/pulse-stock")
sys.path.insert(0, str(BASE))
sys.path.insert(0, str(BASE / "code/amis/scripts"))
from remote_abc_fusion import load_frame, ranks, select_alpha  # noqa: E402
from remote_step4_route1 import eval_prob  # noqa: E402
from stage0_baseline_metrics import evaluate_scores, prepare_features  # noqa: E402


def fit_eval(train, test, cols, alpha):
    xt = prepare_features(train, cols)[0]
    xe = prepare_features(test, cols)[0]
    med = xt.median(numeric_only=True).fillna(0.0)
    xt = xt.fillna(med); xe = xe.fillna(med)
    mu = xt.mean(0); sd = xt.std(axis=0); sd[sd == 0] = 1.0
    xt = (xt - mu) / sd; xe = (xe - mu) / sd
    m = Ridge(alpha=alpha).fit(xt, train["label_fwd_40bar_ret"])
    return m, m.predict(xe)


def main():
    frame = load_frame()
    train = frame[frame["split"] == "train"].copy()
    valid = frame[frame["split"] == "valid"].copy()
    test = frame[frame["split"] == "test"].copy()
    fin = ["kit_ret_mean", "kit_ret_std", "kit_p_up", "kit_q05", "kit_q50", "kit_q95", "kit_realized_vol",
           "kit_q_spread", "kit_q_skew_proxy", "intraday_gap", "m30_volume_ratio", "m30_ret_5bar"]
    fext = ["S_ext_model", "I_ext_model", "D_ext_model", "text_n_model", "text_model_coverage"]
    allc = fin + fext
    alpha = select_alpha(train, valid, allc)
    _, pt = fit_eval(train, test, allc, alpha)
    full = eval_prob(test, pt)
    # rolling: same fold structure as route1; tune alpha on last train window, fit earlier,
    # then refit on all training windows for the test fold
    dates = sorted(frame["anchor_date"].unique())
    results = []
    folds = []
    for start in range(12, len(dates), 3):
        tr_dates = dates[:start - 1]; te_dates = dates[start:start + 3]
        tr = frame[frame["anchor_date"].isin(tr_dates)]
        te = frame[frame["anchor_date"].isin(te_dates)]
        if len(tr) < 200 or te.empty:
            continue
        # inner: last training date as validation, fit earlier
        inner_val_date = tr_dates[-1]
        inner_tr = tr[tr["anchor_date"] < inner_val_date]
        inner_va = tr[tr["anchor_date"] == inner_val_date]
        a = select_alpha(inner_tr, inner_va, allc)
        _, pe = fit_eval(tr, te, allc, a)
        d = te.copy(); d["_pred"] = pe
        results.append(d)
        folds.append({"train": [str(x) for x in tr_dates], "test": [str(x) for x in te_dates], "alpha": a})
    rolling = eval_prob(pd.concat(results, ignore_index=True), pd.concat(results, ignore_index=True)["_pred"].to_numpy(float))
    out = {"features": {"f_in": fin, "f_ext": fext, "n_fin": len(fin), "n_fext": len(fext)},
           "full_test": full, "folds": folds, "rolling": rolling,
           "rows": {"train": len(train), "valid": len(valid), "test": len(test)}}
    p = BASE / "data/stage0_full/dataset_model/step4_fin_postfusion.json"
    p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"full_test": {k: full.get(k) for k in ("rank_ic_mean", "rank_ic_ir", "auc", "brier")},
                      "rolling": {k: rolling.get(k) for k in ("rows", "windows", "rank_ic_mean", "rank_ic_ir", "auc", "brier")},
                      "out": str(p)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
