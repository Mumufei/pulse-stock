# -*- coding: utf-8 -*-
"""Test the user's idea: add R to the average-weight decision-level fusion with 300/K16."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

BASE = Path("/cold_disk/gaolinfei/pulse-stock")
DM = BASE / "data/stage0_full/dataset_model"
sys.path.insert(0, str(BASE / "code/amis/scripts"))
from stage0_baseline_metrics import evaluate_scores, prepare_features  # noqa: E402

EVENT_TYPES = ["EARNINGS", "ORDER_CONTRACT", "CAPEX_CAPACITY", "FINANCING", "SHAREHOLDER",
               "DIVIDEND_BUYBACK", "REGULATION_RISK", "POLICY_INDUSTRY", "RESEARCH_RATING", "OTHER"]


def load():
    d = pd.read_csv(DM / "stage0_samples.csv", dtype={"stock_code": str})
    k = pd.read_csv(DM / "kit_stats_k16q25_300.csv", dtype={"stock_code": str})
    e = pd.read_csv(DM / "text_event_features_300.csv", dtype={"stock_code": str})
    for x in (d, k, e):
        x["anchor_date"] = x["anchor_date"].astype(str)
    k = k.drop(columns=[c for c in ["split"] if c in k.columns])
    f = d.merge(k, on=["stock_code", "anchor_date"], how="inner", validate="one_to_one")
    f = f.merge(e, on=["stock_code", "anchor_date"], how="left", validate="one_to_one")
    return f


def blocks():
    R = ["S_ext_rule", "I_ext_rule", "D_ext_rule", "text_n_used", "text_n_window", "bull_ratio_rule", "text_weight_sum"]
    T = ["S_ext_model", "I_ext_model", "D_ext_model", "text_n_model", "bull_ratio_model", "text_model_coverage"]
    K7 = ["kit_ret_mean", "kit_ret_std", "kit_p_up", "kit_q05", "kit_q50", "kit_q95", "kit_realized_vol"]
    K9 = ["kit_ret_mean", "kit_ret_std", "kit_p_up", "kit_q05", "kit_q25", "kit_q50", "kit_q75", "kit_q95", "kit_realized_vol"]
    ev = [f"rule_event_{x}" for x in EVENT_TYPES] + ["rule_event_entropy"]
    return {"R": R + ev, "T": T, "K7": K7, "K9": K9}


def select_alpha(tr, va, cols):
    xt = prepare_features(tr, cols)[0]; xv = prepare_features(va, cols)[0]
    med = xt.median(numeric_only=True).fillna(0.0); xt = xt.fillna(med); xv = xv.fillna(med)
    mu = xt.mean(); sd = xt.std(axis=0); sd[sd == 0] = 1.0
    xt = (xt - mu) / sd; xv = (xv - mu) / sd
    y = tr["label_fwd_40bar_ret"]
    best = None
    for a in (0.01, 0.1, 1.0, 10.0, 100.0):
        m = Ridge(alpha=a).fit(xt, y)
        met = evaluate_scores(va.assign(_pred=m.predict(xv)), "_pred")
        key = met.get("rank_ic_mean") or -9
        if best is None or key > best[0]: best = (key, a)
    return best[1]


def fit_pred(tr, te, cols, alpha):
    xt = prepare_features(tr, cols)[0]; xe = prepare_features(te, cols)[0]
    med = xt.median(numeric_only=True).fillna(0.0); xt = xt.fillna(med); xe = xe.fillna(med)
    mu = xt.mean(); sd = xt.std(axis=0); sd[sd == 0] = 1.0
    xt = (xt - mu) / sd; xe = (xe - mu) / sd
    m = Ridge(alpha=alpha).fit(xt, tr["label_fwd_40bar_ret"])
    return m.predict(xe)


def rnk(df, pred):
    return df.assign(_r=pred).groupby("anchor_date")["_r"].rank(pct=True).to_numpy()


def ev(df, pred):
    m = evaluate_scores(df.assign(_pred=pred), "_pred")
    return {k: m.get(k) for k in ("n", "n_dates", "rank_ic_mean", "rank_ic_ir", "rank_ic_positive_ratio", "pooled_rank_ic", "direction_accuracy", "auc")}


def main():
    f = load()
    tr = f[f["split"] == "train"].copy(); va = f[f["split"] == "valid"].copy(); te = f[f["split"] == "test"].copy()
    b = blocks()
    # variants: R-only A + T + K7 (same base K as frozen baseline), and R-only A + T + K9 (adds q25/q75)
    for kname, kcols in (("K7", b["K7"]), ("K9", b["K9"])):
        cols = {"R": b["R"], "T": b["T"], "K": kcols}
        alphas = {m: select_alpha(tr, va, c) for m, c in cols.items()}
        pv = {m: fit_pred(tr, va, cols[m], alphas[m]) for m in cols}
        pt = {m: fit_pred(tr, te, cols[m], alphas[m]) for m in cols}
        rv = np.column_stack([rnk(va, pv[m]) for m in ("R", "T", "K")])
        rt = np.column_stack([rnk(te, pt[m]) for m in ("R", "T", "K")])
        pw = rt.mean(1); pvavg = rv.mean(1)
        # rolling with fixed alpha; fit on prior windows; 7 folds as full route1
        dates = sorted(f["anchor_date"].unique())
        rolls = []
        for start in range(12, len(dates), 3):
            trd = dates[:start - 1]; ted = dates[start:start + 3]
            trr = f[f["anchor_date"].isin(trd)]; tee = f[f["anchor_date"].isin(ted)]
            rr = []
            for m in ("R", "T", "K"):
                pred = fit_pred(trr, tee, cols[m], alphas[m])
                rr.append(rnk(tee, pred))
            d = tee.copy(); d["_pred"] = np.mean(rr, axis=0); rolls.append(d)
        rdf = pd.concat(rolls, ignore_index=True)
        out = {"k_variant": kname, "alphas": alphas,
               "single": {m: {"valid": ev(va, pv[m]), "test": ev(te, pt[m])} for m in ("R", "T", "K")},
               "equal_R_T_K": {"valid": ev(va, pvavg), "test": ev(te, pw), "rolling": ev(rdf, rdf["_pred"].to_numpy(float))}}
        p = DM / f"rtk_equal_k16_300_{kname}.json"
        p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps({"k": kname, "alphas": alphas,
                          "single_test": {m: out["single"][m]["test"]["rank_ic_mean"] for m in ("R", "T", "K")},
                          "equal": {k: {x: v.get(x) for x in ("rank_ic_mean", "rank_ic_ir", "auc")} for k, v in out["equal_R_T_K"].items() if k in ("valid", "test", "rolling")}}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
