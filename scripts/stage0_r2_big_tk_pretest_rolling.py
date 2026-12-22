# -*- coding: utf-8 -*-
"""Small-weight R2(small rule-LoRA) + (T+K formula) validation on 300/K16."""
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


def load():
    d = pd.read_csv(DM / "stage0_samples.csv", dtype={"stock_code": str})
    k = pd.read_csv(DM / "kit_stats_k16q25_300.csv", dtype={"stock_code": str})
    r2 = pd.read_csv(DM / "text_r2_big_features_300.csv", dtype={"stock_code": str})
    for x in (d, k, r2):
        x["anchor_date"] = x["anchor_date"].astype(str)
    k = k.drop(columns=["split"])
    f = d.merge(k, on=["stock_code", "anchor_date"], how="inner", validate="one_to_one")
    f = f.merge(r2, on=["stock_code", "anchor_date"], how="left", validate="one_to_one")
    return f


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


def pred(tr, te, cols, alpha):
    xt = prepare_features(tr, cols)[0]; xe = prepare_features(te, cols)[0]
    med = xt.median(numeric_only=True).fillna(0.0); xt = xt.fillna(med); xe = xe.fillna(med)
    mu = xt.mean(); sd = xt.std(axis=0); sd[sd == 0] = 1.0
    xt = (xt - mu) / sd; xe = (xe - mu) / sd
    m = Ridge(alpha=alpha).fit(xt, tr["label_fwd_40bar_ret"])
    return m.predict(xe)


def formula_p(te, med):
    ret = te["kit_ret_mean"].to_numpy(float); rv = te["kit_realized_vol"].to_numpy(float); pup = te["kit_p_up"].to_numpy(float)
    s = te["S_ext_model"].fillna(0).to_numpy(float); i = te["I_ext_model"].fillna(0).to_numpy(float); d = te["D_ext_model"].fillna(0).to_numpy(float)
    z_in = 1.5 * ret / (rv * np.sqrt(40.0) + 1e-9) + 2.0 * (pup - 0.5)
    z_ext = 0.8 * s * i / (1.0 + d)
    gate = 1.0 / (1.0 + np.maximum(0.0, rv / (med + 1e-12) - 1.0))
    p = 1.0 / (1.0 + np.exp(-np.clip(gate * (z_in + z_ext), -8, 8)))
    return p


def rk(df, pred):
    return df.assign(_r=pred).groupby("anchor_date")["_r"].rank(pct=True).to_numpy()


def ev(df, p):
    m = evaluate_scores(df.assign(_pred=p), "_pred")
    return {k: m.get(k) for k in ("n", "n_dates", "rank_ic_mean", "rank_ic_ir", "rank_ic_positive_ratio", "pooled_rank_ic", "direction_accuracy", "auc")}


def main():
    f = load()
    tr = f[f["split"] == "train"].copy(); va = f[f["split"] == "valid"].copy(); te = f[f["split"] == "test"].copy()
    cols = ["S_ext_r2", "I_ext_r2", "D_ext_r2", "bull_ratio_r2", "text_n_r2", "text_coverage_r2"]
    alpha = select_alpha(tr, va, cols)
    pv = pred(tr, va, cols, alpha); pt = pred(tr, te, cols, alpha)
    med = float(tr["kit_realized_vol"].median())
    ppv = formula_p(va, med); ppt = formula_p(te, med)
    rk_r2_v = rk(va, pv); rk_p_v = rk(va, ppv)
    rk_r2_t = rk(te, pt); rk_p_t = rk(te, ppt)
    dates = sorted(f["anchor_date"].unique()); rolls = []
    for start in (12, 15, 18):
        trd = dates[:start - 1]; ted = dates[start:start + 3]
        trr = f[f["anchor_date"].isin(trd)]; tee = f[f["anchor_date"].isin(ted)]
        rpr = pred(trr, tee, cols, alpha)
        ppr = formula_p(tee, float(trr["kit_realized_vol"].median()))
        d = tee.copy(); d["r2_rank"] = rk(tee, rpr); d["tk_rank"] = rk(tee, ppr); rolls.append(d)
    rdf = pd.concat(rolls, ignore_index=True)
    ws = [0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50]
    rows = []
    for w in ws:
        vs = w * rk_r2_v + (1 - w) * rk_p_v
        ts = w * rk_r2_t + (1 - w) * rk_p_t
        rs = w * rdf["r2_rank"].to_numpy(float) + (1 - w) * rdf["tk_rank"].to_numpy(float)
        rows.append({"w_R2": w, "w_TK": round(1 - w, 2), "valid": ev(va, vs), "test": ev(te, ts), "rolling": ev(rdf, rs)})
    best = max(rows, key=lambda r: (r["valid"].get("rank_ic_mean") or -9))
    out = {"alpha_R2": alpha, "R2_columns": cols,
           "R2_single_test": ev(te, pt), "TK_formula_test": ev(te, ppt), "rows": rows,
           "best_by_valid": best["w_R2"], "best": {"valid": best["valid"]["rank_ic_mean"], "test": best["test"]["rank_ic_mean"], "rolling": best["rolling"]["rank_ic_mean"]}}
    p = DM / "r2_big_tk_weighted_pretest_rolling.json"; p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"alpha": alpha, "best_valid_w": best["w_R2"], "best": out["best"], "R2_single_test": out["R2_single_test"]["rank_ic_mean"]}, ensure_ascii=False, indent=2))
    for r in rows:
        print("W", r["w_R2"], "valid", round(r["valid"]["rank_ic_mean"], 4), "test", round(r["test"]["rank_ic_mean"], 4), "roll", round(r["rolling"]["rank_ic_mean"], 4))


if __name__ == "__main__":
    main()



