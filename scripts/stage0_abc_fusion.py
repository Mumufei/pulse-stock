# -*- coding: utf-8 -*-
"""ABC experiment on the strict 5,798-row subset.

A: event-type composition + entropy (R/T) and quantile-shape proxies (K).
B: market gate (7 compressed market group scores) -> weights for R/T/K.
C: OOF-learned static weights for R/T/K, shrunk toward equal.
Train-only base models; valid alpha / early stop / shrinkage; test only final.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

BASE = Path("/cold_disk/gaolinfei/pulse-stock")
sys.path.insert(0, str(BASE / "code/amis/scripts"))
from stage0_baseline_metrics import evaluate_scores, prepare_features  # noqa: E402

torch.set_num_threads(8)
EVENT_TYPES = ["EARNINGS", "ORDER_CONTRACT", "CAPEX_CAPACITY", "FINANCING", "SHAREHOLDER",
               "DIVIDEND_BUYBACK", "REGULATION_RISK", "POLICY_INDUSTRY", "RESEARCH_RATING", "OTHER"]


def load_frame():
    frame = pd.read_csv(BASE / "data/stage0_full/dataset_model/stage0_samples.csv", dtype={"stock_code": str})
    kit = pd.read_csv(BASE / "data/stage0_full/dataset_model/kit_stats/kit_stats.csv", dtype={"stock_code": str})
    ev = pd.read_csv(BASE / "data/stage0_full/dataset_model/text_event_features.csv", dtype={"stock_code": str})
    for x in (frame, kit, ev):
        x["anchor_date"] = x["anchor_date"].astype(str)
    ev = ev.drop(columns=[c for c in ev.columns if c.endswith("_event_n") or c == "anchor_date"] if False else [c for c in ev.columns if c.endswith("_event_n")], errors="ignore")
    frame = frame.merge(kit[["stock_code", "anchor_date", "kit_ret_mean", "kit_ret_std", "kit_p_up",
                             "kit_q05", "kit_q50", "kit_q95", "kit_realized_vol"]],
                        on=["stock_code", "anchor_date"], how="inner", validate="one_to_one")
    frame = frame.merge(ev, on=["stock_code", "anchor_date"], how="left", validate="one_to_one")
    frame["kit_q_spread"] = frame["kit_q95"] - frame["kit_q05"]
    frame["kit_q_skew_proxy"] = frame["kit_q50"] - frame["kit_ret_mean"]
    frame["kit_q_upper"] = frame["kit_q95"] - frame["kit_q50"]
    frame["kit_q_lower"] = frame["kit_q50"] - frame["kit_q05"]
    return frame


def blocks(frame):
    base = {
        "R": ["S_ext_rule", "I_ext_rule", "D_ext_rule", "text_n_used", "text_n_window", "bull_ratio_rule", "text_weight_sum"],
        "T": ["S_ext_model", "I_ext_model", "D_ext_model", "text_n_model", "bull_ratio_model", "text_model_coverage"],
        "K": ["kit_ret_mean", "kit_ret_std", "kit_p_up", "kit_q05", "kit_q50", "kit_q95", "kit_realized_vol"],
        "M": [c for c in frame.columns if c.startswith(("m30_", "intraday_", "d_"))] + ["z_in_proxy"],
    }
    rule_ev = [f"rule_event_{e}" for e in EVENT_TYPES] + ["rule_event_entropy"]
    model_ev = [f"model_event_{e}" for e in EVENT_TYPES] + ["model_event_entropy"]
    kit_shape = ["kit_q_spread", "kit_q_skew_proxy", "kit_q_upper", "kit_q_lower"]
    a = {"R": base["R"] + rule_ev, "T": base["T"] + model_ev, "K": base["K"] + kit_shape, "M": base["M"]}
    return base, a


def prep(train, valid, test, cols):
    def arr(df):
        return df[cols].apply(pd.to_numeric, errors="coerce")
    xt, xv, xe = arr(train), arr(valid), arr(test)
    med = xt.median().fillna(0.0)
    xt = xt.fillna(med); xv = xv.fillna(med); xe = xe.fillna(med)
    mu = xt.mean(0); sd = xt.std(axis=0); sd[sd == 0] = 1.0
    return ((xt - mu) / sd).to_numpy(float), ((xv - mu) / sd).to_numpy(float), ((xe - mu) / sd).to_numpy(float)


def select_alpha(train, valid, cols):
    xt, xv, _ = prep(train, valid, valid, cols)
    y = train["label_fwd_40bar_ret"]
    best = None
    for alpha in (0.01, 0.1, 1.0, 10.0, 100.0):
        m = Ridge(alpha=alpha).fit(xt, y)
        met = evaluate_scores(valid.assign(_pred=m.predict(xv)), "_pred")
        key = met.get("rank_ic_mean")
        if key is None: key = -9
        if best is None or key > best[0]: best = (key, alpha)
    return best[1]


def fit_predict(train_df, target_df, cols, alpha):
    xt = prepare_features(train_df, cols)[0]
    xe = prepare_features(target_df, cols)[0]
    med = xt.median(numeric_only=True).fillna(0.0)
    xt = xt.fillna(med); xe = xe.fillna(med)
    mu = xt.mean(); sd = xt.std(); sd[sd == 0] = 1.0
    xt = (xt - mu) / sd; xe = (xe - mu) / sd
    model = Ridge(alpha=alpha).fit(xt, train_df["label_fwd_40bar_ret"])
    return model, model.predict(xe)


def oof_predict(train, cols, alpha):
    dates = sorted(train["anchor_date"].unique())
    chunks = [list(x) for x in np.array_split(dates, 5)]
    oof = np.full(len(train), np.nan)
    for chunk in chunks[1:]:
        first_test = min(chunk)
        tr = train[train["anchor_date"] < first_test]
        te = train[train["anchor_date"].isin(chunk)]
        if len(tr) < 100 or len(te) == 0:
            continue
        _, pred = fit_predict(tr, te, cols, alpha)
        oof[train.index.get_indexer(te.index)] = pred
    return oof


def market_groups(train, valid, test, mcols):
    xt, xv, xe = prep(train, valid, test, mcols)
    groups = {
        "trend_30m": ["m30_ret_5bar", "m30_ret_20bar", "m30_ret_60bar", "m30_ma5_gap", "m30_ma20_gap",
                      "m30_ma60_gap", "m30_boll_pos", "m30_dif_norm", "m30_dea_norm", "m30_macd_norm"],
        "trend_daily": ["d_ret_1d", "d_ret_5d", "d_ret_20d", "d_ret_60d", "d_ma5_gap", "d_ma20_gap",
                        "d_ma60_gap", "d_boll_pos", "d_dif_norm", "d_dea_norm", "d_macd_norm"],
        "oscillator": ["m30_rsi6", "m30_rsi12", "m30_rsi24", "d_rsi6", "d_rsi12", "d_rsi24"],
        "volatility": ["m30_amplitude", "m30_vol_20bar", "intraday_day_range", "d_vol20_ann",
                       "d_max_dd_60d", "d_sigma_vol_20d"],
        "liquidity": ["m30_volume_ratio", "d_turnover_5d"],
        "intraday": ["m30_change_pct", "intraday_gap", "intraday_morning_ret"],
        "regime": ["z_in_proxy", "d_mu_ret_20d", "d_p_up_20d", "m30_up_ratio_20bar", "d_up_ratio_20d"],
    }
    idx = {c: i for i, c in enumerate(mcols)}
    vs = []
    for gc in groups.values():
        ids = [idx[c] for c in gc]
        pc = PCA(n_components=1, random_state=42).fit(xt[:, ids])
        vs.append((pc.transform(xt[:, ids])[:, 0], pc.transform(xv[:, ids])[:, 0], pc.transform(xe[:, ids])[:, 0]))
    Xtr = np.column_stack([v[0] for v in vs]); Xva = np.column_stack([v[1] for v in vs]); Xte = np.column_stack([v[2] for v in vs])
    sc = StandardScaler().fit(Xtr)
    return sc.transform(Xtr), sc.transform(Xva), sc.transform(Xte)


def ranks(frame, pred):
    return frame.assign(_r=pred).groupby("anchor_date")["_r"].rank(pct=True).to_numpy()


def eval_weights(valid, test, rv, rt, wv, wt):
    sv = (np.asarray(wv) * rv).sum(1); st = (np.asarray(wt) * rt).sum(1)
    return {"valid": evaluate_scores(valid.assign(_pred=sv), "_pred"),
            "test": evaluate_scores(test.assign(_pred=st), "_pred")}


class Gate(nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = nn.Linear(7, 3)
        nn.init.zeros_(self.lin.weight); nn.init.zeros_(self.lin.bias)

    def forward(self, m):
        return torch.softmax(self.lin(m), dim=1)


def fit_gate(m_oof, r_oof, y_oof, m_valid, r_valid, y_valid, m_test, r_test, y_test):
    # 5-seed averaging; valid for early stopping; test untouched
    yz = (y_oof - y_oof.mean()) / (y_oof.std() + 1e-12)
    yvz = (y_valid - y_valid.mean()) / (y_valid.std() + 1e-12)
    ytz = (y_test - y_test.mean()) / (y_test.std() + 1e-12)
    wv_all, wt_all = [], []
    for seed in (0, 1, 2, 3, 4):
        torch.manual_seed(seed)
        model = Gate(); opt = torch.optim.AdamW(model.parameters(), lr=2e-2, weight_decay=1e-2)
        loss_fn = nn.MSELoss()
        m = torch.tensor(m_oof, dtype=torch.float32); r = torch.tensor(r_oof, dtype=torch.float32); y = torch.tensor(yz, dtype=torch.float32)
        mv = torch.tensor(m_valid, dtype=torch.float32); rv = torch.tensor(r_valid, dtype=torch.float32)
        mt = torch.tensor(m_test, dtype=torch.float32); rt = torch.tensor(r_test, dtype=torch.float32)
        best = float("inf"); state = None; bad = 0
        for epoch in range(250):
            model.train(); idx = torch.randperm(len(m))
            for s in range(0, len(idx), 256):
                b = idx[s:s+256]
                opt.zero_grad(); score = (model(m[b]) * r[b]).sum(1)
                loss = loss_fn(score, y[b]); loss.backward(); opt.step()
            model.eval()
            with torch.no_grad(): pv = (model(mv) * rv).sum(1).numpy()
            vl = float(np.mean((pv - yvz) ** 2))
            if vl < best - 1e-7:
                best = vl; bad = 0; state = {k: v.clone() for k, v in model.state_dict().items()}
            else:
                bad += 1
                if bad >= 15: break
        model.load_state_dict(state); model.eval()
        with torch.no_grad():
            wv_all.append(model(mv).numpy()); wt_all.append(model(mt).numpy())
    return np.mean(wv_all, 0), np.mean(wt_all, 0)


def main():
    frame = load_frame()
    base_blocks, a_blocks = blocks(frame)
    train = frame[frame["split"] == "train"].copy(); valid = frame[frame["split"] == "valid"].copy(); test = frame[frame["split"] == "test"].copy()
    Mtr, Mva, Mte = market_groups(train, valid, test, base_blocks["M"])
    summary = {"rows": {"train": len(train), "valid": len(valid), "test": len(test)}, "features": {}, "combos": {}}
    for feat_name, bl in (("base", base_blocks), ("A", a_blocks)):
        ranks_v, ranks_t, oof = {}, {}, {}
        feature_meta = {}
        for mod in ("R", "T", "K"):
            cols = bl[mod]
            alpha = select_alpha(train, valid, cols)
            model, pv = fit_predict(train, valid, cols, alpha)
            _, pt = fit_predict(train, test, cols, alpha)
            oof[mod] = oof_predict(train, cols, alpha)
            ranks_v[mod] = ranks(valid, pv); ranks_t[mod] = ranks(test, pt)
            feature_meta[mod] = {"n_cols": len(cols), "alpha": alpha,
                                 "valid": evaluate_scores(valid.assign(_pred=pv), "_pred"),
                                 "test": evaluate_scores(test.assign(_pred=pt), "_pred")}
        summary["features"][feat_name] = {m: {"n_cols": x["n_cols"], "alpha": x["alpha"],
                                              "valid": x["valid"].get("rank_ic_mean"), "test": x["test"].get("rank_ic_mean")}
                                          for m, x in feature_meta.items()}
        rv = np.column_stack([ranks_v[m] for m in ("R", "T", "K")])
        rt = np.column_stack([ranks_t[m] for m in ("R", "T", "K")])
        # C: OOF static weights + shrinkage chosen on valid
        mask = np.isfinite(oof["R"])
        oof_df = train.loc[mask]
        Xo = np.column_stack([ranks(oof_df.assign(_pred=oof[m][mask]), oof[m][mask]) for m in ("R", "T", "K")])
        yo = oof_df["label_fwd_40bar_ret"].to_numpy(float)
        meta = Ridge(alpha=1.0, positive=True, fit_intercept=True).fit(Xo, yo)
        wc = np.maximum(meta.coef_, 0.0); wc = wc / wc.sum() if wc.sum() > 0 else np.ones(3) / 3
        best_c = None
        for lam in (0.0, 0.25, 0.5, 0.75, 1.0):
            w = lam * wc + (1 - lam) * np.ones(3) / 3
            met = eval_weights(valid, test, rv, rt, np.tile(w, (len(valid), 1)), np.tile(w, (len(test), 1)))
            if best_c is None or (met["valid"].get("rank_ic_mean") or -9) > (best_c["valid"].get("rank_ic_mean") or -9):
                best_c = {**met, "lambda": lam, "w": w}
        # B: gate learned on OOF; early stop valid
        m_oof = Mtr[mask]
        yv = valid["label_fwd_40bar_ret"].to_numpy(float); yt = test["label_fwd_40bar_ret"].to_numpy(float)
        gv, gt = fit_gate(m_oof, Xo, yo, Mva, rv, yv, Mte, rt, yt)
        combos = {}
        eq = np.ones(3) / 3
        combos["000"] = eval_weights(valid, test, rv, rt, np.tile(eq, (len(valid), 1)), np.tile(eq, (len(test), 1)))
        combos["001"] = eval_weights(valid, test, rv, rt, np.tile(best_c["w"], (len(valid), 1)), np.tile(best_c["w"], (len(test), 1)))
        combos["010"] = eval_weights(valid, test, rv, rt, gv, gt)
        best_bc = None
        for lam in (0.0, 0.25, 0.5, 0.75, 1.0):
            wv = lam * gv + (1 - lam) * np.tile(best_c["w"], (len(valid), 1))
            wt = lam * gt + (1 - lam) * np.tile(best_c["w"], (len(test), 1))
            met = eval_weights(valid, test, rv, rt, wv, wt)
            if best_bc is None or (met["valid"].get("rank_ic_mean") or -9) > (best_bc["valid"].get("rank_ic_mean") or -9):
                best_bc = {**met, "lambda": lam}
        combos["011"] = best_bc
        summary["combos"][feat_name] = {k: {"valid": v["valid"].get("rank_ic_mean"), "test": v["test"].get("rank_ic_mean")}
                                        for k, v in combos.items()}
        summary["features"][feat_name]["C"] = {"w": wc.tolist(), "lambda": best_c["lambda"]}
        summary["features"][feat_name]["B"] = {"w_valid_mean": gv.mean(0).tolist(), "w_test_mean": gt.mean(0).tolist()}
        print(json.dumps({"feat": feat_name, "single": {m: {"test": summary["features"][feat_name][m]["test"]} for m in ("R", "T", "K")},
                          "C": summary["features"][feat_name]["C"],
                          "B": summary["features"][feat_name]["B"],
                          "combos": summary["combos"][feat_name]}, ensure_ascii=False), flush=True)
    out = BASE / "data/stage0_full/dataset_model/abc_ablation.json"
    out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"out": str(out)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
