# -*- coding: utf-8 -*-
"""Fair comparison: decision-level rank fusion vs three-stage fusion.

Controlled setup:
- same rows: 187-stock / 5-day non-overlapping subset
- same split: train 2,433 / valid 1,496 / test 1,869
- same training data: only train; valid for alpha selection / early stopping; test untouched
- same modality set in each comparison:
    A) R+T+K only
    B) M+R+T+K
- same feature representation in each comparison:
    raw features, or train-fitted PCA representation
- decision-level rank fusion uses one train-only Ridge per modality;
  three-stage uses PCA (optional) -> projection -> learned gate -> post-fusion MLP.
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


def load_frame():
    frame = pd.read_csv(BASE / "data/stage0_full/dataset_model/stage0_samples.csv", dtype={"stock_code": str})
    stats = pd.read_csv(BASE / "data/stage0_full/dataset_model/kit_stats/kit_stats.csv", dtype={"stock_code": str})
    frame["anchor_date"] = frame["anchor_date"].astype(str)
    stats["anchor_date"] = stats["anchor_date"].astype(str)
    frame = frame.merge(stats[["stock_code", "anchor_date", "kit_ret_mean", "kit_ret_std", "kit_p_up",
                                "kit_q05", "kit_q50", "kit_q95", "kit_realized_vol", "kit_n_paths", "kit_steps"]],
                        on=["stock_code", "anchor_date"], how="inner", validate="one_to_one")
    return frame


def blocks(frame):
    return {
        "M": [c for c in frame.columns if c.startswith(("m30_", "intraday_", "d_"))] + ["z_in_proxy"],
        "R": ["S_ext_rule", "I_ext_rule", "D_ext_rule", "text_n_used", "text_n_window", "bull_ratio_rule", "text_weight_sum"],
        "T": ["S_ext_model", "I_ext_model", "D_ext_model", "text_n_model", "bull_ratio_model", "text_model_coverage"],
        "K": ["kit_ret_mean", "kit_ret_std", "kit_p_up", "kit_q05", "kit_q50", "kit_q95", "kit_realized_vol"],
    }


def ridge_train_only(train, valid, test, cols):
    xt, cols = prepare_features(train, cols)
    xv, _ = prepare_features(valid, cols)
    xe, _ = prepare_features(test, cols)
    med = xt.median(numeric_only=True).fillna(0.0)
    xt = xt.fillna(med).to_numpy(float); xv = xv.fillna(med).to_numpy(float); xe = xe.fillna(med).to_numpy(float)
    mu = xt.mean(0); sd = xt.std(0); sd[sd == 0] = 1.0
    xt = (xt - mu) / sd; xv = (xv - mu) / sd; xe = (xe - mu) / sd
    yt = train["label_fwd_40bar_ret"].to_numpy(float)
    best = None
    for alpha in (0.01, 0.1, 1.0, 10.0, 100.0):
        m = Ridge(alpha=alpha).fit(xt, yt)
        pv = m.predict(xv)
        met = evaluate_scores(valid.assign(_pred=pv), "_pred")
        key = met.get("rank_ic_mean")
        if key is None: key = -9
        if best is None or key > best[0]:
            best = (key, alpha, m)
    _, alpha, model = best
    pv = model.predict(xv); pe = model.predict(xe)
    return {
        "alpha": alpha,
        "valid": evaluate_scores(valid.assign(_pred=pv), "_pred"),
        "test": evaluate_scores(test.assign(_pred=pe), "_pred"),
        "valid_pred": pv, "test_pred": pe,
    }


def rank_avg(valid, test, preds):
    rv = sum(valid.assign(_r=p["valid_pred"]).groupby("anchor_date")["_r"].rank(pct=True).to_numpy() for p in preds)
    rt = sum(test.assign(_r=p["test_pred"]).groupby("anchor_date")["_r"].rank(pct=True).to_numpy() for p in preds)
    return {
        "valid": evaluate_scores(valid.assign(_pred=rv), "_pred"),
        "test": evaluate_scores(test.assign(_pred=rt), "_pred"),
    }


def make_compressed(train, valid, test, blocks_, keys, use_pca, pca_dims):
    out = []
    for key in keys:
        xt = train[blocks_[key]].apply(pd.to_numeric, errors="coerce")
        xv = valid[blocks_[key]].apply(pd.to_numeric, errors="coerce")
        xe = test[blocks_[key]].apply(pd.to_numeric, errors="coerce")
        med = xt.median().fillna(0.0)
        xt = xt.fillna(med).to_numpy(float); xv = xv.fillna(med).to_numpy(float); xe = xe.fillna(med).to_numpy(float)
        sc = StandardScaler().fit(xt)
        xt = sc.transform(xt); xv = sc.transform(xv); xe = sc.transform(xe)
        if use_pca:
            n = min(int(pca_dims[key]), xt.shape[1], xt.shape[0] - 1)
            pc = PCA(n_components=n, random_state=42).fit(xt)
            xt = pc.transform(xt); xv = pc.transform(xv); xe = pc.transform(xe)
            sc2 = StandardScaler().fit(xt)
            xt = sc2.transform(xt); xv = sc2.transform(xv); xe = sc2.transform(xe)
        out.append((xt, xv, xe))
    return out


class ThreeStageAllGate(nn.Module):
    def __init__(self, dims, d=8, hidden=16, dropout=0.1):
        super().__init__()
        self.proj = nn.ModuleList([nn.Linear(int(dim), d) for dim in dims])
        gate_in = int(sum(dims))
        self.gate = nn.Sequential(nn.Linear(gate_in, 8), nn.ReLU(), nn.Linear(8, len(dims)))
        self.extract = nn.Sequential(
            nn.Linear(d, hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, d), nn.ReLU(),
        )
        self.head = nn.Linear(d, 1)

    def forward(self, xs):
        hs = [proj(x) for proj, x in zip(self.proj, xs)]
        w = torch.softmax(self.gate(torch.cat(xs, dim=1)), dim=1)
        fused = sum(w[:, i:i+1] * hs[i] for i in range(len(hs)))
        fused = self.extract(fused)
        return self.head(fused).squeeze(-1)


def train_three(train, valid, test, blocks_, keys, use_pca, pca_dims, seeds=(0, 1, 2, 3, 4)):
    comp = make_compressed(train, valid, test, blocks_, keys, use_pca, pca_dims)
    xs_tr = [torch.tensor(a, dtype=torch.float32) for a, _, _ in comp]
    xs_va = [torch.tensor(a, dtype=torch.float32) for _, a, _ in comp]
    xs_te = [torch.tensor(a, dtype=torch.float32) for _, _, a in comp]
    ytr_raw = train["label_fwd_40bar_ret"].to_numpy(float)
    yva_raw = valid["label_fwd_40bar_ret"].to_numpy(float)
    ytr = torch.tensor((ytr_raw - ytr_raw.mean()) / (ytr_raw.std() + 1e-12), dtype=torch.float32)
    dims = [x.shape[1] for x in xs_tr]
    preds_va = np.zeros((len(seeds), len(valid))); preds_te = np.zeros((len(seeds), len(test)))
    per_seed = []
    for si, seed in enumerate(seeds):
        torch.manual_seed(seed); np.random.seed(seed)
        model = ThreeStageAllGate(dims)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
        loss_fn = nn.MSELoss()
        n = len(ytr); best_loss = float("inf"); best_state = None; bad = 0
        for epoch in range(180):
            model.train(); idx = torch.randperm(n)
            for s in range(0, n, 256):
                b = idx[s:s+256]; opt.zero_grad()
                loss = loss_fn(model([x[b] for x in xs_tr]), ytr[b])
                loss.backward(); opt.step()
            model.eval()
            with torch.no_grad(): pv = model(xs_va).numpy()
            vl = float(np.mean((pv - yva_raw) ** 2))
            if vl < best_loss - 1e-7:
                best_loss = vl; bad = 0; best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            else:
                bad += 1
                if bad >= 20: break
        model.load_state_dict(best_state); model.eval()
        with torch.no_grad():
            pv = model(xs_va).numpy() * (ytr_raw.std() + 1e-12) + ytr_raw.mean()
            pt = model(xs_te).numpy() * (ytr_raw.std() + 1e-12) + ytr_raw.mean()
        preds_va[si] = pv; preds_te[si] = pt
        per_seed.append({"valid": evaluate_scores(valid.assign(_pred=pv), "_pred"),
                         "test": evaluate_scores(test.assign(_pred=pt), "_pred")})
    vm = evaluate_scores(valid.assign(_pred=preds_va.mean(0)), "_pred")
    tm = evaluate_scores(test.assign(_pred=preds_te.mean(0)), "_pred")
    return {
        "dims": dims, "valid": vm, "test": tm,
        "per_seed": per_seed,
        "seed_mean_valid_rank_ic": float(np.mean([x["valid"].get("rank_ic_mean") for x in per_seed])),
        "seed_mean_test_rank_ic": float(np.mean([x["test"].get("rank_ic_mean") for x in per_seed])),
    }


def main():
    frame = load_frame()
    blocks_ = blocks(frame)
    train = frame[frame["split"] == "train"].copy(); valid = frame[frame["split"] == "valid"].copy(); test = frame[frame["split"] == "test"].copy()
    pca_dims = {"M": 6, "R": 3, "T": 3, "K": 3}
    # mod columns for each set
    sets = {
        "RTK": ["R", "T", "K"],
        "MRTK": ["M", "R", "T", "K"],
    }
    summary = {
        "rows": {"train": len(train), "valid": len(valid), "test": len(test)},
        "protocol": "train-only fitting; valid alpha/early-stop; test untouched; 5 seeds for three-stage",
        "sets": {},
    }
    for set_name, keys in sets.items():
        entry = {"keys": keys, "single": {}, "rank": {}, "concat": {}, "three_stage": {}}
        # raw decision fusion / concat
        base_raw = {}
        for key in keys:
            r = ridge_train_only(train, valid, test, blocks_[key])
            base_raw[key] = r
            entry["single"][key] = {"valid": r["valid"], "test": r["test"]}
        entry["rank"]["raw"] = rank_avg(valid, test, [base_raw[k] for k in keys])
        # concat raw
        all_cols = sum([blocks_[k] for k in keys], [])
        entry["concat"]["raw"] = {k: v for k, v in ridge_train_only(train, valid, test, all_cols).items()
                                  if k not in ("valid_pred", "test_pred")}
        # PCA decision fusion / concat
        base_pca = {}
        for key in keys:
            # preprocess/PCA fit separately per modality; use train-only
            comp = make_compressed(train, valid, test, blocks_, [key], True, pca_dims)
            xt, xv, xe = comp[0]
            # fit Ridge with fixed alpha 1? select alpha on valid with same procedure
            # pack into temp frames? easier: use arrays and evaluate
            yt = train["label_fwd_40bar_ret"].to_numpy(float)
            best = None
            for alpha in (0.01, 0.1, 1.0, 10.0, 100.0):
                m = Ridge(alpha=alpha).fit(xt, yt); pv = m.predict(xv)
                met = evaluate_scores(valid.assign(_pred=pv), "_pred"); score = met.get("rank_ic_mean")
                if score is None: score = -9
                if best is None or score > best[0]: best = (score, alpha, m)
            _, alpha, m = best
            pv = m.predict(xv); pe = m.predict(xe)
            base_pca[key] = {"alpha": alpha, "valid": evaluate_scores(valid.assign(_pred=pv), "_pred"),
                             "test": evaluate_scores(test.assign(_pred=pe), "_pred"), "valid_pred": pv, "test_pred": pe}
        entry["rank"]["pca"] = rank_avg(valid, test, [base_pca[k] for k in keys])
        # PCA concat Ridge: concatenate compressed arrays
        comps = make_compressed(train, valid, test, blocks_, keys, True, pca_dims)
        xt = np.hstack([c[0] for c in comps]); xv = np.hstack([c[1] for c in comps]); xe = np.hstack([c[2] for c in comps])
        yt = train["label_fwd_40bar_ret"].to_numpy(float)
        best = None
        for alpha in (0.01, 0.1, 1.0, 10.0, 100.0):
            m = Ridge(alpha=alpha).fit(xt, yt); pv = m.predict(xv)
            met = evaluate_scores(valid.assign(_pred=pv), "_pred"); score = met.get("rank_ic_mean")
            if score is None: score = -9
            if best is None or score > best[0]: best = (score, alpha, m)
        _, alpha, m = best
        pv = m.predict(xv); pe = m.predict(xe)
        entry["concat"]["pca"] = {"alpha": alpha, "valid": evaluate_scores(valid.assign(_pred=pv), "_pred"),
                                  "test": evaluate_scores(test.assign(_pred=pe), "_pred")}
        # three-stage raw / PCA
        entry["three_stage"]["raw"] = train_three(train, valid, test, blocks_, keys, False, pca_dims)
        entry["three_stage"]["pca"] = train_three(train, valid, test, blocks_, keys, True, pca_dims)
        summary["sets"][set_name] = entry
        print(json.dumps({
            "set": set_name,
            "rank_raw": entry["rank"]["raw"]["test"].get("rank_ic_mean"),
            "rank_pca": entry["rank"]["pca"]["test"].get("rank_ic_mean"),
            "concat_raw": entry["concat"]["raw"]["test"].get("rank_ic_mean"),
            "concat_pca": entry["concat"]["pca"]["test"].get("rank_ic_mean"),
            "three_raw": entry["three_stage"]["raw"]["test"].get("rank_ic_mean"),
            "three_pca": entry["three_stage"]["pca"]["test"].get("rank_ic_mean"),
        }, ensure_ascii=False), flush=True)
    out = BASE / "data/stage0_full/dataset_model/fair_fusion_comparison.json"
    out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"out": str(out)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
