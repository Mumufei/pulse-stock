# -*- coding: utf-8 -*-
"""Three-round pipeline: modality compression -> fusion -> post-fusion extraction.

All choices are fit on train; valid is used for early stopping / variant selection;
test is never used for tuning.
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
from sklearn.preprocessing import StandardScaler

BASE = Path("/cold_disk/gaolinfei/pulse-stock")
sys.path.insert(0, str(BASE / "code/amis/scripts"))
from stage0_baseline_metrics import evaluate_scores  # noqa: E402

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
    M = [c for c in frame.columns if c.startswith(("m30_", "intraday_", "d_"))] + ["z_in_proxy"]
    R = ["S_ext_rule", "I_ext_rule", "D_ext_rule", "text_n_used", "text_n_window", "bull_ratio_rule", "text_weight_sum"]
    T = ["S_ext_model", "I_ext_model", "D_ext_model", "text_n_model", "bull_ratio_model", "text_model_coverage"]
    K = ["kit_ret_mean", "kit_ret_std", "kit_p_up", "kit_q05", "kit_q50", "kit_q95", "kit_realized_vol"]
    return [M, R, T, K]


def compress_blocks(train, valid, test, blocks_, pca_dims, use_pca=True):
    outs = []
    for cols, dim in zip(blocks_, pca_dims):
        xtr = train[cols].apply(pd.to_numeric, errors="coerce")
        xva = valid[cols].apply(pd.to_numeric, errors="coerce")
        xte = test[cols].apply(pd.to_numeric, errors="coerce")
        med = xtr.median().fillna(0.0)
        xtr = xtr.fillna(med).to_numpy(float); xva = xva.fillna(med).to_numpy(float); xte = xte.fillna(med).to_numpy(float)
        sc = StandardScaler().fit(xtr)
        xtr = sc.transform(xtr); xva = sc.transform(xva); xte = sc.transform(xte)
        if use_pca:
            n = min(dim, xtr.shape[1], xtr.shape[0] - 1)
            p = PCA(n_components=n, random_state=42).fit(xtr)
            xtr = p.transform(xtr); xva = p.transform(xva); xte = p.transform(xte)
            sc2 = StandardScaler().fit(xtr)
            xtr = sc2.transform(xtr); xva = sc2.transform(xva); xte = sc2.transform(xte)
        outs.append((xtr, xva, xte))
    return outs


class ThreeStage(nn.Module):
    def __init__(self, dims, d=8, hidden=16, use_gate=True, use_post=True, dropout=0.1):
        super().__init__()
        self.use_gate = use_gate
        self.use_post = use_post
        self.d = d
        self.proj = nn.ModuleList([nn.Linear(int(dim), d) for dim in dims])
        if use_gate:
            self.gate = nn.Sequential(nn.Linear(int(dims[0]), 8), nn.ReLU(), nn.Linear(8, len(dims)))
        if use_post:
            in_dim = d if use_gate else d * len(dims)
            self.extract = nn.Sequential(
                nn.Linear(in_dim, hidden), nn.ReLU(), nn.Dropout(dropout),
                nn.Linear(hidden, d), nn.ReLU(),
            )
            head_in = d
        else:
            head_in = d if use_gate else d * len(dims)
        self.head = nn.Linear(head_in, 1)

    def forward(self, xs):
        hs = [proj(x) for proj, x in zip(self.proj, xs)]
        if self.use_gate:
            w = torch.softmax(self.gate(xs[0]), dim=1)           # [B,4]
            fused = sum(w[:, i:i+1] * hs[i] for i in range(len(hs)))
        else:
            fused = torch.cat(hs, dim=1)
        if self.use_post:
            fused = self.extract(fused)
        return self.head(fused).squeeze(-1)


def run_variant(name, data, dims_pca, use_pca, use_gate, use_post, seeds=(0, 1, 2, 3, 4), epochs=180, batch=256):
    train, valid, test = data["train"], data["valid"], data["test"]
    blocks_ = data["blocks"]
    comp = compress_blocks(train, valid, test, blocks_, dims_pca, use_pca)
    xs_tr = [torch.tensor(a, dtype=torch.float32) for a, _, _ in comp]
    xs_va = [torch.tensor(a, dtype=torch.float32) for _, a, _ in comp]
    xs_te = [torch.tensor(a, dtype=torch.float32) for _, _, a in comp]
    ytr_raw = train["label_fwd_40bar_ret"].to_numpy(float)
    yva_raw = valid["label_fwd_40bar_ret"].to_numpy(float)
    ytr = torch.tensor((ytr_raw - ytr_raw.mean()) / (ytr_raw.std() + 1e-12), dtype=torch.float32)
    yva = torch.tensor(yva_raw, dtype=torch.float32)
    dims = [x.shape[1] for x in xs_tr]
    preds_va = np.zeros((len(seeds), len(valid)))
    preds_te = np.zeros((len(seeds), len(test)))
    per_seed = []
    for si, seed in enumerate(seeds):
        torch.manual_seed(seed); np.random.seed(seed)
        model = ThreeStage(dims, d=8, hidden=16, use_gate=use_gate, use_post=use_post)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
        loss_fn = nn.MSELoss()
        n = len(ytr)
        best_loss = float("inf"); best_state = None; bad = 0
        for epoch in range(epochs):
            model.train()
            idx = torch.randperm(n)
            for s in range(0, n, batch):
                b = idx[s:s+batch]
                opt.zero_grad()
                out = model([x[b] for x in xs_tr])
                loss = loss_fn(out, ytr[b])
                loss.backward(); opt.step()
            model.eval()
            with torch.no_grad():
                pv = model(xs_va).numpy()
            vl = float(np.mean((pv - yva_raw) ** 2))
            if vl < best_loss - 1e-7:
                best_loss = vl; bad = 0
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            else:
                bad += 1
                if bad >= 20:
                    break
        model.load_state_dict(best_state)
        model.eval()
        with torch.no_grad():
            pv = model(xs_va).numpy() * (ytr_raw.std() + 1e-12) + ytr_raw.mean()
            pt = model(xs_te).numpy() * (ytr_raw.std() + 1e-12) + ytr_raw.mean()
        preds_va[si] = pv; preds_te[si] = pt
        per_seed.append({
            "seed": seed, "valid": evaluate_scores(valid.assign(_pred=pv), "_pred"),
            "test": evaluate_scores(test.assign(_pred=pt), "_pred"),
        })
    # seed ensemble (mean of predictions), selected/evaluated on valid/test
    pv_mean = preds_va.mean(axis=0); pt_mean = preds_te.mean(axis=0)
    vm = evaluate_scores(valid.assign(_pred=pv_mean), "_pred")
    tm = evaluate_scores(test.assign(_pred=pt_mean), "_pred")
    vb = np.mean([[m["valid"]["rank_ic_mean"] for m in per_seed] for _ in [0]])
    tb = np.mean([m["test"]["rank_ic_mean"] for m in per_seed])
    return {
        "config": {"use_pca": use_pca, "use_gate": use_gate, "use_post": use_post,
                   "dims": dims, "pca_dims": dims_pca, "seeds": list(seeds)},
        "valid": vm, "test": tm,
        "per_seed": per_seed,
        "seed_mean_test_rank_ic": float(tb),
        "seed_mean_valid_rank_ic": float(np.mean([m["valid"]["rank_ic_mean"] for m in per_seed])),
        "pred_test_mean": pt_mean.tolist(),
    }


def main():
    frame = load_frame()
    data = {
        "train": frame[frame["split"] == "train"].copy(),
        "valid": frame[frame["split"] == "valid"].copy(),
        "test": frame[frame["split"] == "test"].copy(),
        "blocks": blocks(frame),
    }
    variants = {
        "full_pca_gate_post": dict(use_pca=True, use_gate=True, use_post=True),
        "pca_gate_linear": dict(use_pca=True, use_gate=True, use_post=False),
        "pca_concat_post": dict(use_pca=True, use_gate=False, use_post=True),
        "pca_concat_linear": dict(use_pca=True, use_gate=False, use_post=False),
        "raw_gate_post": dict(use_pca=False, use_gate=True, use_post=True),
        "raw_gate_linear": dict(use_pca=False, use_gate=True, use_post=False),
    }
    summary = {"rows": {k: len(v) for k, v in data.items() if k in ("train", "valid", "test")},
               "pca_dims": [6, 3, 3, 3], "variants": {}}
    best = None
    for name, cfg in variants.items():
        res = run_variant(name, data, summary["pca_dims"], **cfg)
        # do not keep giant prediction arrays in summary
        res.pop("pred_test_mean", None)
        summary["variants"][name] = res
        key = res["valid"].get("rank_ic_mean")
        if key is None: key = -9
        if best is None or key > best[0]:
            best = (key, name)
        print(json.dumps({"variant": name, "valid": res["valid"].get("rank_ic_mean"), "test": res["test"].get("rank_ic_mean"), "seed_mean_test": res["seed_mean_test_rank_ic"]}, ensure_ascii=False), flush=True)
    summary["best_by_valid_rank_ic"] = {"variant": best[1], "valid_rank_ic": best[0], "test_rank_ic": summary["variants"][best[1]]["test"].get("rank_ic_mean")}
    out = BASE / "data/stage0_full/dataset_model/three_stage_ablation.json"
    out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary["best_by_valid_rank_ic"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
