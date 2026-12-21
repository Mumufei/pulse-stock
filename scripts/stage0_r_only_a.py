# -*- coding: utf-8 -*-
"""Test A feature set restricted to the rule-text modality R."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

BASE = Path("/cold_disk/gaolinfei/pulse-stock")
sys.path.insert(0, str(BASE))
sys.path.insert(0, str(BASE / "code/amis/scripts"))
from remote_abc_fusion import blocks, eval_weights, fit_predict, load_frame, ranks, select_alpha  # noqa: E402


def main():
    frame = load_frame()
    base, a_full = blocks(frame)
    sets = {
        "base": base,
        "A_full": a_full,
        "A_R_only": {"R": a_full["R"], "T": base["T"], "K": base["K"], "M": base["M"]},
    }
    train = frame[frame["split"] == "train"].copy()
    valid = frame[frame["split"] == "valid"].copy()
    test = frame[frame["split"] == "test"].copy()
    out = {"rows": {"train": len(train), "valid": len(valid), "test": len(test)}, "sets": {}}
    for name, bl in sets.items():
        ranks_v, ranks_t = {}, {}
        feat = {}
        for mod in ("R", "T", "K"):
            cols = bl[mod]
            alpha = select_alpha(train, valid, cols)
            _, pv = fit_predict(train, valid, cols, alpha)
            _, pt = fit_predict(train, test, cols, alpha)
            ranks_v[mod] = ranks(valid, pv)
            ranks_t[mod] = ranks(test, pt)
            feat[mod] = {"n_cols": len(cols), "alpha": alpha,
                         "valid": __import__("stage0_baseline_metrics").evaluate_scores(valid.assign(_pred=pv), "_pred"),
                         "test": __import__("stage0_baseline_metrics").evaluate_scores(test.assign(_pred=pt), "_pred")}
        rv = np.column_stack([ranks_v[m] for m in ("R", "T", "K")])
        rt = np.column_stack([ranks_t[m] for m in ("R", "T", "K")])
        eq = np.ones(3) / 3
        eqm = eval_weights(valid, test, rv, rt, np.tile(eq, (len(valid), 1)), np.tile(eq, (len(test), 1)))
        out["sets"][name] = {
            "single": {m: {"n_cols": feat[m]["n_cols"], "alpha": feat[m]["alpha"],
                           "valid": feat[m]["valid"].get("rank_ic_mean"), "test": feat[m]["test"].get("rank_ic_mean")}
                       for m in ("R", "T", "K")},
            "equal": {"valid": eqm["valid"].get("rank_ic_mean"), "test": eqm["test"].get("rank_ic_mean"),
                      "valid_metrics": eqm["valid"], "test_metrics": eqm["test"]},
        }
        print(json.dumps({"set": name, "single": out["sets"][name]["single"],
                          "equal": {"valid": out["sets"][name]["equal"]["valid"], "test": out["sets"][name]["equal"]["test"]}}, ensure_ascii=False), flush=True)
    p = BASE / "data/stage0_full/dataset_model/r_only_a.json"
    p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"out": str(p)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
