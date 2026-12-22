import json
import sys
from pathlib import Path
import numpy as np

BASE = Path("/cold_disk/gaolinfei/pulse-stock")
sys.path.insert(0, str(BASE))
from remote_r2_big_tk_weighted import load, select_alpha, pred, formula_p, rk

f = load()
tr = f[f["split"] == "train"].copy(); va = f[f["split"] == "valid"].copy(); te = f[f["split"] == "test"].copy()
cols = ["S_ext_r2", "I_ext_r2", "D_ext_r2", "bull_ratio_r2", "text_n_r2", "text_coverage_r2"]
alpha = select_alpha(tr, va, cols)
pv = pred(tr, va, cols, alpha); pt = pred(tr, te, cols, alpha)
ppv = formula_p(va, float(tr["kit_realized_vol"].median())); ppt = formula_p(te, float(tr["kit_realized_vol"].median()))
out = {}
for name, d, r2, p in [("valid", va, pv, ppv), ("test", te, pt, ppt)]:
    rr2 = rk(d, r2); rp = rk(d, p)
    s = 0.10 * rr2 + 0.90 * rp
    y = d["label_dir"].astype(bool).to_numpy()
    out[name] = {
        "label_up_rate": round(float(y.mean()), 4),
        "pure_TK_raw_direction_acc": round(float(((p > 0.5) == y).mean()), 4),
        "pure_TK_rank_direction_acc": round(float(((rp > 0.5) == y).mean()), 4),
        "w010_direction_acc": round(float(((s > 0.5) == y).mean()), 4),
        "w020_direction_acc": round(float((((0.2*rr2+0.8*rp) > 0.5) == y).mean()), 4),
        "w050_direction_acc": round(float((((0.5*rr2+0.5*rp) > 0.5) == y).mean()), 4),
        "w010_auc": None,
    }
    from sklearn.metrics import roc_auc_score
    out[name]["w010_auc"] = round(float(roc_auc_score(y, s)), 4)
    out[name]["pure_TK_raw_auc"] = round(float(roc_auc_score(y, p)), 4)
    out[name]["pure_TK_rank_auc"] = round(float(roc_auc_score(y, rp)), 4)
p = BASE / "data/stage0_full/dataset_model/r2_big_direction_metrics.json"
p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(out, ensure_ascii=False, indent=2))
