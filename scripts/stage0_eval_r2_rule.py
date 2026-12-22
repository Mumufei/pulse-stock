import json, sys, math
from pathlib import Path
import numpy as np
from scipy.stats import pearsonr, spearmanr

base = Path("/cold_disk/gaolinfei/pulse-stock")
sys.path.insert(0, str(base / "code/amis/backend"))
from app.sentiment import quantify_item

def load_jsonl(path):
    out = []
    with Path(path).open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                out.append(json.loads(line))
    return out

inputs = load_jsonl(base / "data/stage1/qwen14b/silver/silver_test_input.jsonl")
rule = {str(r.get("content_hash") or ""): quantify_item(r) for r in inputs}
paths = {
    "R1_rule": None,
    "R2_rule_lora": base / "data/stage1/r2_rule/lora_rule_small/out_silver_test/model_quant.jsonl",
    "T_lora_silver": base / "data/stage1/qwen14b/lora_qwen7b/out_silver_test/model_quant.jsonl",
}

def metrics(preds, key):
    rows = [r for r in preds if r.get("content_hash") in rule]
    y_event = [str(rule[str(r["content_hash"])].get("event_type")) for r in rows]
    p_event = [str(r.get("event_type")) for r in rows]
    yp = np.array([float(rule[str(r["content_hash"])].get("polarity_score", 0.0)) for r in rows])
    pp = np.array([float(r.get("polarity_score", 0.0)) for r in rows])
    yi = np.array([float(rule[str(r["content_hash"])].get("impact_intensity", 0.0)) for r in rows])
    pi = np.array([float(r.get("impact_intensity", 0.0)) for r in rows])
    return {
        "n": len(rows),
        "event_acc": round(float(np.mean([a == b for a, b in zip(y_event, p_event)])), 4),
        "polarity_pearson": round(float(pearsonr(yp, pp)[0]), 4),
        "polarity_spearman": round(float(spearmanr(yp, pp)[0]), 4),
        "polarity_mae": round(float(np.mean(np.abs(yp - pp))), 4),
        "impact_mae": round(float(np.mean(np.abs(yi - pi))), 4),
    }

out = {"target": "rule-v1 labels", "metrics": {}}
for name, path in paths.items():
    if name == "R1_rule":
        out["metrics"][name] = {"n": len(inputs), "event_acc": 1.0, "polarity_pearson": 1.0, "polarity_spearman": 1.0, "polarity_mae": 0.0, "impact_mae": 0.0}
    else:
        out["metrics"][name] = metrics(load_jsonl(path), name)
(resp := base / "data/stage1/r2_rule/eval_rule_test.json")
resp.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(out, ensure_ascii=False, indent=2))
