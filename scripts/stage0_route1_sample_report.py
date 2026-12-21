# -*- coding: utf-8 -*-
"""Generate a transparent route-1 sample report from one test anchor (no future labels)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

BASE = Path("/cold_disk/gaolinfei/pulse-stock")
sys.path.insert(0, str(BASE))
sys.path.insert(0, str(BASE / "code/amis/scripts"))
from remote_abc_fusion import load_frame  # noqa: E402
from remote_step4_route1 import formula_score  # noqa: E402


def main():
    frame = load_frame()
    test = frame[frame["split"] == "test"].copy()
    row = test[test["stock_code"] == "000063"].iloc[0] if (test["stock_code"] == "000063").any() else test.iloc[0]
    one = pd.DataFrame([row])
    med = float(frame[frame["split"] == "train"]["kit_realized_vol"].median())
    p, parts = formula_score(one, "S_ext_model", "I_ext_model", "D_ext_model", med, mode="model")
    s, i, d = float(row["S_ext_model"]), float(row["I_ext_model"]), float(row["D_ext_model"])
    ev = {k.replace("model_event_", ""): float(row[k]) for k in one.columns if k.startswith("model_event_") and k != "model_event_entropy"}
    top_ev = sorted(ev.items(), key=lambda kv: kv[1], reverse=True)[:3]
    md = f"""# 场内外综合分析（Step 4 思路一公式版）

> 股票：{row['stock_code']}｜锚点：{row['anchor_date']} 11:30  
> 输入仅包含锚点前可见信息；本报告不使用未来 40 根 bar 的真实收益。

## 1. KiT 路径统计

- 平均收益 μ_ret：{row['kit_ret_mean']:.4f}
- 实现波动 σ_vol：{row['kit_realized_vol']:.4f}
- 上涨路径占比 P_up：{row['kit_p_up']:.4f}
- q05 / q50 / q95：{row['kit_q05']:.4f} / {row['kit_q50']:.4f} / {row['kit_q95']:.4f}
- 当前模块未存 q25/q75；本报告不补造。

## 2. 文本特征

- 模型文本：S_ext={s:.4f}，I_ext={i:.4f}，D_ext={d:.4f}
- 事件构成前三：{', '.join(f'{k}={v:.2f}' for k, v in top_ev)}

## 3. 课件公式

- `Z_in = 1.5 × μ_ret/(σ_vol×√40) + 2.0 × (P_up−0.5)` = **{parts['z_in'][0]:.4f}**
- `Z_ext = 0.8 × S_ext × I_ext/(1+D_ext)` = **{parts['z_ext'][0]:.4f}**
- `vol_gate = 1/(1+max(0, σ_vol/train_median−1))` = **{parts['vol_gate'][0]:.4f}**
- `P_fusion = sigmoid(vol_gate × (Z_in+Z_ext))` = **{float(p[0]):.4f}**

## 4. 结论与边界

- 当前公式给出的综合上涨概率约为 **{float(p[0]):.1%}**；
- 该概率**尚未做样本外校准**；历史滚动验证未显示稳定正信号；
- 只能理解为“在该时点、现有统计下的一份研究性判断”，不是投资建议；
- 未提供未来收益、真实成交或回测结论。

## 5. 证据链

- KiT 统计来自 30m 历史 640 根 → 未来 40 根的生成路径；
- 文本来自 Step 2 情报，按发布时间/可用时间截断；
- 所有输入应满足 `t_pub ≤ anchor`；报告不展示未来信息。
"""
    out = BASE / "output" / "step4_route1_sample_report.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(md, encoding="utf-8")
    print(json.dumps({"out": str(out), "stock": row["stock_code"], "anchor": row["anchor_date"], "p": float(p[0])}, ensure_ascii=False))


if __name__ == "__main__":
    main()
