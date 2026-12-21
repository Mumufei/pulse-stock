"""Offline/pre-online Step 4 route-1 scoring module.

Pure Python: no FastAPI import, no online wiring. It implements the course
formula and gives a stable contract for a future inference API.
"""
from __future__ import annotations

import math
from typing import Any, Mapping


def _num(value: Any, default: float = 0.0) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    if math.isnan(number) or math.isinf(number):
        return default
    return number


def route1_score(
    features: Mapping[str, Any],
    text_mode: str = "model",
    train_vol_median: float = 0.005,
    a1: float = 1.5,
    a2: float = 2.0,
    beta: float = 0.8,
    lh: int = 40,
) -> dict[str, float]:
    """Return z_in, z_ext, vol_gate, z_total and raw P_fusion."""
    ret = _num(features.get("kit_ret_mean"))
    vol = max(0.0, _num(features.get("kit_realized_vol")))
    p_up = _num(features.get("kit_p_up"), 0.5)
    s = _num(features.get(f"S_ext_{text_mode}"))
    i = _num(features.get(f"I_ext_{text_mode}"))
    d = _num(features.get(f"D_ext_{text_mode}"))
    z_in = a1 * ret / (vol * math.sqrt(lh) + 1e-9) + a2 * (p_up - 0.5)
    z_ext = beta * s * i / (1.0 + d)
    vol_ratio = vol / (max(0.0, train_vol_median) + 1e-12)
    vol_gate = 1.0 / (1.0 + max(0.0, vol_ratio - 1.0))
    z_total = vol_gate * (z_in + z_ext)
    p = 1.0 / (1.0 + math.exp(-max(-8.0, min(8.0, z_total))))
    return {"z_in": z_in, "z_ext": z_ext, "vol_gate": vol_gate, "z_total": z_total, "p_fusion": p}


def apply_platt(p: float, intercept: float, coef: float) -> float:
    """Optional Platt calibration on the logit of p."""
    eps = 1e-6
    clipped = max(eps, min(1.0 - eps, p))
    z = math.log(clipped / (1.0 - clipped))
    x = intercept + coef * z
    return 1.0 / (1.0 + math.exp(-max(-8.0, min(8.0, x))))


def make_report(features: Mapping[str, Any], score: Mapping[str, float]) -> str:
    """Human-readable route-1 report using only features available at anchor."""
    top_events = []
    for key, value in features.items():
        if key.startswith("model_event_") and key != "model_event_entropy":
            try:
                top_events.append((key[len("model_event_"):], float(value)))
            except (TypeError, ValueError):
                pass
    top_events = sorted(top_events, key=lambda x: x[1], reverse=True)[:3]
    event_text = ", ".join(f"{k}={v:.2f}" for k, v in top_events) if top_events else "无"
    return f"""# 场内外综合分析（Step 4 思路一）

> 股票：{features.get('stock_code', '')}｜锚点：{features.get('anchor_date', '')} 11:30

- KiT：μ_ret={_num(features.get('kit_ret_mean')):.4f}，σ_vol={_num(features.get('kit_realized_vol')):.4f}，P_up={_num(features.get('kit_p_up'), .5):.4f}
- 文本：S_ext={_num(features.get('S_ext_model')):.4f}，I_ext={_num(features.get('I_ext_model')):.4f}，D_ext={_num(features.get('D_ext_model')):.4f}
- 事件构成前三：{event_text}
- Z_in={score['z_in']:.4f}，Z_ext={score['z_ext']:.4f}，vol_gate={score['vol_gate']:.4f}
- P_fusion={score['p_fusion']:.4f}

本报告仅使用锚点前可见信息；P_fusion 尚未做样本外校准，不构成投资建议。
"""
