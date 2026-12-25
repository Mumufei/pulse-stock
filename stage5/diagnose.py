# -*- coding: utf-8 -*-
"""Short deterministic diagnostic report from one Stage 5 aggregate ticket."""
from __future__ import annotations

import json
import math
from typing import Any


def _fmt_num(v, digits=3, default="—"):
    try:
        if v is None or (isinstance(v, float) and math.isnan(v)):
            return default
        return f"{float(v):.{digits}f}"
    except Exception:
        return default


def _drivers(row: Any) -> list[dict]:
    v = row.get("top_drivers") if hasattr(row, "get") else row["top_drivers"]
    if isinstance(v, str):
        try:
            v = json.loads(v)
        except Exception:
            return []
    return v if isinstance(v, list) else []


def diagnostic_report(row: Any, stock_name: str | None = None) -> str:
    """Build a short (about 150-300 Chinese characters) diagnostic report.

    It is deterministic and only restates the aggregate ticket; it does not
    create a new prediction or change the action.
    """
    action = str(row.get("action", "HOLD"))
    gate = str(row.get("gate_reason", ""))
    code = str(row.get("stock_code", "")).zfill(6)
    name = stock_name or ""
    title = f"{code}{(' ' + name) if name else ''}"
    anchor = str(row.get("anchor_ts", row.get("anchor_date", "")))
    n_active = int(row.get("n_active", 0) or 0)
    n_buy = int(row.get("n_buy", 0) or 0); n_hold = int(row.get("n_hold", 0) or 0); n_sell = int(row.get("n_sell", 0) or 0)
    mu = _fmt_num(row.get("mu_swarm"), 3); h = _fmt_num(row.get("h_norm"), 3); polar = _fmt_num(row.get("polar"), 3)
    p_max = _fmt_num(row.get("p_max"), 3); tw = row.get("target_weight")
    tw_txt = "—" if tw is None or (isinstance(tw, float) and math.isnan(tw)) else f"{float(tw):.3f}"
    dr = _drivers(row)
    dr_txt = "、".join(str(x.get("feature", "")) for x in dr[:3]) or "—"
    gate_desc = {
        "OK": "规则信号通过",
        "LOW_MU": "综合方向分未达到入场阈值",
        "HIGH_ENTROPY": "角色意见分散度过高",
        "HIGH_POLAR": "多空极化过高",
        "NO_ACTIVE": "有效角色不足",
        "RAG_VETO": "事件风险触发规则否决",
    }.get(gate, gate)
    if action == "BUY":
        conclusion = f"BUY（买入）；目标仓位 {tw_txt}"
    elif action == "SELL":
        conclusion = "SELL（卖出/不持有）；目标仓位 0"
    else:
        conclusion = "HOLD（观望）；HOLD 不是空仓，是维持当前仓位，ticket 目标仓位为空"
    ksource = row.get("kit_source", row.get("vol_source", "—"))
    line1 = f"{title}｜{anchor}｜{conclusion}。"
    line2 = f"证据：有效角色 {n_active} 个（BUY {n_buy} / HOLD {n_hold} / SELL {n_sell}），mu={mu}，H_norm={h}，Polar={polar}，p_max={p_max}；gate_reason={gate}（{gate_desc}）。"
    line3 = f"主要驱动：{dr_txt}；触发依据：{gate_desc}。"
    line4 = f"边界：KiT来源 {ksource}；stop_loss {row.get('stop_loss_pct', '—')}、take_profit {row.get('take_profit_pct', '—')}；这是离线研究诊断，不是投资建议。"
    return "\n\n".join([
        f"# {code}{(' ' + name) if name else ''} 诊断判断报告",
        "**" + line1 + "**",
        line2,
        line3,
        line4,
    ]) + "\n"


def diagnostic_json(row: Any) -> dict:
    """Small JSON sidecar for the same diagnostic decision."""
    return {
        "stock_code": str(row.get("stock_code", "")).zfill(6),
        "anchor_ts": row.get("anchor_ts", ""),
        "action": row.get("action", "HOLD"),
        "gate_reason": row.get("gate_reason", ""),
        "mu_swarm": None if math.isnan(float(row.get("mu_swarm", float("nan")))) else float(row.get("mu_swarm")),
        "h_norm": None if math.isnan(float(row.get("h_norm", float("nan")))) else float(row.get("h_norm")),
        "polar": None if math.isnan(float(row.get("polar", float("nan")))) else float(row.get("polar")),
        "p_max": None if math.isnan(float(row.get("p_max", float("nan")))) else float(row.get("p_max")),
        "target_weight": None if row.get("target_weight") is None or (isinstance(row.get("target_weight"), float) and math.isnan(row["target_weight"])) else float(row.get("target_weight")),
        "top_drivers": _drivers(row),
        "kit_source": row.get("kit_source", row.get("vol_source", None)),
    }
