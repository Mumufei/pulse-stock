"""Offline K=16 KiT snapshot lookup for the Stage-4 online view.

The production website keeps the transparent rule-v1 baseline as its main
judgement.  This module additionally exposes the latest *precomputed* K=16
snapshot for the stock/anchor so the page can show the full-route-1 evidence
without pretending to run the 284M KiT model on every HTTP request.
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any
from datetime import datetime

SNAPSHOT_PATH = Path(__file__).with_name("kit16_snapshot.json")
SNAPSHOT_VERSION = "kit16-formula-v1-20261222"


@lru_cache(maxsize=1)
def _payload() -> dict[str, Any]:
    return json.loads(SNAPSHOT_PATH.read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def _by_code() -> dict[str, list[dict[str, Any]]]:
    result: dict[str, list[dict[str, Any]]] = {}
    for row in _payload().get("rows", []):
        result.setdefault(str(row["stock_code"]), []).append(row)
    for rows in result.values():
        rows.sort(key=lambda r: str(r["anchor_date"]))
    return result


def find_snapshot(code: str, anchor: datetime | None) -> dict[str, Any] | None:
    rows = _by_code().get(str(code).zfill(6))
    if not rows or anchor is None:
        return None
    requested_date = anchor.date().isoformat()
    candidates = [r for r in rows if str(r["anchor_date"]) <= requested_date]
    if not candidates:
        return None
    row = dict(candidates[-1])
    used_date = str(row["anchor_date"])
    z_total = float(row.get("vol_gate", 0.0)) * (float(row.get("z_in", 0.0)) + float(row.get("z_ext", 0.0)))
    p = float(row.get("p_fusion", 0.5))
    row.update(
        {
            "version": SNAPSHOT_VERSION,
            "z_total": z_total,
            "direction": "偏多" if p >= 0.55 else ("偏空" if p <= 0.45 else "中性"),
            "consistency": "K=16 公式版快照",
            "requested_anchor_ts": anchor.isoformat(),
            "used_anchor_ts": f"{used_date}T11:30:00+08:00",
            "is_exact": used_date == requested_date,
            "is_stale": used_date != requested_date,
            "stale_days": (anchor.date() - datetime.fromisoformat(used_date).date()).days,
            "source": "离线 KiT K=16 快照（300只，K=16，steps=4）",
        }
    )
    return row


def report_section(snapshot: dict[str, Any]) -> str:
    """Markdown section appended to the online Stage-4 report."""
    used = snapshot.get("used_anchor_ts", "").replace("T", " ")[:16]
    p = snapshot.get("p_fusion")
    pc = snapshot.get("p_calibrated")
    note = "精确匹配请求锚点" if snapshot.get("is_exact") else f"最新可用快照（差 {snapshot.get('stale_days')} 天）"
    lines = [
        "",
        "## 五、KiT K=16 离线快照",
        "",
        f"- 主判断快照：{used}（{note}）；模型：K=16，steps=4；300 只完整思路一。",
        f"- KiT 统计：μ_ret={snapshot.get('kit_ret_mean'):.6f}，σ_vol={snapshot.get('kit_realized_vol'):.6f}，P_up={snapshot.get('kit_p_up'):.3f}；"
        f"q05/q25/q50/q75/q95={snapshot.get('kit_q05'):.4f}/{snapshot.get('kit_q25'):.4f}/{snapshot.get('kit_q50'):.4f}/{snapshot.get('kit_q75'):.4f}/{snapshot.get('kit_q95'):.4f}。",
        f"- 公式：Z_in={snapshot.get('z_in'):.4f}，Z_ext={snapshot.get('z_ext'):.4f}，vol_gate={snapshot.get('vol_gate'):.4f}，"
        f"P_fusion={p:.4f}；Platt 校准概率={pc:.4f}。",
        f"- 说明：{'该股票为 113 只 unknown fallback 覆盖之一。' if snapshot.get('is_fallback') else '该股票为原生 187 只 KiT instrument。'} "
        "K=16 为离线预计算快照，不替代上方实时规则保底版；仅供课程研究，不构成投资建议。",
        "",
    ]
    return "\n".join(lines)
