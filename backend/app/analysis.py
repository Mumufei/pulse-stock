"""Stage 4: point-in-time alignment, text quantification, fusion and report.

The baseline route is intentionally transparent and reproducible:
* 30-minute bars with a 11:30 anchor;
* rule-based per-item text quantification (no LLM);
* a window-level sentiment summary using time-decayed weights;
* a clearly-labelled composite sentiment index (CSI), not a calibrated
  probability of rising.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter
from datetime import datetime, timedelta
from typing import Any

import numpy as np
import pandas as pd

from app import aligner, intel_store, kit16, market
from app.indicators import compute_features, compute_indicators, indicator_snapshot
from app.sentiment import QUANT_VERSION, quantify_item
from app.symbols import Instrument, normalize_symbol

SHANGHAI = aligner.SHANGHAI
MIN_RELEVANCE = 0.45
FUSION_VERSION = "csi-v1-20261220"
ALIGNMENT_VERSION = "align-v1-20261220"
SOURCE_PRIORITY = {"cninfo": 0, "eastmoney_news": 1, "eastmoney_search": 2, "tavily": 3}


def _round(value: Any, digits: int = 4) -> float | None:
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(number) or math.isinf(number):
        return None
    return round(number, digits)


def _int(value: Any) -> int | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(number) or math.isinf(number):
        return None
    return int(round(number))


def _bars_frame(rows: list[dict]) -> pd.DataFrame:
    columns = ["time", "open", "high", "low", "close", "volume", "amount", "turnover_rate"]
    frame = pd.DataFrame(rows)
    for column in columns:
        if column not in frame.columns:
            frame[column] = np.nan
    frame["time"] = frame["time"].astype(str)
    for column in columns[1:]:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    return frame[columns]


def _bar_row(row: pd.Series) -> dict[str, Any]:
    return {
        "time": str(row["time"]),
        "open": _round(row.get("open"), 3),
        "high": _round(row.get("high"), 3),
        "low": _round(row.get("low"), 3),
        "close": _round(row.get("close"), 3),
        "volume": _int(row.get("volume")),
        "amount": _round(row.get("amount"), 2),
        "change_pct": _round(row.get("change_pct"), 2),
        "amplitude": _round(row.get("amplitude"), 2),
        "volume_ratio": _round(row.get("volume_ratio"), 2),
    }


def _daily_stats(frame: pd.DataFrame) -> dict[str, Any]:
    result = {
        "as_of": str(frame.iloc[-1]["time"]) if not frame.empty else None,
        "window_bars": 0,
        "mu_ret": 0.0,
        "sigma_vol": 0.0,
        "p_up": 0.5,
        "z_in": 0.0,
    }
    if frame.empty:
        return result
    close = pd.to_numeric(frame["close"], errors="coerce")
    log_ret = np.log(close / close.shift(1))
    log_ret = log_ret.replace([np.inf, -np.inf], np.nan).dropna().tail(20)
    if len(log_ret) < 2:
        result["window_bars"] = int(len(log_ret))
        return result
    mu_ret = float(log_ret.mean())
    sigma_vol = float(log_ret.std(ddof=1))
    p_up = float((log_ret > 0).mean())
    z_in = 1.5 * mu_ret / (sigma_vol + 0.001) + 2.0 * (p_up - 0.5)
    result.update(
        {
            "window_bars": int(len(log_ret)),
            "mu_ret": round(mu_ret, 6),
            "sigma_vol": round(sigma_vol, 6),
            "p_up": round(p_up, 4),
            "z_in": round(max(-2.0, min(2.0, z_in)), 4),
        }
    )
    return result


def build_market_snapshot(inst: Instrument, anchor: datetime) -> dict[str, Any]:
    """Build the market side using only closed bars at or before ``anchor``."""
    raw30 = market.fetch_kline(inst, period="30m", range_key="1M", adjust="none")
    eligible30, _ = aligner.filter_bars(raw30.get("points") or [], anchor, "30m")
    if not eligible30:
        raise ValueError("anchor 早于当前可获取的 30 分钟 K 线（约最近 5 个交易日），请选择最近交易日的 11:30")
    frame30 = compute_indicators(_bars_frame(eligible30))
    frame30 = frame30.sort_values("time").reset_index(drop=True)
    indicator30 = indicator_snapshot(frame30)

    rawday = market.fetch_kline(inst, period="day", range_key="6M", adjust="qfq")
    eligible_day, _ = aligner.filter_bars(rawday.get("points") or [], anchor, "day")
    if eligible_day:
        frame_day = compute_indicators(_bars_frame(eligible_day)).sort_values("time").reset_index(drop=True)
        daily_features = compute_features(frame_day, bars_per_year=250)
        daily_indicator = indicator_snapshot(frame_day)
        daily_stats = _daily_stats(frame_day)
    else:
        frame_day = pd.DataFrame()
        daily_features = {}
        daily_indicator = {"latest": {}, "signals": [], "as_of": None}
        daily_stats = {"as_of": None, "window_bars": 0, "mu_ret": 0.0, "sigma_vol": 0.0, "p_up": 0.5, "z_in": 0.0}

    try:
        profile = market.fetch_profile(inst)
    except Exception:  # noqa: BLE001 - profile is optional context
        profile = {}
    name = profile.get("name") or raw30.get("name") or inst.name_or_code

    last = frame30.iloc[-1]
    anchor_date = anchor.date().isoformat()
    day_rows = frame30[frame30["time"].str.startswith(anchor_date)]
    prev_close = _round(frame_day["close"].iloc[-1], 3) if not frame_day.empty else None
    if day_rows.empty:
        first_open = _round(last.get("open"), 3)
        day_high = _round(last.get("high"), 3)
        day_low = _round(last.get("low"), 3)
        day_volume = _int(last.get("volume"))
    else:
        first_open = _round(day_rows.iloc[0].get("open"), 3)
        day_high = _round(day_rows["high"].max(), 3)
        day_low = _round(day_rows["low"].min(), 3)
        day_volume = _int(day_rows["volume"].sum())
    close = _round(last.get("close"), 3)

    def _pct(numerator: float | None, denominator: float | None) -> float | None:
        if numerator is None or denominator in (None, 0):
            return None
        return round((numerator / denominator - 1.0) * 100.0, 2)

    intraday = {
        "date": anchor_date,
        "day_open": first_open,
        "day_high": day_high,
        "day_low": day_low,
        "day_volume": day_volume,
        "prev_close": prev_close,
        "gap_pct": _pct(first_open, prev_close),
        "morning_return_pct": _pct(close, prev_close),
        "day_range_pct": round((day_high - day_low) / prev_close * 100.0, 2) if prev_close and day_high and day_low else None,
        "bars_used": int(len(day_rows)),
    }

    return {
        "name": name,
        "industry": profile.get("industry") or "",
        "frequency": "30m",
        "anchor_bar_count": int(len(frame30)),
        "anchor_bar": _bar_row(last),
        "recent_bars": [_bar_row(row) for _, row in frame30.tail(8).iterrows()],
        "indicators": indicator30.get("latest", {}),
        "signals": indicator30.get("signals", [])[:8],
        "intraday": intraday,
        "daily_context": {
            "as_of": str(frame_day.iloc[-1]["time"]) if not frame_day.empty else None,
            "bars": int(len(frame_day)),
            "features": daily_features,
            "indicators": daily_indicator.get("latest", {}),
            "signals": daily_indicator.get("signals", [])[:8],
            "stats_20d": daily_stats,
        },
        "source": raw30.get("source"),
        "daily_source": rawday.get("source"),
        "is_stale": bool(raw30.get("is_stale") or rawday.get("is_stale")),
    }


def _normalize_title(title: Any) -> str:
    return re.sub(r"[\s\W_]+", "", str(title or "").lower())


def _dedupe_items(items: list[dict]) -> list[dict]:
    ordered = sorted(
        items,
        key=lambda it: (
            SOURCE_PRIORITY.get(str(it.get("source") or ""), 9),
            -len(str(it.get("clean_content") or it.get("raw_content") or "")),
        ),
    )
    seen: set[str] = set()
    kept: list[dict] = []
    for item in ordered:
        key = _normalize_title(item.get("title")) or str(item.get("text_hash") or item.get("content_hash") or "")
        if key in seen:
            continue
        seen.add(key)
        kept.append(item)
    return sorted(kept, key=lambda it: str(it.get("published_at") or ""), reverse=True)


def _quantify_and_aggregate(items: list[dict], anchor: datetime) -> tuple[dict, list[dict]]:
    scored: list[dict] = []
    for item in items:
        quant = quantify_item(item)
        available = aligner.parse_datetime(item.get("available_at"))
        if available is None or available > anchor:
            continue  # never let a future item in
        hours = max(0.0, (anchor - available).total_seconds() / 3600.0)
        half_life = max(1e-6, float(quant["half_life_hours"]))
        decay = 2.0 ** (-hours / half_life)
        weight = float(quant["impact_intensity"]) * float(quant["confidence"]) * decay
        scored.append(
            {
                "content_hash": item.get("content_hash"),
                "title": item.get("title"),
                "source": item.get("source"),
                "content_kind": item.get("content_kind"),
                "url": item.get("url"),
                "published_at": item.get("published_at"),
                "available_at": item.get("available_at"),
                "time_precision": item.get("time_precision"),
                "availability_policy": item.get("availability_policy"),
                "relevance_score": item.get("relevance_score"),
                "event_type": quant["event_type"],
                "event_label": quant["event_label"],
                "polarity_score": quant["polarity_score"],
                "impact_intensity": quant["impact_intensity"],
                "confidence": quant["confidence"],
                "half_life_hours": quant["half_life_hours"],
                "evidence_span": quant["evidence_span"],
                "matched_terms": quant["matched_terms"],
                "method": quant["method"],
                "quant_version": quant["quant_version"],
                "hours_before_anchor": round(hours, 3),
                "decay": round(decay, 4),
                "weight": round(weight, 4),
            }
        )
    scored.sort(key=lambda row: (-float(row["weight"]), str(row["published_at"] or "")))

    weight_sum = sum(float(row["weight"]) for row in scored)
    if weight_sum > 0:
        s_ext = sum(float(row["weight"]) * float(row["polarity_score"]) for row in scored) / weight_sum
        i_ext = sum(float(row["weight"]) * float(row["impact_intensity"]) for row in scored) / weight_sum
        d_ext = math.sqrt(
            sum(float(row["weight"]) * (float(row["polarity_score"]) - s_ext) ** 2 for row in scored) / weight_sum
        )
        bull_ratio = sum(float(row["weight"]) for row in scored if float(row["polarity_score"]) > 0.1) / weight_sum
    else:
        s_ext = i_ext = d_ext = bull_ratio = 0.0
    window = {
        "n_items": len(scored),
        "n_positive": sum(1 for row in scored if float(row["polarity_score"]) > 0.1),
        "n_negative": sum(1 for row in scored if float(row["polarity_score"]) < -0.1),
        "n_neutral": sum(1 for row in scored if abs(float(row["polarity_score"])) <= 0.1),
        "S_ext": round(s_ext, 4),
        "I_ext": round(i_ext, 4),
        "D_ext": round(d_ext, 4),
        "weight_sum": round(weight_sum, 4),
        "bull_ratio": round(bull_ratio, 3),
        "source_mix": dict(Counter(str(row["source"]) for row in scored)),
        "event_mix": dict(Counter(str(row["event_type"]) for row in scored)),
    }
    return window, scored


def build_text_snapshot(
    code: str,
    anchor: datetime,
    window_start: datetime,
    calendar: set[str] | None = None,
    items_override: list[dict] | None = None,
    scan_limit: int = 200,
) -> dict[str, Any]:
    if items_override is None:
        total, rows = intel_store.list_items(code, limit=scan_limit, offset=0, source="all", sort="time")
        truncated = total > len(rows)
    else:
        rows, total, truncated = items_override, len(items_override), False
    aligned = [aligner.align_item(item, anchor, window_start, calendar) for item in rows]
    counts: dict[str, Any] = {
        "stored": total,
        "scanned": len(rows),
        "truncated": truncated,
        "eligible_time": 0,
        "future_relative_to_anchor": 0,
        "outside_window": 0,
        "missing_published_at": 0,
        "irrelevant": 0,
        "deduped": 0,
        "used": 0,
    }
    for item in aligned:
        status = item.get("alignment_status")
        if status in counts:
            counts[status] += 1
    eligible = [item for item in aligned if item.get("alignment_status") == "eligible"]
    counts["eligible_time"] = len(eligible)
    relevant = [item for item in eligible if float(item.get("relevance_score") or 0) >= MIN_RELEVANCE]
    counts["irrelevant"] = len(eligible) - len(relevant)
    deduped = _dedupe_items(relevant)
    counts["deduped"] = len(relevant) - len(deduped)
    window, scored = _quantify_and_aggregate(deduped, anchor)
    counts["used"] = len(scored)
    return {"window": window, "items": scored, "counts": counts}


def build_fusion(market_block: dict[str, Any], window: dict[str, Any]) -> dict[str, Any]:
    stats = (market_block.get("daily_context") or {}).get("stats_20d") or {}
    z_in = float(stats.get("z_in") or 0.0)
    s_ext = float(window.get("S_ext") or 0.0)
    i_ext = float(window.get("I_ext") or 0.0)
    d_ext = float(window.get("D_ext") or 0.0)
    z_ext = 0.8 * s_ext * i_ext / (1.0 + d_ext)
    z_total = max(-8.0, min(8.0, z_in + z_ext))
    csi = 100.0 / (1.0 + math.exp(-z_total))
    if csi >= 60:
        direction = "偏多"
    elif csi <= 40:
        direction = "偏空"
    else:
        direction = "中性"
    market_dir = "中性" if abs(z_in) < 0.05 else ("偏多" if z_in > 0 else "偏空")
    news_dir = "中性" if abs(s_ext) < 0.1 else ("偏多" if s_ext > 0 else "偏空")
    if market_dir == news_dir and market_dir != "中性":
        consistency = f"盘面与新闻同向（{market_dir}）"
    elif market_dir == "中性" or news_dir == "中性":
        consistency = "盘面或新闻信号不明显"
    else:
        consistency = f"盘面{market_dir}、新闻{news_dir}（背离）"
    return {
        "z_in": round(z_in, 4),
        "z_ext": round(z_ext, 4),
        "z": round(z_total, 4),
        "csi": round(csi, 2),
        "direction": direction,
        "market_direction": market_dir,
        "news_direction": news_dir,
        "consistency": consistency,
        "calibrated_probability": False,
        "params": {"alpha1": 1.5, "alpha2": 2.0, "beta": 0.8},
        "proxy_note": "未接入 KiT；Z_in 使用最近 20 个交易日日线对数收益的均值/波动/上涨占比作为盘面状态代理。",
        "disclaimer": "CSI 未经过样本外校准，不是上涨概率；仅供课程研究，不构成投资建议。",
    }


def _fmt(value: Any, digits: int = 2, signed: bool = False) -> str:
    number = _round(value, digits)
    if number is None:
        return "—"
    if signed:
        return f"{number:+.{digits}f}"
    return f"{number:.{digits}f}"


def _build_report(meta: dict[str, Any], market_block: dict[str, Any], text: dict[str, Any], fusion: dict[str, Any]) -> str:
    window = text.get("window") or {}
    counts = text.get("counts") or {}
    items = text.get("items") or []
    daily = market_block.get("daily_context") or {}
    daily_stats = daily.get("stats_20d") or {}
    intraday = market_block.get("intraday") or {}
    anchor_bar = market_block.get("anchor_bar") or {}
    lines: list[str] = []
    lines.append(f"# {meta.get('name')}（{meta.get('code')}）· 场内外综合分析")
    lines.append("")
    lines.append(
        f"> 分析时点（anchor）：{meta.get('anchor_ts')}（Asia/Shanghai）｜K 线频率：30 分钟｜回看窗口：{meta.get('window_hours')} 小时（自 {meta.get('window_start')}）"
    )
    lines.append(f"> 报告生成：{meta.get('generated_at')}｜量化版本：{meta.get('methods', {}).get('quant')}｜仅供课程研究，不构成投资建议。")
    lines.append("")
    lines.append("## 一、时间对齐与数据边界")
    lines.append("")
    lines.append(
        f"- 可用 30 分钟 K 线 {meta.get('anchor_bar_count')} 根（最后一根 {anchor_bar.get('time')}，收盘 {_fmt(anchor_bar.get('close'), 2)}）；anchor 为 11:30 时当天日线未收盘，不纳入。"
    )
    lines.append(f"- 日线背景：截至 {daily.get('as_of') or '—'}（{daily.get('bars', 0)} 根）。")
    lines.append(
        f"- 场外情报：扫描库存 {counts.get('stored', 0)} 条 → 窗口内按时间可用 {counts.get('eligible_time', 0)} 条 → 相关性过滤后 {counts.get('eligible_time', 0) - counts.get('irrelevant', 0)} 条 → 跨源去重后 {counts.get('used', 0)} 条。"
    )
    lines.append(
        f"- 排除：晚于分析时点 {counts.get('future_relative_to_anchor', 0)} 条；早于窗口 {counts.get('outside_window', 0)} 条；时间缺失 {counts.get('missing_published_at', 0)} 条；相关性不足 {counts.get('irrelevant', 0)} 条；跨源重复 {counts.get('deduped', 0)} 条。"
    )
    lines.append(
        f"- 时间断言：published_at ≤ anchor = {'通过' if meta['assertions'].get('all_published_le_anchor') else '未通过'}；available_at ≤ anchor = {'通过' if meta['assertions'].get('all_available_le_anchor') else '未通过'}；K 线收盘 ≤ anchor = {'通过' if meta['assertions'].get('kline_all_closed_le_anchor') else '未通过'}。"
    )
    lines.append("")
    lines.append("## 二、场外情报量化")
    lines.append("")
    if not items:
        lines.append("窗口内没有可用场外情报，情感特征按 0 处理；本次研判仅依据场内盘面代理。")
    else:
        lines.append("| 指标 | 值 | 说明 |")
        lines.append("|---|---|---|")
        lines.append(f"| 整体情绪 S_ext | {_fmt(window.get('S_ext'), 3)} | 加权平均极性（利好为正、利空为负） |")
        lines.append(f"| 事件影响 I_ext | {_fmt(window.get('I_ext'), 3)} | 加权平均影响强度 |")
        lines.append(f"| 多空分歧 D_ext | {_fmt(window.get('D_ext'), 3)} | 极性的加权标准差 |")
        lines.append(f"| 加权有效条数 | {window.get('n_items', 0)} | 利多 {window.get('n_positive', 0)} / 利空 {window.get('n_negative', 0)} / 中性 {window.get('n_neutral', 0)} |")
        lines.append("")
        lines.append("### 纳入的证据（按权重排序）")
        lines.append("")
        lines.append("| # | 发布时间 | 可用时点 | 来源 | 事件 | 极性 | 强度 | 置信 | 权重 | 标题 |")
        lines.append("|---|---|---|---|---|---|---|---|---|---|")
        for index, item in enumerate(items[:10], 1):
            title = str(item.get("title") or "").replace("|", "／").replace("\n", " ")
            lines.append(
                f"| {index} | {item.get('published_at')} | {item.get('available_at')} | {item.get('source')} | {item.get('event_label')} | {_fmt(item.get('polarity_score'), 2, True)} | {_fmt(item.get('impact_intensity'), 2)} | {_fmt(item.get('confidence'), 2)} | {_fmt(item.get('weight'), 3)} | {title} |"
            )
        lines.append("")
        lines.append("### 证据片段")
        lines.append("")
        for index, item in enumerate(items[:8], 1):
            link = item.get("url") or ""
            title = str(item.get("title") or "").replace("\n", " ")
            lines.append(
                f"{index}. [{title}]({link})（{item.get('source')}，{item.get('published_at')}，{item.get('event_label')}，极性 {_fmt(item.get('polarity_score'), 2, True)}）：{item.get('evidence_span')}"
            )
        lines.append("")
        lines.append(
            "> 单条规则：词表 + 否定/程度词 + 事件关键词；每条输出 event/polarity/impact/confidence/half_life/evidence；规则版本 "
            f"`{meta.get('methods', {}).get('quant')}`。"
        )
    lines.append("")
    lines.append("## 三、场内盘面（截至 anchor）")
    lines.append("")
    lines.append(
        f"- 30 分钟最新 bar：{anchor_bar.get('time')} 开 {_fmt(anchor_bar.get('open'), 2)} / 高 {_fmt(anchor_bar.get('high'), 2)} / 低 {_fmt(anchor_bar.get('low'), 2)} / 收 {_fmt(anchor_bar.get('close'), 2)}，量比 {_fmt(anchor_bar.get('volume_ratio'), 2)}。"
    )
    lines.append(
        f"- 当日（截至 anchor）：开盘 {_fmt(intraday.get('day_open'), 2)}；跳空 {_fmt(intraday.get('gap_pct'), 2, True)}%；相对昨收 {_fmt(intraday.get('morning_return_pct'), 2, True)}%；日内区间 {_fmt(intraday.get('day_range_pct'), 2)}%。"
    )
    ind = market_block.get("indicators") or {}
    lines.append(
        f"- 30 分钟指标：MA5 {_fmt(ind.get('ma5'), 2)} / MA20 {_fmt(ind.get('ma20'), 2)} / MA60 {_fmt(ind.get('ma60'), 2)}；MACD DIF {_fmt(ind.get('dif'), 4)} / DEA {_fmt(ind.get('dea'), 4)}；RSI6 {_fmt(ind.get('rsi6'), 2)}。"
    )
    signals = market_block.get("signals") or []
    if signals:
        lines.append("- 规则信号：" + "；".join(str(s.get("label")) for s in signals[:5]))
    features = daily.get("features") or {}
    lines.append(
        f"- 日线背景（截至 {daily.get('as_of') or '—'}）：20 日收益 {_fmt(features.get('return_20d_pct'), 2, True)}%；20 日年化波动 {_fmt(features.get('volatility_20d_annualized_pct'), 2)}%；20 日上涨占比 {_fmt(features.get('up_ratio_20d_pct'), 1)}%；60 日最大回撤 {_fmt(features.get('max_drawdown_60d_pct'), 2)}%。"
    )
    lines.append(
        f"- 盘面状态代理（近 20 个交易日日线，n={daily_stats.get('window_bars', 0)}）：μ_ret={_fmt(daily_stats.get('mu_ret'), 6)}，σ_vol={_fmt(daily_stats.get('sigma_vol'), 6)}，P_up={_fmt(daily_stats.get('p_up'), 3)}，Z_in={_fmt(daily_stats.get('z_in'), 3, True)}。"
    )
    lines.append("")
    lines.append("## 四、融合研判")
    lines.append("")
    lines.append("本报告采用**保底路线（未接入 KiT）**的透明度量口径：")
    lines.append("")
    lines.append(
        f"- 盘面状态代理 `Z_in = 1.5 × μ_ret/(σ_vol+0.001) + 2.0 × (P_up−0.5)` = **{_fmt(fusion.get('z_in'), 3, True)}**（μ_ret/σ_vol/P_up 为近 20 个交易日日线统计，不是 KiT 的未来路径统计）。"
    )
    lines.append(f"- 场外贡献 `Z_ext = 0.8 × S_ext × I_ext/(1+D_ext)` = **{_fmt(fusion.get('z_ext'), 3, True)}**。")
    lines.append(
        f"- 综合得分 `Z = Z_in + Z_ext` = **{_fmt(fusion.get('z'), 3, True)}**；综合情绪指数 `CSI = 100 × sigmoid(Z)` = **{_fmt(fusion.get('csi'), 1)}**。"
    )
    lines.append("")
    lines.append(f"**结论：{fusion.get('direction')}；{fusion.get('consistency')}。**")
    lines.append("")
    lines.append(
        "- 说明：CSI 未经过样本外校准，**不是上涨概率**；所有数值均可回溯到上述证据与行情。行情/资讯来自公开接口，可能存在延迟、缺失或摘要不完整；情绪规则对语气与语境理解有限。仅供课程研究，不构成投资建议。"
    )
    return "\n".join(lines) + "\n"


def build_analysis(
    symbol: str,
    anchor: str | None = None,
    window_hours: float = aligner.DEFAULT_WINDOW_HOURS,
    now: datetime | None = None,
    calendar: set[str] | None = None,
) -> dict[str, Any]:
    """Build the complete stage-4 FeatureSnapshot and markdown report."""
    try:
        window_value = float(window_hours)
    except (TypeError, ValueError) as exc:
        raise ValueError("window_hours 必须是数字") from exc
    if not (1.0 <= window_value <= 240.0):
        raise ValueError("window_hours 需在 1–240 之间")
    instrument = normalize_symbol(symbol)
    anchor_dt, anchor_requested = aligner.resolve_anchor(anchor, now=now, calendar=calendar)
    window_start = anchor_dt - timedelta(hours=window_value)
    if calendar is None:
        _, calendar_source = aligner.load_calendar()
    else:
        calendar_source = "provided"
    market_block = build_market_snapshot(instrument, anchor_dt)
    text = build_text_snapshot(instrument.code, anchor_dt, window_start, calendar=calendar)

    published_ok = True
    available_ok = True
    for item in text["items"]:
        published = aligner.parse_datetime(item.get("published_at"))
        available = aligner.parse_datetime(item.get("available_at"))
        if published is None or published > anchor_dt:
            published_ok = False
        if available is None or available > anchor_dt:
            available_ok = False
    last_bar_close = aligner.bar_close_time(str(market_block["anchor_bar"]["time"]), "30m")
    kline_ok = last_bar_close <= anchor_dt
    current = now or datetime.now(SHANGHAI)
    current = current.astimezone(SHANGHAI) if current.tzinfo else current.replace(tzinfo=SHANGHAI)
    assertions = {
        "all_published_le_anchor": published_ok,
        "all_available_le_anchor": available_ok,
        "kline_all_closed_le_anchor": kline_ok,
        "anchor_not_in_future": anchor_dt <= current + timedelta(seconds=2),
        "no_future_items_used": bool(published_ok and available_ok and kline_ok),
        "checked_items": len(text["items"]),
    }
    if not (published_ok and available_ok and kline_ok):
        raise ValueError("时间对齐断言失败：检测到晚于 anchor 的信息，已拒绝生成报告")

    fusion = build_fusion(market_block, text["window"])
    kit16_snapshot = kit16.find_snapshot(instrument.code, anchor_dt)
    basis = {
        "anchor": anchor_dt.isoformat(),
        "window_hours": window_value,
        "market_last_bar": market_block.get("anchor_bar"),
        "market_daily_as_of": (market_block.get("daily_context") or {}).get("as_of"),
        "items": [(item.get("content_hash"), item.get("weight")) for item in text["items"]],
        "quant_version": QUANT_VERSION,
        "fusion_version": FUSION_VERSION,
    }
    snapshot_hash = hashlib.sha1(json.dumps(basis, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8")).hexdigest()[:16]
    meta = {
        "code": instrument.code,
        "symbol": instrument.symbol,
        "name": market_block.get("name") or instrument.name_or_code,
        "industry": market_block.get("industry") or "",
        "anchor_ts": anchor_dt.isoformat(),
        "anchor_requested": anchor_requested,
        "freq": "30m",
        "window_hours": window_value,
        "window_start": window_start.isoformat(),
        "anchor_bar_count": market_block.get("anchor_bar_count"),
        "kline_last_bar_ts": market_block["anchor_bar"].get("time"),
        "calendar_source": calendar_source,
        "generated_at": datetime.now(SHANGHAI).isoformat(timespec="seconds"),
        "methods": {"align": ALIGNMENT_VERSION, "quant": QUANT_VERSION, "fusion": FUSION_VERSION,
                    "kit16": kit16.SNAPSHOT_VERSION if kit16_snapshot else None},
        "snapshot_hash": snapshot_hash,
        "assertions": assertions,
    }
    report_md = _build_report(meta, market_block, text, fusion)
    if kit16_snapshot:
        report_md += kit16.report_section(kit16_snapshot)
    return {
        "meta": meta,
        "assertions": assertions,
        "market": market_block,
        "text": text,
        "fusion": fusion,
        "kit16": kit16_snapshot,
        "report_md": report_md,
    }
