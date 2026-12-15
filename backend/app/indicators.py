"""Quantitative features and technical indicators.

All calculations use only data up to each bar (no future information). The
functions are pure pandas/numpy transforms so they can be unit tested without
any network access.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from app.symbols import Instrument, limit_pct


def _clean(value: Any, digits: int = 4) -> float | None:
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(number) or math.isinf(number):
        return None
    return round(number, digits)


def _cross_state(series_a: pd.Series, series_b: pd.Series, lookback: int = 3) -> tuple[str | None, int | None]:
    diff = series_a - series_b
    for i in range(len(diff) - 1, max(0, len(diff) - lookback - 1), -1):
        if i < 1:
            break
        previous = diff.iloc[i - 1]
        current = diff.iloc[i]
        if pd.isna(previous) or pd.isna(current):
            continue
        if previous <= 0 < current:
            return "golden", i
        if previous >= 0 > current:
            return "death", i
    return None, None


def _rsi(close: pd.Series, period: int) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0)
    absolute = delta.abs()
    avg_gain = gain.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    avg_abs = absolute.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    result = 100 * avg_gain / avg_abs.replace(0, np.nan)
    result = result.where(avg_abs != 0, 50.0)
    return result.clip(lower=0, upper=100)


def compute_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Add MA / BOLL / MACD / RSI / volume indicators to an OHLCV frame."""
    out = df.copy()
    for column in ("open", "high", "low", "close", "volume", "amount", "turnover_rate"):
        if column not in out.columns:
            out[column] = np.nan
        out[column] = pd.to_numeric(out[column], errors="coerce")
    out = out.sort_values("time").reset_index(drop=True)

    close = out["close"]
    for window in (5, 10, 20, 60):
        out[f"ma{window}"] = close.rolling(window, min_periods=window).mean()

    out["boll_mid"] = close.rolling(20, min_periods=20).mean()
    std20 = close.rolling(20, min_periods=20).std(ddof=0)
    out["boll_upper"] = out["boll_mid"] + 2 * std20
    out["boll_lower"] = out["boll_mid"] - 2 * std20

    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    out["dif"] = ema12 - ema26
    out["dea"] = out["dif"].ewm(span=9, adjust=False).mean()
    # Tongdaxin convention: the MACD histogram is 2 * (DIF - DEA).
    out["macd"] = 2 * (out["dif"] - out["dea"])

    for period in (6, 12, 24):
        out[f"rsi{period}"] = _rsi(close, period)

    volume = out["volume"]
    out["volume_ma5"] = volume.rolling(5, min_periods=5).mean()
    out["volume_ma10"] = volume.rolling(10, min_periods=10).mean()
    out["volume_ratio"] = volume / volume.rolling(5, min_periods=5).mean().shift(1)

    previous_close = close.shift(1)
    out["change_pct"] = (close / previous_close - 1) * 100
    out["amplitude"] = (out["high"] - out["low"]) / previous_close * 100
    # The first bar has no previous close; keep the provider supplied change if any.
    if "change_pct" not in df.columns:
        out.loc[0, "change_pct"] = np.nan
    return out


def indicator_snapshot(df: pd.DataFrame) -> dict[str, Any]:
    """Latest indicator values and human-readable, rule-based interpretations."""
    if df.empty:
        return {"latest": {}, "signals": [], "as_of": None}
    last = df.iloc[-1]
    prev = df.iloc[-2] if len(df) > 1 else None
    latest = {
        "as_of": str(last["time"]),
        "close": _clean(last["close"], 3),
        "ma5": _clean(last.get("ma5"), 3),
        "ma10": _clean(last.get("ma10"), 3),
        "ma20": _clean(last.get("ma20"), 3),
        "ma60": _clean(last.get("ma60"), 3),
        "boll_upper": _clean(last.get("boll_upper"), 3),
        "boll_mid": _clean(last.get("boll_mid"), 3),
        "boll_lower": _clean(last.get("boll_lower"), 3),
        "dif": _clean(last.get("dif"), 4),
        "dea": _clean(last.get("dea"), 4),
        "macd": _clean(last.get("macd"), 4),
        "rsi6": _clean(last.get("rsi6"), 2),
        "rsi12": _clean(last.get("rsi12"), 2),
        "rsi24": _clean(last.get("rsi24"), 2),
        "volume_ratio": _clean(last.get("volume_ratio"), 2),
        "change_pct": _clean(last.get("change_pct"), 2),
    }
    signals: list[dict[str, Any]] = []
    close = latest["close"]

    ma5, ma10, ma20, ma60 = (latest["ma5"], latest["ma10"], latest["ma20"], latest["ma60"])
    if None not in (ma5, ma10, ma20, ma60):
        if ma5 > ma10 > ma20 > ma60:
            signals.append({"indicator": "MA", "label": "均线多头排列", "tone": "bullish", "detail": "MA5 > MA10 > MA20 > MA60"})
        elif ma5 < ma10 < ma20 < ma60:
            signals.append({"indicator": "MA", "label": "均线空头排列", "tone": "bearish", "detail": "MA5 < MA10 < MA20 < MA60"})
        else:
            position = "上方" if close >= ma20 else "下方"
            signals.append({"indicator": "MA", "label": f"价格位于 MA20 {position}", "tone": "bullish" if close >= ma20 else "bearish", "detail": f"MA20 {ma20:.2f}"})
    ma_state, ma_index = _cross_state(df["ma5"], df["ma10"], lookback=3)
    if ma_state and ma_index is not None:
        label = "MA5 上穿 MA10（金叉）" if ma_state == "golden" else "MA5 下穿 MA10（死叉）"
        signals.append({"indicator": "MA", "label": label, "tone": "bullish" if ma_state == "golden" else "bearish", "detail": str(df.iloc[ma_index]["time"])})

    dif, dea = latest["dif"], latest["dea"]
    if dif is not None and dea is not None:
        macd_state, macd_index = _cross_state(df["dif"], df["dea"], lookback=3)
        if macd_state == "golden" and macd_index is not None:
            signals.append({"indicator": "MACD", "label": "MACD 金叉", "tone": "bullish", "detail": str(df.iloc[macd_index]["time"])})
        elif macd_state == "death" and macd_index is not None:
            signals.append({"indicator": "MACD", "label": "MACD 死叉", "tone": "bearish", "detail": str(df.iloc[macd_index]["time"])})
        else:
            tone = "bullish" if dif > dea else "bearish"
            label = "MACD 多头" if dif > dea else "MACD 空头"
            signals.append({"indicator": "MACD", "label": label, "tone": tone, "detail": f"DIF {dif:.3f} / DEA {dea:.3f}"})

    rsi6 = latest["rsi6"]
    if rsi6 is not None:
        if rsi6 >= 80:
            signals.append({"indicator": "RSI", "label": "RSI6 超买", "tone": "warning", "detail": f"RSI6 {rsi6:.1f}"})
        elif rsi6 <= 20:
            signals.append({"indicator": "RSI", "label": "RSI6 超卖", "tone": "warning", "detail": f"RSI6 {rsi6:.1f}"})
        elif rsi6 >= 70:
            signals.append({"indicator": "RSI", "label": "RSI6 偏热", "tone": "warning", "detail": f"RSI6 {rsi6:.1f}"})
        elif rsi6 <= 30:
            signals.append({"indicator": "RSI", "label": "RSI6 偏冷", "tone": "neutral", "detail": f"RSI6 {rsi6:.1f}"})
        else:
            signals.append({"indicator": "RSI", "label": "RSI6 中性区间", "tone": "neutral", "detail": f"RSI6 {rsi6:.1f}"})

    upper, mid, lower = latest["boll_upper"], latest["boll_mid"], latest["boll_lower"]
    if None not in (upper, mid, lower) and close is not None:
        bandwidth = (upper - lower) / mid * 100 if mid else None
        if close > upper:
            signals.append({"indicator": "BOLL", "label": "价格突破布林上轨", "tone": "warning", "detail": f"上轨 {upper:.2f}"})
        elif close < lower:
            signals.append({"indicator": "BOLL", "label": "价格跌破布林下轨", "tone": "warning", "detail": f"下轨 {lower:.2f}"})
        elif close >= mid:
            signals.append({"indicator": "BOLL", "label": "价格运行于布林中轨上方", "tone": "bullish", "detail": f"中轨 {mid:.2f} · 带宽 {bandwidth:.2f}%" if bandwidth is not None else f"中轨 {mid:.2f}"})
        else:
            signals.append({"indicator": "BOLL", "label": "价格运行于布林中轨下方", "tone": "bearish", "detail": f"中轨 {mid:.2f} · 带宽 {bandwidth:.2f}%" if bandwidth is not None else f"中轨 {mid:.2f}"})

    volume_ratio = latest["volume_ratio"]
    if volume_ratio is not None:
        if volume_ratio >= 2:
            signals.append({"indicator": "VOL", "label": "成交量显著放大", "tone": "warning", "detail": f"{volume_ratio:.2f}× 5日均量"})
        elif volume_ratio <= 0.5:
            signals.append({"indicator": "VOL", "label": "成交量明显萎缩", "tone": "neutral", "detail": f"{volume_ratio:.2f}× 5日均量"})
    return {"latest": latest, "signals": signals, "as_of": latest["as_of"]}


def compute_features(df: pd.DataFrame, bars_per_year: float | None = 250) -> dict[str, Any]:
    """Historical return / volatility / breadth / price-range features."""
    close = pd.to_numeric(df["close"], errors="coerce").dropna()
    if close.empty:
        return {}
    returns = close.pct_change()
    log_returns = np.log(close / close.shift(1))

    def total_return(bars: int) -> float | None:
        if len(close) <= bars:
            return None
        base = close.iloc[-bars - 1]
        if base == 0 or pd.isna(base):
            return None
        return _clean((close.iloc[-1] / base - 1) * 100, 2)

    window20 = close.tail(20)
    quantiles = window20.quantile([0.05, 0.25, 0.5, 0.75, 0.95]).tolist() if len(window20) >= 5 else [np.nan] * 5
    vol_window = log_returns.tail(20).dropna()
    volatility = None
    if bars_per_year and len(vol_window) >= 5:
        volatility = _clean(vol_window.std(ddof=1) * math.sqrt(bars_per_year) * 100, 2)
    drawdown = None
    if len(close) >= 2:
        window60 = close.tail(60)
        drawdown = _clean((window60 / window60.cummax() - 1).min() * 100, 2)
    turnover = None
    if "turnover_rate" in df.columns:
        turnover_values = pd.to_numeric(df["turnover_rate"], errors="coerce").tail(5).dropna()
        if not turnover_values.empty:
            turnover = _clean(turnover_values.mean(), 2)
    volume_ratio = None
    if "volume_ratio" in df.columns:
        volume_ratio = _clean(pd.to_numeric(df["volume_ratio"], errors="coerce").iloc[-1], 2)

    return {
        "as_of": str(df.iloc[-1]["time"]),
        "bars": int(len(df)),
        "return_1d_pct": total_return(1),
        "return_5d_pct": total_return(5),
        "return_20d_pct": total_return(20),
        "return_60d_pct": total_return(60),
        "period_return_pct": _clean((close.iloc[-1] / close.iloc[0] - 1) * 100, 2) if len(close) > 1 else None,
        "volatility_20d_annualized_pct": volatility,
        "up_ratio_20d_pct": _clean((returns.tail(20) > 0).mean() * 100, 2) if returns.tail(20).notna().any() else None,
        "price_q05": _clean(quantiles[0], 3),
        "price_q25": _clean(quantiles[1], 3),
        "price_median": _clean(quantiles[2], 3),
        "price_q75": _clean(quantiles[3], 3),
        "price_q95": _clean(quantiles[4], 3),
        "price_window": 20,
        "max_drawdown_60d_pct": drawdown,
        "avg_turnover_5d_pct": turnover,
        "volume_ratio": volume_ratio,
    }


def detect_anomalies(
    df: pd.DataFrame,
    instrument: Instrument,
    period: str = "day",
    name: str | None = None,
) -> list[dict[str, Any]]:
    """Find limit moves, abnormal volume, large moves and gaps."""
    if df.empty:
        return []
    anomalies: list[dict[str, Any]] = []
    is_daily = period == "day"
    is_weekly_or_monthly = period in {"week", "month"}
    limit = limit_pct(instrument, name)
    display_name = (name or "").upper()
    new_listing = display_name.startswith(("N", "C"))

    for i in range(len(df)):
        row = df.iloc[i]
        time_value = str(row["time"])
        change_pct = _clean(row.get("change_pct"), 2)
        volume_ratio = _clean(row.get("volume_ratio"), 2)
        prev_close = float(df.iloc[i - 1]["close"]) if i > 0 else None
        base = {
            "time": time_value,
            "close": _clean(row.get("close"), 3),
            "change_pct": change_pct,
            "volume_ratio": volume_ratio,
        }

        limit_event = False
        if is_daily and i > 0 and limit is not None and not new_listing and change_pct is not None:
            threshold = limit - 0.25
            near_high = float(row["close"]) >= float(row["high"]) - 0.011
            near_low = float(row["close"]) <= float(row["low"]) + 0.011
            if change_pct >= threshold and near_high:
                anomalies.append({**base, "type": "limit_up", "label": "涨停", "severity": "high"})
                limit_event = True
            elif change_pct <= -threshold and near_low:
                anomalies.append({**base, "type": "limit_down", "label": "跌停", "severity": "high"})
                limit_event = True

        if is_daily and i > 0 and change_pct is not None and not new_listing and not limit_event:
            threshold = 5.0
            if abs(change_pct) >= threshold:
                anomalies.append({**base, "type": "big_move", "label": f"{'大涨' if change_pct > 0 else '大跌'} {abs(change_pct):.1f}%", "severity": "medium"})

        if is_daily and i > 0 and prev_close and not new_listing and not limit_event:
            gap_pct = (float(row["open"]) / prev_close - 1) * 100
            if abs(gap_pct) >= 3.0:
                label = f"跳空{'高开' if gap_pct > 0 else '低开'} {abs(gap_pct):.1f}%"
                anomalies.append({**base, "type": "gap_up" if gap_pct > 0 else "gap_down", "label": label, "severity": "medium"})

        volume_threshold = 2.0 if is_daily else 3.0
        if volume_ratio is not None and volume_ratio >= volume_threshold:
            severity = "high" if volume_ratio >= 3 else "medium"
            anomalies.append({**base, "type": "volume_spike", "label": f"异常放量 {volume_ratio:.1f}×", "severity": severity, "volume_ratio": volume_ratio})

    if not is_daily:
        anomalies = anomalies[-12:]
    if is_weekly_or_monthly:
        anomalies = anomalies[-40:]
    return anomalies[-60:]


def dataframe_to_points(df: pd.DataFrame) -> list[dict[str, Any]]:
    points: list[dict[str, Any]] = []
    columns = [
        "open", "high", "low", "close", "volume", "amount", "change_pct", "amplitude", "turnover_rate",
        "ma5", "ma10", "ma20", "ma60", "boll_upper", "boll_mid", "boll_lower",
        "dif", "dea", "macd", "rsi6", "rsi12", "rsi24", "volume_ma5", "volume_ma10", "volume_ratio",
    ]
    for _, row in df.iterrows():
        point: dict[str, Any] = {"time": str(row["time"])}
        for column in columns:
            value = row.get(column)
            if column in {"volume", "volume_ma5", "volume_ma10"}:
                if value is None or pd.isna(value):
                    point[column] = None
                else:
                    point[column] = int(round(float(value)))
            elif column in {"open", "high", "low", "close", "boll_upper", "boll_mid", "boll_lower"}:
                point[column] = _clean(value, 3)
            elif column in {"change_pct", "amplitude", "turnover_rate", "rsi6", "rsi12", "rsi24", "volume_ratio"}:
                point[column] = _clean(value, 2)
            elif column in {"dif", "dea", "macd"}:
                point[column] = _clean(value, 4)
            else:
                point[column] = _clean(value, 2)
        points.append(point)
    return points
