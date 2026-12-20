"""Real A-share market data access layer for Pulse.

AkShare is the preferred open-source source (Tencent / Sina / Eastmoney
endpoints). Every public fetch also has at least one independent HTTP fallback
and a bounded on-disk cache, so a temporary upstream rate limit degrades to a
clearly-marked stale snapshot instead of fabricated data.
"""
from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Callable
from zoneinfo import ZoneInfo

import httpx
import numpy as np
import pandas as pd

from app.indicators import (
    compute_features,
    compute_indicators,
    dataframe_to_points,
    detect_anomalies,
    indicator_snapshot,
)
from app.symbols import (
    EXCHANGE_NAMES,
    INDEX_NAMES,
    Instrument,
    instrument_from_search,
    limit_pct,
    normalize_symbol,
)

logger = logging.getLogger("pulse.market")

SHANGHAI = ZoneInfo("Asia/Shanghai")
CACHE_DIR = Path(
    os.getenv(
        "MARKET_CACHE_DIR",
        Path(__file__).resolve().parents[1] / "data" / "market_cache",
    )
)
CACHE_VERSION = "market-v1"
MINUTE_PERIODS = {"1m": "1", "5m": "5", "15m": "15", "30m": "30", "60m": "60"}
KLINE_PERIODS = {"day", "week", "month", *MINUTE_PERIODS.keys()}
RANGE_BARS = {
    "day": {"1M": 22, "3M": 66, "6M": 130, "1Y": 250, "2Y": 500, "5Y": 1200},
    "week": {"1M": 4, "3M": 13, "6M": 26, "1Y": 52, "2Y": 104, "5Y": 260},
    "month": {"1M": 1, "3M": 3, "6M": 6, "1Y": 12, "2Y": 24, "5Y": 60},
}
# Extra minute ranges are mainly used by the stage-4 analysis (30m MA60 needs
# more than the 5 trading days required by the stage-3 chart).
MINUTE_RANGE_DAYS = {"1D": 1, "5D": 5}
EXTENDED_MINUTE_RANGE_DAYS = {"30m": {"1M": 22, "3M": 66, "6M": 130}}
COMPARE_BARS = {"1M": 22, "3M": 66, "6M": 130, "1Y": 250, "2Y": 500}
OVERVIEW_INDICES = ["SH000001", "SZ399001", "SZ399006", "SH000300"]
POPULAR = [
    ("SH600519", "贵州茅台"),
    ("SZ300750", "宁德时代"),
    ("SZ002594", "比亚迪"),
    ("SZ300308", "中际旭创"),
    ("SZ300059", "东方财富"),
    ("SH601318", "中国平安"),
    ("SH000300", "沪深300"),
    ("SZ399001", "深证成指"),
]
SEARCH_TOKEN = "D43BF722C8E33BDC906FB84D85E326E8"


class MarketDataError(RuntimeError):
    """Raised when every upstream source for a required dataset failed."""


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def _now() -> datetime:
    return datetime.now(SHANGHAI)


def _now_iso() -> str:
    return _now().isoformat(timespec="seconds")


def _to_float(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, str):
        text = value.strip()
        if text in {"", "-", "--", "None", "nan"}:
            return None
        value = text
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number):
        return None
    return number


def _round(value: Any, digits: int = 2) -> float | None:
    number = _to_float(value)
    return None if number is None else round(number, digits)


def _iso_from_compact(value: str) -> str:
    try:
        return datetime.strptime(value, "%Y%m%d%H%M%S").replace(tzinfo=SHANGHAI).isoformat(timespec="seconds")
    except (TypeError, ValueError):
        return _now_iso()


def _today_text() -> str:
    return _now().date().isoformat()


# ---------------------------------------------------------------------------
# Cache (memory + disk, stale fallback)
# ---------------------------------------------------------------------------


class _MarketCache:
    def __init__(self) -> None:
        self._memory: dict[str, tuple[float, Any]] = {}
        self._lock = threading.RLock()
        self._disk_ok = True
        try:
            CACHE_DIR.mkdir(parents=True, exist_ok=True)
        except OSError:
            self._disk_ok = False

    def _path(self, key: str) -> Path:
        digest = hashlib.sha1(f"{CACHE_VERSION}:{key}".encode("utf-8")).hexdigest()
        return CACHE_DIR / f"{digest}.json"

    def get(self, key: str, ttl: int) -> dict[str, Any] | None:
        now = time.time()
        with self._lock:
            memory = self._memory.get(key)
            if memory and now - memory[0] <= ttl:
                return {"value": memory[1], "stale": False}
        if not self._disk_ok:
            return None
        path = self._path(key)
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        saved_at = float(payload.get("ts") or 0)
        if now - saved_at > 7 * 24 * 3600:
            return None
        value = payload.get("value")
        with self._lock:
            self._memory[key] = (saved_at, value)
        return {"value": value, "stale": now - saved_at > ttl}

    def set(self, key: str, value: Any) -> None:
        now = time.time()
        with self._lock:
            self._memory[key] = (now, value)
        if not self._disk_ok:
            return
        path = self._path(key)
        try:
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps({"ts": now, "value": value}, ensure_ascii=False), encoding="utf-8")
            os.replace(tmp, path)
        except (OSError, TypeError, ValueError):
            logger.debug("cache write failed for %s", key)


CACHE = _MarketCache()


def _cached(key: str, ttl: int, loader: Callable[[], Any]) -> tuple[Any, bool]:
    entry = CACHE.get(key, ttl)
    if entry and not entry["stale"]:
        return entry["value"], False
    try:
        value = loader()
    except Exception as exc:  # noqa: BLE001 - fall back to a labelled stale snapshot
        if entry:
            logger.warning("source failed for %s, serving stale cache: %s", key, exc)
            return entry["value"], True
        raise
    try:
        CACHE.set(key, value)
    except Exception:  # noqa: BLE001
        logger.debug("cache set failed for %s", key, exc_info=True)
    return value, False


# ---------------------------------------------------------------------------
# HTTP helpers
# ---------------------------------------------------------------------------

_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/131.0 Safari/537.36"
    ),
    "Accept": "*/*",
}


def _http_get(
    url: str,
    params: dict[str, Any] | None = None,
    *,
    referer: str | None = None,
    encoding: str | None = None,
    timeout: float = 12.0,
    retries: int = 2,
) -> str:
    headers = dict(_HEADERS)
    if referer:
        headers["Referer"] = referer
    last_error: Exception | None = None
    for attempt in range(retries):
        try:
            response = httpx.get(
                url,
                params=params,
                headers=headers,
                timeout=timeout,
                follow_redirects=True,
            )
            response.raise_for_status()
            if encoding:
                return response.content.decode(encoding, errors="replace")
            return response.text
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            if attempt + 1 < retries:
                time.sleep(0.25 * (attempt + 1))
    host = url.split("//", 1)[-1].split("/", 1)[0]
    raise MarketDataError(f"请求 {host} 失败（{type(last_error).__name__}）")


def _http_json(
    url: str,
    params: dict[str, Any] | None = None,
    *,
    referer: str | None = None,
    timeout: float = 12.0,
    retries: int = 2,
) -> dict[str, Any]:
    text = _http_get(url, params, referer=referer, timeout=timeout, retries=retries)
    try:
        payload = json.loads(text)
    except ValueError as exc:
        raise MarketDataError("行情源返回了无法解析的内容") from exc
    if not isinstance(payload, dict):
        raise MarketDataError("行情源返回格式异常")
    return payload


# ---------------------------------------------------------------------------
# AkShare lazy import
# ---------------------------------------------------------------------------

_AK_LOCK = threading.Lock()
_AK_MODULE: Any = None


def _ak() -> Any:
    global _AK_MODULE
    if _AK_MODULE is None:
        with _AK_LOCK:
            if _AK_MODULE is None:
                import akshare as ak  # imported lazily to keep API start-up fast

                _AK_MODULE = ak
    return _AK_MODULE


def _ak_adjust(adjust: str) -> str:
    return {"qfq": "qfq", "hfq": "hfq", "none": "", "": ""}.get(adjust, "qfq")


def _normalize_adjust(adjust: str | None, instrument: Instrument) -> str:
    value = (adjust or "qfq").strip().lower()
    if value in {"", "none", "no", "raw"}:
        value = "none"
    if value not in {"qfq", "hfq", "none"}:
        raise ValueError("复权方式仅支持 qfq / hfq / none")
    if instrument.is_index:
        return "none"
    return value


# ---------------------------------------------------------------------------
# Daily bars (full history, cached)
# ---------------------------------------------------------------------------

_TX_DAILY_KEYS = ("date", "open", "close", "high", "low", "volume", "turnover", "amount")


def _rows_from_tx_frame(frame: pd.DataFrame) -> list[dict[str, Any]]:
    if frame is None or frame.empty:
        return []
    frame = frame.rename(
        columns={
            "日期": "date",
            "开盘": "open",
            "收盘": "close",
            "最高": "high",
            "最低": "low",
            "成交量": "volume",
            "成交额": "amount",
            "换手率": "turnover",
        }
    )
    rows: list[dict[str, Any]] = []
    for _, row in frame.iterrows():
        time_value = row.get("date") or row.get("日期")
        if time_value is None or pd.isna(time_value):
            continue
        time_text = str(time_value)[:10]
        open_value = _to_float(row.get("open"))
        close_value = _to_float(row.get("close"))
        high_value = _to_float(row.get("high"))
        low_value = _to_float(row.get("low"))
        if None in (open_value, close_value, high_value, low_value):
            continue
        volume = _to_float(row.get("volume"))
        turnover = _to_float(row.get("turnover"))
        rows.append(
            {
                "time": time_text,
                "open": open_value,
                "high": high_value,
                "low": low_value,
                "close": close_value,
                "volume": round(volume) if volume is not None else 0,
                "amount": _to_float(row.get("amount")),
                "turnover_rate": round(turnover * 100, 4) if turnover is not None else None,
            }
        )
    return rows


def _rows_from_em_frame(frame: pd.DataFrame) -> list[dict[str, Any]]:
    """Convert Eastmoney/AkShare Chinese columns; volume is in lots (手)."""
    if frame is None or frame.empty:
        return []
    frame = frame.rename(
        columns={
            "日期": "date",
            "开盘": "open",
            "收盘": "close",
            "最高": "high",
            "最低": "low",
            "成交量": "volume",
            "成交额": "amount",
            "换手率": "turnover_rate",
        }
    )
    rows: list[dict[str, Any]] = []
    for _, row in frame.iterrows():
        time_value = row.get("date")
        if time_value is None or pd.isna(time_value):
            continue
        volume = _to_float(row.get("volume"))
        rows.append(
            {
                "time": str(time_value)[:10],
                "open": _to_float(row.get("open")),
                "high": _to_float(row.get("high")),
                "low": _to_float(row.get("low")),
                "close": _to_float(row.get("close")),
                "volume": round(volume * 100) if volume is not None else 0,
                "amount": _to_float(row.get("amount")),
                "turnover_rate": _to_float(row.get("turnover_rate")),
            }
        )
    return [row for row in rows if None not in (row["open"], row["high"], row["low"], row["close"])]


def _rows_from_em_kline_payload(payload: dict[str, Any]) -> list[dict[str, Any]]:
    data = payload.get("data") or {}
    klines = data.get("klines") or []
    rows: list[dict[str, Any]] = []
    for item in klines:
        fields = str(item).split(",")
        if len(fields) < 7:
            continue
        volume = _to_float(fields[5])
        rows.append(
            {
                "time": fields[0][:10] if " " not in fields[0] else fields[0][:16],
                "open": _to_float(fields[1]),
                "close": _to_float(fields[2]),
                "high": _to_float(fields[3]),
                "low": _to_float(fields[4]),
                "volume": round(volume * 100) if volume is not None else 0,
                "amount": _to_float(fields[6]),
                "turnover_rate": _to_float(fields[10]) if len(fields) > 10 else None,
            }
        )
    return [row for row in rows if None not in (row["open"], row["high"], row["low"], row["close"])]


def _fetch_em_kline(
    secid: str,
    *,
    klt: str = "101",
    fqt: str = "1",
    lmt: int = 3200,
    beg: str = "0",
    end: str = "20500101",
) -> list[dict[str, Any]]:
    payload = _http_json(
        "https://push2his.eastmoney.com/api/qt/stock/kline/get",
        {
            "secid": secid,
            "fields1": "f1,f2,f3,f4,f5,f6",
            "fields2": "f51,f52,f53,f54,f55,f56,f57,f58,f59,f60,f61",
            "klt": klt,
            "fqt": fqt,
            "beg": beg,
            "end": end,
            "lmt": str(lmt),
        },
        referer="https://quote.eastmoney.com/",
    )
    rows = _rows_from_em_kline_payload(payload)
    if len(rows) < 2:
        raise MarketDataError("东方财富 K 线为空")
    return rows


def _fetch_tencent_daily(inst: Instrument, adjust: str, count: int = 3200) -> list[dict[str, Any]]:
    fq = "qfq" if adjust == "qfq" else "hfq" if adjust == "hfq" else ""
    payload = _http_json(
        "https://web.ifzq.gtimg.cn/appstock/app/fqkline/get",
        {"param": f"{inst.tencent},day,,,{count},{fq}"},
        referer="https://gu.qq.com/",
    )
    node = ((payload.get("data") or {}).get(inst.tencent) or {})
    series = node.get("qfqday") or node.get("hfqday") or node.get("day") or []
    rows: list[dict[str, Any]] = []
    for item in series:
        if not isinstance(item, list) or len(item) < 6:
            continue
        volume = _to_float(item[5])
        rows.append(
            {
                "time": str(item[0])[:10],
                "open": _to_float(item[1]),
                "close": _to_float(item[2]),
                "high": _to_float(item[3]),
                "low": _to_float(item[4]),
                "volume": round(volume * 100) if volume is not None else 0,
                "amount": None,
                "turnover_rate": None,
            }
        )
    rows = [row for row in rows if None not in (row["open"], row["high"], row["low"], row["close"])]
    if len(rows) < 2:
        raise MarketDataError("腾讯日线为空")
    return rows


def _load_daily_bars(inst: Instrument, adjust: str) -> dict[str, Any]:
    start = (_now().date() - timedelta(days=365 * 12 + 90)).strftime("%Y%m%d")
    end = (_now().date() + timedelta(days=1)).strftime("%Y%m%d")
    errors: list[str] = []

    # 1. AkShare -> Tencent (stable, supports long history and qfq)
    try:
        ak = _ak()
        if inst.is_index:
            frame = ak.index_zh_daily_tx(symbol=inst.tencent, start_date=start, end_date=end)
        else:
            frame = ak.stock_zh_a_hist_tx(
                symbol=inst.tencent,
                start_date=start,
                end_date=end,
                adjust=_ak_adjust(adjust),
            )
        rows = _rows_from_tx_frame(frame)
        if len(rows) >= 2:
            return {"rows": rows, "source": "AkShare · 腾讯财经", "fetched_at": _now_iso()}
        errors.append("AkShare 腾讯日线为空")
    except Exception as exc:  # noqa: BLE001
        errors.append(f"AkShare 腾讯日线: {type(exc).__name__}")

    # 2. Direct Tencent K-line
    try:
        rows = _fetch_tencent_daily(inst, adjust)
        return {"rows": rows, "source": "腾讯财经", "fetched_at": _now_iso()}
    except Exception as exc:  # noqa: BLE001
        errors.append(f"腾讯日线: {type(exc).__name__}")

    # 3. Direct Eastmoney K-line
    if inst.is_index or adjust == "none":
        fqt = "0"
    elif adjust == "hfq":
        fqt = "2"
    else:
        fqt = "1"
    try:
        rows = _fetch_em_kline(inst.secid, klt="101", fqt=fqt, lmt=3200, beg=start, end=end)
        return {"rows": rows, "source": "东方财富", "fetched_at": _now_iso()}
    except Exception as exc:  # noqa: BLE001
        errors.append(f"东方财富日线: {type(exc).__name__}")

    # 4. AkShare -> Eastmoney
    try:
        ak = _ak()
        if inst.is_index:
            frame = ak.index_zh_daily_em(symbol=inst.tencent, start_date=start, end_date=end)
        else:
            frame = ak.stock_zh_a_hist_em(
                symbol=inst.code,
                period="daily",
                start_date=start,
                end_date=end,
                adjust=_ak_adjust(adjust),
            )
        rows = _rows_from_em_frame(frame)
        if len(rows) >= 2:
            return {"rows": rows, "source": "AkShare · 东方财富", "fetched_at": _now_iso()}
        errors.append("AkShare 东方财富日线为空")
    except Exception as exc:  # noqa: BLE001
        errors.append(f"AkShare 东方财富日线: {type(exc).__name__}")

    raise MarketDataError("日线数据暂不可用（" + "；".join(errors[-3:]) + "）")


def _daily_frame(inst: Instrument, adjust: str) -> tuple[pd.DataFrame, dict[str, Any], bool]:
    key = f"daily:{inst.symbol}:{adjust}"
    cache, stale = _cached(key, 600, lambda: _load_daily_bars(inst, adjust))
    frame = pd.DataFrame(cache["rows"])
    if frame.empty:
        raise MarketDataError("日线数据为空")
    frame["time"] = pd.to_datetime(frame["time"], errors="coerce").dt.strftime("%Y-%m-%d")
    frame = frame.dropna(subset=["time"]).drop_duplicates("time", keep="last").sort_values("time").reset_index(drop=True)
    return frame, cache, stale


def _resample_daily(frame: pd.DataFrame, period: str) -> pd.DataFrame:
    data = frame.copy()
    data["dt"] = pd.to_datetime(data["time"])
    data = data.set_index("dt").sort_index()
    rule = "W-FRI" if period == "week" else "ME"
    aggregated = data.resample(rule).agg(
        {
            "time": "last",
            "open": "first",
            "high": "max",
            "low": "min",
            "close": "last",
            "volume": lambda values: values.sum(min_count=1),
            "amount": lambda values: values.sum(min_count=1),
            "turnover_rate": "last",
        }
    )
    aggregated = aggregated.dropna(subset=["close"]).reset_index(drop=True)
    aggregated["time"] = pd.to_datetime(aggregated["time"]).dt.strftime("%Y-%m-%d")
    return aggregated[["time", "open", "high", "low", "close", "volume", "amount", "turnover_rate"]]


# ---------------------------------------------------------------------------
# Minute bars (Sina via AkShare, Eastmoney fallback)
# ---------------------------------------------------------------------------


def _rows_from_minute_frame(frame: pd.DataFrame) -> list[dict[str, Any]]:
    if frame is None or frame.empty:
        return []
    frame = frame.rename(
        columns={
            "day": "time",
            "date": "time",
            "日期": "time",
            "时间": "time",
            "开盘": "open",
            "收盘": "close",
            "最高": "high",
            "最低": "low",
            "成交量": "volume",
            "成交额": "amount",
        }
    )
    rows: list[dict[str, Any]] = []
    for _, row in frame.iterrows():
        time_value = row.get("time")
        if time_value is None or pd.isna(time_value):
            continue
        volume = _to_float(row.get("volume"))
        rows.append(
            {
                "time": str(time_value)[:16],
                "open": _to_float(row.get("open")),
                "high": _to_float(row.get("high")),
                "low": _to_float(row.get("low")),
                "close": _to_float(row.get("close")),
                "volume": round(volume) if volume is not None else 0,
                "amount": _to_float(row.get("amount")),
            }
        )
    return [row for row in rows if None not in (row["open"], row["high"], row["low"], row["close"])]


def _load_minute_bars(inst: Instrument, period: str) -> dict[str, Any]:
    errors: list[str] = []
    try:
        frame = _ak().stock_zh_a_hist_min_sina(symbol=inst.tencent, period=period, adjust="")
        rows = _rows_from_minute_frame(frame)
        if len(rows) >= 2:
            return {"rows": rows, "source": "AkShare · 新浪财经", "fetched_at": _now_iso()}
        errors.append("AkShare 新浪分钟线为空")
    except Exception as exc:  # noqa: BLE001
        errors.append(f"AkShare 新浪分钟线: {type(exc).__name__}")
    try:
        payload = _http_json(
            "https://push2his.eastmoney.com/api/qt/stock/kline/get",
            {
                "secid": inst.secid,
                "fields1": "f1,f2,f3,f4,f5,f6",
                "fields2": "f51,f52,f53,f54,f55,f56,f57,f58",
                "klt": period,
                "fqt": "0",
                "beg": "0",
                "end": "20500101",
                "lmt": "1000",
            },
            referer="https://quote.eastmoney.com/",
        )
        rows = _rows_from_em_kline_payload(payload)
        if len(rows) >= 2:
            return {"rows": rows, "source": "东方财富", "fetched_at": _now_iso()}
        errors.append("东方财富分钟线为空")
    except Exception as exc:  # noqa: BLE001
        errors.append(f"东方财富分钟线: {type(exc).__name__}")
    raise MarketDataError("分钟线数据暂不可用（" + "；".join(errors) + "）")


def _minute_frame(inst: Instrument, period: str) -> tuple[pd.DataFrame, dict[str, Any], bool]:
    key = f"minute:{inst.symbol}:{period}"
    cache, stale = _cached(key, 120, lambda: _load_minute_bars(inst, period))
    frame = pd.DataFrame(cache["rows"])
    if frame.empty:
        raise MarketDataError("分钟线数据为空")
    frame["time"] = pd.to_datetime(frame["time"], errors="coerce")
    frame = frame.dropna(subset=["time"]).drop_duplicates("time", keep="last").sort_values("time")
    frame["time"] = frame["time"].dt.strftime("%Y-%m-%d %H:%M")
    return frame.reset_index(drop=True), cache, stale


# ---------------------------------------------------------------------------
# Quotes
# ---------------------------------------------------------------------------


def _parse_tencent_quote_line(inst: Instrument, text: str) -> dict[str, Any] | None:
    match = re.search(r'v_[A-Za-z0-9_]+="([^"]*)"', text)
    if not match:
        return None
    fields = match.group(1).split("~")
    if len(fields) < 50:
        return None
    price = _to_float(fields[3])
    prev_close = _to_float(fields[4])
    if (price is None or price <= 0) and prev_close:
        price = prev_close
    if price is None:
        return None
    name = fields[1] or inst.name_or_code
    change = _to_float(fields[31])
    change_pct = _to_float(fields[32])
    if change is None and prev_close:
        change = round(price - prev_close, 4)
    if change_pct is None and prev_close:
        change_pct = round((price / prev_close - 1) * 100, 4)
    parts = fields[35].split("/") if len(fields) > 35 else []
    volume_lots = _to_float(parts[1]) if len(parts) >= 3 else _to_float(fields[6])
    amount = _to_float(parts[2]) if len(parts) >= 3 else None
    if amount is None and len(fields) > 37:
        amount_wan = _to_float(fields[37])
        amount = amount_wan * 10000 if amount_wan is not None else None
    timestamp = _iso_from_compact(fields[30]) if len(fields) > 30 else _now_iso()
    limit_up = _to_float(fields[47]) if len(fields) > 47 else None
    limit_down = _to_float(fields[48]) if len(fields) > 48 else None
    if not inst.is_index:
        pct = limit_pct(inst, name)
        if pct and prev_close:
            if not limit_up or limit_up <= 0:
                limit_up = round(prev_close * (1 + pct / 100), 2)
            if not limit_down or limit_down <= 0:
                limit_down = round(prev_close * (1 - pct / 100), 2)
    else:
        limit_up = limit_down = None
    total_cap = _to_float(fields[45]) if len(fields) > 45 else None
    float_cap = _to_float(fields[44]) if len(fields) > 44 else None
    if inst.is_index:
        total_cap = float_cap = None
    return {
        "symbol": inst.symbol,
        "code": inst.code,
        "name": name,
        "market": inst.market,
        "exchange": inst.exchange,
        "exchange_name": EXCHANGE_NAMES[inst.market],
        "is_index": inst.is_index,
        "price": round(price, 3),
        "prev_close": round(prev_close, 3) if prev_close is not None else None,
        "open": _round(fields[5], 3),
        "high": _round(fields[33], 3),
        "low": _round(fields[34], 3),
        "change": _round(change, 3),
        "change_pct": _round(change_pct, 3),
        "volume": round(volume_lots * 100) if volume_lots is not None else 0,
        "amount": round(amount, 2) if amount is not None else None,
        "turnover": round(amount / 1e8, 4) if amount is not None else None,
        "turnover_rate": _round(fields[38], 3) if len(fields) > 38 else None,
        "pe": _round(fields[39], 3) if len(fields) > 39 else None,
        "pe_dynamic": _round(fields[52], 3) if len(fields) > 52 else None,
        "pe_static": _round(fields[53], 3) if len(fields) > 53 else None,
        "pb": _round(fields[46], 3) if len(fields) > 46 else None,
        "market_cap": _round(total_cap, 3) if total_cap is not None else None,
        "float_market_cap": _round(float_cap, 3) if float_cap is not None else None,
        "amplitude": _round(fields[43], 3) if len(fields) > 43 else None,
        "volume_ratio": _round(fields[49], 3) if len(fields) > 49 and not inst.is_index else None,
        "avg_price": _round(fields[51], 3) if len(fields) > 51 else None,
        "limit_up": _round(limit_up, 3),
        "limit_down": _round(limit_down, 3),
        "limit_pct": None if inst.is_index else limit_pct(inst, name),
        "timestamp": timestamp,
        "trade_date": timestamp[:10],
        "is_mock": False,
        "source": "腾讯财经",
        "fetched_at": _now_iso(),
    }


def _parse_em_quote_row(inst: Instrument, row: dict[str, Any]) -> dict[str, Any] | None:
    price = _to_float(row.get("f2"))
    prev_close = _to_float(row.get("f18"))
    if (price is None or price <= 0) and prev_close:
        price = prev_close
    if price is None:
        return None
    name = str(row.get("f14") or inst.name_or_code)
    change = _to_float(row.get("f4"))
    change_pct = _to_float(row.get("f3"))
    volume_lots = _to_float(row.get("f5"))
    amount = _to_float(row.get("f6"))
    total_cap = _to_float(row.get("f20"))
    float_cap = _to_float(row.get("f21"))
    pct = limit_pct(inst, name)
    limit_up = round(prev_close * (1 + pct / 100), 2) if pct and prev_close else None
    limit_down = round(prev_close * (1 - pct / 100), 2) if pct and prev_close else None
    return {
        "symbol": inst.symbol,
        "code": inst.code,
        "name": name,
        "market": inst.market,
        "exchange": inst.exchange,
        "exchange_name": EXCHANGE_NAMES[inst.market],
        "is_index": inst.is_index,
        "price": round(price, 3),
        "prev_close": round(prev_close, 3) if prev_close is not None else None,
        "open": _round(row.get("f17"), 3),
        "high": _round(row.get("f15"), 3),
        "low": _round(row.get("f16"), 3),
        "change": _round(change, 3),
        "change_pct": _round(change_pct, 3),
        "volume": round(volume_lots * 100) if volume_lots is not None else 0,
        "amount": round(amount, 2) if amount is not None else None,
        "turnover": round(amount / 1e8, 4) if amount is not None else None,
        "turnover_rate": _round(row.get("f8"), 3),
        "pe": _round(row.get("f9"), 3),
        "pe_dynamic": _round(row.get("f9"), 3),
        "pe_static": None,
        "pb": _round(row.get("f23"), 3),
        "market_cap": round(total_cap / 1e8, 3) if total_cap is not None and not inst.is_index else None,
        "float_market_cap": round(float_cap / 1e8, 3) if float_cap is not None and not inst.is_index else None,
        "amplitude": _round(row.get("f7"), 3),
        "volume_ratio": _round(row.get("f10"), 3) if not inst.is_index else None,
        "avg_price": None,
        "limit_up": limit_up,
        "limit_down": limit_down,
        "limit_pct": pct,
        "timestamp": _now_iso(),
        "trade_date": _today_text(),
        "is_mock": False,
        "source": "东方财富",
        "fetched_at": _now_iso(),
    }


def _fetch_tencent_quotes(instruments: list[Instrument]) -> dict[str, dict[str, Any]]:
    codes = ",".join(inst.tencent for inst in instruments)
    text = _http_get("https://qt.gtimg.cn/q=" + codes, referer="https://gu.qq.com/", encoding="gb18030")
    results: dict[str, dict[str, Any]] = {}
    for line in text.split(";"):
        line = line.strip()
        if not line or "~" not in line:
            continue
        ref_match = re.match(r"v_([A-Za-z0-9_]+)=", line)
        if not ref_match:
            continue
        ref = ref_match.group(1)
        inst = next((item for item in instruments if item.tencent == ref), None)
        if not inst:
            continue
        parsed = _parse_tencent_quote_line(inst, line)
        if parsed:
            results[inst.symbol] = parsed
    return results


def _fetch_em_quotes(instruments: list[Instrument]) -> dict[str, dict[str, Any]]:
    secids = ",".join(inst.secid for inst in instruments)
    payload = _http_json(
        "https://push2.eastmoney.com/api/qt/ulist.np/get",
        {
            "secids": secids,
            "fields": "f2,f3,f4,f5,f6,f7,f8,f9,f10,f12,f14,f15,f16,f17,f18,f20,f21,f23,f62",
            "fltt": "2",
            "invt": "2",
        },
        referer="https://quote.eastmoney.com/",
    )
    rows = ((payload.get("data") or {}).get("diff")) or []
    if isinstance(rows, dict):
        rows = list(rows.values())
    by_code = {inst.code: inst for inst in instruments}
    results: dict[str, dict[str, Any]] = {}
    for row in rows:
        code = str(row.get("f12") or "")
        inst = by_code.get(code)
        if not inst:
            continue
        parsed = _parse_em_quote_row(inst, row)
        if parsed:
            results[inst.symbol] = parsed
    return results


def _load_quote(inst: Instrument) -> dict[str, Any]:
    tencent_error: Exception | None = None
    em_error: Exception | None = None
    tencent_empty = False
    em_empty = False
    try:
        results = _fetch_tencent_quotes([inst])
        if inst.symbol in results:
            return results[inst.symbol]
        tencent_empty = True
    except Exception as exc:  # noqa: BLE001
        tencent_error = exc
    try:
        results = _fetch_em_quotes([inst])
        if inst.symbol in results:
            return results[inst.symbol]
        em_empty = True
    except Exception as exc:  # noqa: BLE001
        em_error = exc
    if tencent_empty and em_empty:
        raise ValueError("未找到该证券代码，或该证券当前暂无行情数据")
    raise MarketDataError(
        "实时行情暂不可用（"
        f"腾讯: {type(tencent_error).__name__ if tencent_error else '空'}；"
        f"东方财富: {type(em_error).__name__ if em_error else '空'}）"
    )


def fetch_quote(inst: Instrument) -> dict[str, Any]:
    cache, stale = _cached(f"quote:{inst.symbol}", 5, lambda: _load_quote(inst))
    result = dict(cache)
    result["is_stale"] = stale
    result["fetched_at"] = cache.get("fetched_at") or _now_iso()
    phase = market_phase(quote_trade_date=result.get("trade_date"))
    result["market_phase"] = phase["phase"]
    result["is_trading"] = phase["is_trading"]
    result["has_fund_flow"] = not inst.is_index
    return result


# ---------------------------------------------------------------------------
# Trading calendar and market phase
# ---------------------------------------------------------------------------


def _load_calendar() -> dict[str, Any]:
    try:
        frame = _ak().calendar_trade_date_hist_sina()
        dates = sorted(str(value)[:10] for value in frame["trade_date"].tolist())
        if dates:
            return {"dates": dates, "source": "AkShare · 新浪交易日历"}
    except Exception as exc:  # noqa: BLE001
        logger.warning("trade calendar failed: %s", exc)
    return {"dates": [], "source": "weekday-fallback"}


def _calendar_dates() -> set[str] | None:
    try:
        cache, _ = _cached("trade-calendar", 86400, _load_calendar)
    except Exception:  # noqa: BLE001
        return None
    dates = cache.get("dates") or []
    if not dates:
        return None
    return set(dates)


def _is_trade_day(day: date) -> bool:
    dates = _calendar_dates()
    if dates:
        text = day.isoformat()
        if text < min(dates) or text > max(dates):
            return day.weekday() < 5
        return text in dates
    return day.weekday() < 5


def market_phase(quote_trade_date: str | None = None, at: datetime | None = None) -> dict[str, Any]:
    now = at or _now()
    current = now.astimezone(SHANGHAI)
    is_trade_day = _is_trade_day(current.date())
    minutes = current.hour * 60 + current.minute
    if not is_trade_day:
        phase, is_trading = "休市", False
    elif minutes < 9 * 60 + 15:
        phase, is_trading = "盘前", False
    elif minutes < 9 * 60 + 30:
        phase, is_trading = "集合竞价", False
    elif minutes < 11 * 60 + 30:
        phase, is_trading = "交易中", True
    elif minutes < 13 * 60:
        phase, is_trading = "午间休市", False
    elif minutes < 15 * 60:
        phase, is_trading = "交易中", True
    else:
        phase, is_trading = "已收盘", False
    return {
        "phase": phase,
        "is_trading": is_trading,
        "is_trade_day": is_trade_day,
        "trade_date": quote_trade_date or current.date().isoformat(),
        "server_time": current.isoformat(timespec="seconds"),
    }


# ---------------------------------------------------------------------------
# Intraday line
# ---------------------------------------------------------------------------


def _parse_tencent_intraday(inst: Instrument) -> dict[str, Any]:
    payload = _http_json(
        "https://web.ifzq.gtimg.cn/appstock/app/minute/query",
        {"code": inst.tencent},
        referer="https://gu.qq.com/",
    )
    node = ((payload.get("data") or {}).get(inst.tencent) or {})
    data = node.get("data") or {}
    lines = data.get("data") or []
    day_text = str(data.get("date") or "")
    if not lines:
        raise MarketDataError("腾讯分时数据为空")
    qt = (node.get("qt") or {}).get(inst.tencent) or []
    prev_close = _to_float(qt[4]) if len(qt) > 4 else None
    name = qt[1] if len(qt) > 1 and qt[1] else inst.name_or_code
    if prev_close is None:
        try:
            prev_close = fetch_quote(inst).get("prev_close")
        except Exception:  # noqa: BLE001
            prev_close = None
    points: list[dict[str, Any]] = []
    previous_volume = 0.0
    previous_amount = 0.0
    for line in lines:
        parts = str(line).split()
        if len(parts) < 3:
            continue
        clock = parts[0]
        if len(clock) < 4:
            continue
        price = _to_float(parts[1])
        cumulative_volume = _to_float(parts[2]) or 0.0
        cumulative_amount = _to_float(parts[3]) if len(parts) > 3 else None
        if price is None:
            continue
        volume = max(0.0, (cumulative_volume - previous_volume) * 100)
        amount = None
        if cumulative_amount is not None:
            amount = max(0.0, cumulative_amount - previous_amount)
            previous_amount = cumulative_amount
        previous_volume = cumulative_volume
        avg_price = None
        if cumulative_volume > 0 and cumulative_amount is not None:
            avg_price = cumulative_amount / (cumulative_volume * 100)
        time_text = (
            f"{day_text[:4]}-{day_text[4:6]}-{day_text[6:8]} {clock[:2]}:{clock[2:4]}"
            if len(day_text) == 8
            else f"{_today_text()} {clock[:2]}:{clock[2:4]}"
        )
        points.append(
            {
                "time": time_text,
                "price": round(price, 3),
                "avg_price": round(avg_price, 3) if avg_price is not None else None,
                "volume": round(volume),
                "amount": round(amount, 2) if amount is not None else None,
                "change_pct": round((price / prev_close - 1) * 100, 3) if prev_close else None,
            }
        )
    if len(points) < 2:
        raise MarketDataError("腾讯分时数据不足")
    # Tencent appends 15:05-15:30 after-hours fixed-price prints; the standard
    # intraday chart covers 09:30-11:30 and 13:00-15:00 only.
    points = [point for point in points if point["time"][11:16] <= "15:00"]
    if len(points) < 2:
        raise MarketDataError("腾讯分时数据不足")
    day_iso = f"{day_text[:4]}-{day_text[4:6]}-{day_text[6:8]}" if len(day_text) == 8 else points[0]["time"][:10]
    last = points[-1]
    opens = [point["price"] for point in points[:5]]
    high = max(point["price"] for point in points)
    low = min(point["price"] for point in points)
    total_volume = sum(point["volume"] for point in points)
    total_amount = sum(point["amount"] or 0 for point in points)
    summary = {
        "open": round(opens[0], 3) if opens else None,
        "high": round(high, 3),
        "low": round(low, 3),
        "last": last["price"],
        "avg_price": last["avg_price"],
        "volume": total_volume,
        "amount": round(total_amount, 2),
        "prev_close": round(prev_close, 3) if prev_close else None,
        "change": round(last["price"] - prev_close, 3) if prev_close else None,
        "change_pct": round((last["price"] / prev_close - 1) * 100, 3) if prev_close else None,
    }
    return {
        "symbol": inst.symbol,
        "code": inst.code,
        "name": name,
        "date": day_iso,
        "prev_close": round(prev_close, 3) if prev_close else None,
        "points": points,
        "summary": summary,
        "source": "腾讯财经 · 分时",
        "fetched_at": _now_iso(),
    }


def _parse_akshare_intraday(inst: Instrument) -> dict[str, Any]:
    frame, cache, stale = _minute_frame(inst, "1")
    last_date = frame["time"].str[:10].iloc[-1]
    day_frame = frame[frame["time"].str[:10] == last_date].reset_index(drop=True)
    if len(day_frame) < 2:
        raise MarketDataError("新浪分时数据不足")
    quote = fetch_quote(inst)
    prev_close = quote.get("prev_close")
    cumulative_volume = 0.0
    cumulative_amount = 0.0
    points: list[dict[str, Any]] = []
    for _, row in day_frame.iterrows():
        price = _to_float(row["close"])
        if price is None:
            continue
        volume = _to_float(row["volume"]) or 0.0
        amount = _to_float(row["amount"]) or 0.0
        cumulative_volume += volume
        cumulative_amount += amount
        avg_price = cumulative_amount / cumulative_volume if cumulative_volume > 0 else price
        points.append(
            {
                "time": str(row["time"])[:16],
                "price": round(price, 3),
                "avg_price": round(avg_price, 3),
                "volume": round(volume),
                "amount": round(amount, 2),
                "change_pct": round((price / prev_close - 1) * 100, 3) if prev_close else None,
            }
        )
    if len(points) < 2:
        raise MarketDataError("新浪分时数据不足")
    last = points[-1]
    summary = {
        "open": points[0]["price"],
        "high": round(max(point["price"] for point in points), 3),
        "low": round(min(point["price"] for point in points), 3),
        "last": last["price"],
        "avg_price": last["avg_price"],
        "volume": round(cumulative_volume),
        "amount": round(cumulative_amount, 2),
        "prev_close": round(prev_close, 3) if prev_close else None,
        "change": round(last["price"] - prev_close, 3) if prev_close else None,
        "change_pct": round((last["price"] / prev_close - 1) * 100, 3) if prev_close else None,
    }
    return {
        "symbol": inst.symbol,
        "code": inst.code,
        "name": quote.get("name") or inst.name_or_code,
        "date": str(last_date),
        "prev_close": round(prev_close, 3) if prev_close else None,
        "points": points,
        "summary": summary,
        "source": cache.get("source") or "AkShare · 新浪财经",
        "fetched_at": cache.get("fetched_at") or _now_iso(),
    }


def _load_intraday(inst: Instrument) -> dict[str, Any]:
    try:
        return _parse_tencent_intraday(inst)
    except Exception as tencent_error:  # noqa: BLE001
        try:
            data = _parse_akshare_intraday(inst)
            data["source"] = f"{data.get('source')}（腾讯分时不可用）"
            return data
        except Exception as sina_error:  # noqa: BLE001
            raise MarketDataError(
                f"分时行情暂不可用（腾讯: {type(tencent_error).__name__}；新浪: {type(sina_error).__name__}）"
            )


def fetch_intraday(inst: Instrument) -> dict[str, Any]:
    cache, stale = _cached(f"intraday:{inst.symbol}", 30, lambda: _load_intraday(inst))
    result = dict(cache)
    result["is_stale"] = stale
    result["is_mock"] = False
    result["limit_up"] = None
    result["limit_down"] = None
    try:
        quote = fetch_quote(inst)
        result["limit_up"] = quote.get("limit_up")
        result["limit_down"] = quote.get("limit_down")
    except Exception:  # noqa: BLE001
        pass
    return result


# ---------------------------------------------------------------------------
# K-line with indicators
# ---------------------------------------------------------------------------


def fetch_kline(
    inst: Instrument,
    *,
    period: str = "day",
    range_key: str = "1Y",
    adjust: str | None = "qfq",
) -> dict[str, Any]:
    period = (period or "day").lower()
    range_key = (range_key or "").upper()
    if period not in KLINE_PERIODS:
        raise ValueError("K 线周期仅支持 day / week / month / 1m / 5m / 15m / 30m / 60m")
    if period in {"day", "week", "month"}:
        if range_key not in RANGE_BARS[period]:
            raise ValueError("时间范围仅支持 1M / 3M / 6M / 1Y / 2Y / 5Y")
    elif range_key not in MINUTE_RANGE_DAYS and not (period == "30m" and range_key in EXTENDED_MINUTE_RANGE_DAYS["30m"]):
        raise ValueError("分钟 K 线范围仅支持 1D / 5D（30m 另支持 1M / 3M / 6M）")
    adjust_value = _normalize_adjust(adjust, inst)

    try:
        quote = fetch_quote(inst)
        display_name = quote.get("name") or inst.name_or_code
        quote_stale = bool(quote.get("is_stale"))
    except Exception:  # noqa: BLE001
        display_name = inst.name_or_code
        quote_stale = False

    if period in {"day", "week", "month"}:
        frame, cache, stale = _daily_frame(inst, adjust_value)
        full = frame
        if period != "day":
            full = _resample_daily(frame, period)
        full = compute_indicators(full)
        count = RANGE_BARS[period][range_key]
        display = full.tail(count).reset_index(drop=True)
        if display.empty:
            raise MarketDataError("没有可展示的 K 线数据")
        bars_per_year = {"day": 250, "week": 52, "month": 12}[period]
        source = cache.get("source")
    else:
        ak_period = MINUTE_PERIODS[period]
        frame, cache, stale = _minute_frame(inst, ak_period)
        full = compute_indicators(frame)
        days = MINUTE_RANGE_DAYS.get(range_key) or EXTENDED_MINUTE_RANGE_DAYS.get(period, {}).get(range_key)
        dates = sorted(full["time"].str[:10].unique())[-days:]
        display = full[full["time"].str[:10].isin(dates)].reset_index(drop=True)
        if display.empty:
            raise MarketDataError("没有可展示的分钟 K 线数据")
        bars_per_year = None
        source = cache.get("source")

    indicators = indicator_snapshot(full)
    features = compute_features(display, bars_per_year=bars_per_year)
    anomalies = detect_anomalies(display, inst, period=period, name=display_name)
    points = dataframe_to_points(display)
    meta = {
        "bars": len(points),
        "total_bars": int(len(full)),
        "first_time": points[0]["time"] if points else None,
        "last_time": points[-1]["time"] if points else None,
        "bars_per_year": bars_per_year,
        "fetched_at": cache.get("fetched_at") or _now_iso(),
        "adjust": adjust_value,
        "adjust_label": "不复权" if adjust_value == "none" else "前复权" if adjust_value == "qfq" else "后复权",
        "indicator_note": "指标按截至当前 K 线的历史窗口计算，不使用未来数据",
    }
    return {
        "symbol": inst.symbol,
        "code": inst.code,
        "name": display_name,
        "market": inst.market,
        "exchange": inst.exchange,
        "exchange_name": EXCHANGE_NAMES[inst.market],
        "is_index": inst.is_index,
        "period": period,
        "range": range_key,
        "adjust": adjust_value,
        "source": source,
        "is_mock": False,
        "is_stale": bool(stale),
        "quote_is_stale": bool(quote_stale),
        "points": points,
        "indicators": indicators,
        "features": features,
        "anomalies": anomalies,
        "meta": meta,
    }


# ---------------------------------------------------------------------------
# Money flow
# ---------------------------------------------------------------------------


def _fund_flow_frame_to_rows(frame: pd.DataFrame) -> list[dict[str, Any]]:
    if frame is None or frame.empty:
        return []
    rows: list[dict[str, Any]] = []
    for _, row in frame.iterrows():
        time_value = row.get("日期") or row.get("opendate")
        if time_value is None or pd.isna(time_value):
            continue
        rows.append(
            {
                "time": str(time_value)[:10],
                "close": _to_float(row.get("收盘价") or row.get("trade")),
                "change_pct": _to_float(row.get("涨跌幅") or row.get("changeratio")),
                "main": _to_float(row.get("主力净流入-净额")),
                "main_ratio": _to_float(row.get("主力净流入-净占比")),
                "super_large": _to_float(row.get("超大单净流入-净额")),
                "super_large_ratio": _to_float(row.get("超大单净流入-净占比")),
                "large": _to_float(row.get("大单净流入-净额")),
                "large_ratio": _to_float(row.get("大单净流入-净占比")),
                "medium": _to_float(row.get("中单净流入-净额")),
                "medium_ratio": _to_float(row.get("中单净流入-净占比")),
                "small": _to_float(row.get("小单净流入-净额")),
                "small_ratio": _to_float(row.get("小单净流入-净占比")),
            }
        )
    return rows


def _normalize_moneyflow_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    cleaned: list[dict[str, Any]] = []
    for row in rows:
        clean = {"time": row["time"]}
        for key in (
            "close", "change_pct", "main", "main_ratio", "super_large", "super_large_ratio",
            "large", "large_ratio", "medium", "medium_ratio", "small", "small_ratio",
        ):
            clean[key] = _round(row.get(key), 4) if key != "main" else (round(row.get(key), 2) if row.get(key) is not None else None)
        if clean["main"] is not None:
            cleaned.append(clean)
    cleaned.sort(key=lambda item: item["time"])
    return cleaned


def _sina_moneyflow_rows(frame: pd.DataFrame, inst: Instrument) -> list[dict[str, Any]]:
    if frame is None or frame.empty:
        return []
    rows: list[dict[str, Any]] = []
    for _, row in frame.iterrows():
        rows.append(
            {
                "time": str(row.get("opendate"))[:10],
                "close": _to_float(row.get("trade")),
                "change_pct": (_to_float(row.get("changeratio")) or 0) * 100 if _to_float(row.get("changeratio")) is not None else None,
                "main": _to_float(row.get("netamount")),
                "main_ratio": (_to_float(row.get("ratioamount")) or 0) * 100 if _to_float(row.get("ratioamount")) is not None else None,
                "super_large": _to_float(row.get("r0_net")),
                "super_large_ratio": (_to_float(row.get("r0_ratio")) or 0) * 100 if _to_float(row.get("r0_ratio")) is not None else None,
                "large": None,
                "large_ratio": None,
                "medium": None,
                "medium_ratio": None,
                "small": None,
                "small_ratio": None,
            }
        )
    rows.sort(key=lambda item: item["time"])
    return rows


def _load_moneyflow(inst: Instrument) -> dict[str, Any]:
    if inst.is_index:
        return {
            "available": False,
            "reason": "指数不提供个股资金流向",
            "symbol": inst.symbol,
            "fetched_at": _now_iso(),
        }
    errors: list[str] = []
    # 1. AkShare -> Eastmoney individual fund flow
    try:
        frame = _ak().stock_fund_flow_individual_hist_em(symbol=inst.code, market=inst.market.lower())
        rows = _normalize_moneyflow_rows(_fund_flow_frame_to_rows(frame))
        if rows:
            return _moneyflow_payload(rows, inst, "AkShare · 东方财富", main_label="主力净流入")
        errors.append("AkShare 资金流为空")
    except Exception as exc:  # noqa: BLE001
        errors.append(f"AkShare 资金流: {type(exc).__name__}")

    # 2. Direct Eastmoney fund flow history
    try:
        payload = _http_json(
            "https://push2his.eastmoney.com/api/qt/stock/fflow/daykline/get",
            {
                "secid": inst.secid,
                "fields1": "f1,f2,f3,f7",
                "fields2": "f51,f52,f53,f54,f55,f56,f57,f58,f59,f60,f61,f62,f63,f64,f65",
                "lmt": "120",
                "klt": "101",
            },
            referer="https://quote.eastmoney.com/",
        )
        klines = ((payload.get("data") or {}).get("klines")) or []
        rows: list[dict[str, Any]] = []
        for item in klines:
            fields = str(item).split(",")
            if len(fields) < 13:
                continue
            rows.append(
                {
                    "time": fields[0][:10],
                    "close": _to_float(fields[11]),
                    "change_pct": _to_float(fields[12]),
                    "main": _to_float(fields[1]),
                    "main_ratio": _to_float(fields[6]),
                    "super_large": _to_float(fields[5]),
                    "super_large_ratio": _to_float(fields[10]),
                    "large": _to_float(fields[4]),
                    "large_ratio": _to_float(fields[9]),
                    "medium": _to_float(fields[3]),
                    "medium_ratio": _to_float(fields[8]),
                    "small": _to_float(fields[2]),
                    "small_ratio": _to_float(fields[7]),
                }
            )
        rows = _normalize_moneyflow_rows(rows)
        if rows:
            return _moneyflow_payload(rows, inst, "东方财富 · 资金流", main_label="主力净流入")
        errors.append("东方财富资金流为空")
    except Exception as exc:  # noqa: BLE001
        errors.append(f"东方财富资金流: {type(exc).__name__}")

    # 3. Sina fund flow (total net amount + super-large breakdown)
    try:
        text = _http_get(
            "https://vip.stock.finance.sina.com.cn/quotes_service/api/json_v2.php/MoneyFlow.ssl_qsfx_zjlrqs",
            {"page": "1", "num": "120", "sort": "opendate", "asc": "0", "daima": inst.tencent},
            referer="https://finance.sina.com.cn/",
        )
        frame = pd.DataFrame(json.loads(text))
        rows = _normalize_moneyflow_rows(_sina_moneyflow_rows(frame, inst))
        if not rows:
            errors.append("新浪资金流为空")
        else:
            payload_data = _moneyflow_payload(rows, inst, "新浪财经 · 资金流（全单口径）", main_label="全单净流入", basis="sina_netamount")
            # Today's four-tier breakdown is available from a second Sina endpoint.
            try:
                detail_text = _http_get(
                    "https://vip.stock.finance.sina.com.cn/quotes_service/api/json_v2.php/MoneyFlow.ssi_ssfx_flzjtj",
                    {"daima": inst.tencent},
                    referer="https://finance.sina.com.cn/",
                )
                detail = json.loads(detail_text)
                latest = payload_data["days"][-1] if payload_data["days"] else None
                if latest is not None and isinstance(detail, dict):
                    latest["super_large"] = _round(_to_float(detail.get("r0_in")) - (_to_float(detail.get("r0_out")) or 0), 2) if _to_float(detail.get("r0_in")) is not None else latest["super_large"]
                    latest["super_large_ratio"] = None
                    latest["large"] = _round(_to_float(detail.get("r1_in")) - (_to_float(detail.get("r1_out")) or 0), 2) if _to_float(detail.get("r1_in")) is not None else None
                    latest["medium"] = _round(_to_float(detail.get("r2_in")) - (_to_float(detail.get("r2_out")) or 0), 2) if _to_float(detail.get("r2_in")) is not None else None
                    latest["small"] = _round(_to_float(detail.get("r3_in")) - (_to_float(detail.get("r3_out")) or 0), 2) if _to_float(detail.get("r3_in")) is not None else None
            except Exception:  # noqa: BLE001
                pass
            return payload_data
    except Exception as exc:  # noqa: BLE001
        errors.append(f"新浪资金流: {type(exc).__name__}")
    raise MarketDataError("资金流向数据暂不可用（" + "；".join(errors[:2]) + "）")


def _moneyflow_payload(
    rows: list[dict[str, Any]],
    inst: Instrument,
    source: str,
    *,
    main_label: str = "主力净流入",
    basis: str = "eastmoney_main",
) -> dict[str, Any]:
    days = rows[-60:]
    values = [row["main"] for row in days if row.get("main") is not None]
    summary = {
        "latest_date": days[-1]["time"] if days else None,
        "main_today": days[-1]["main"] if days else None,
        "main_5d": round(sum(row["main"] for row in days[-5:] if row.get("main") is not None), 2),
        "main_10d": round(sum(row["main"] for row in days[-10:] if row.get("main") is not None), 2),
        "main_20d": round(sum(row["main"] for row in days[-20:] if row.get("main") is not None), 2),
        "inflow_days_5d": sum(1 for row in days[-5:] if (row.get("main") or 0) > 0),
        "outflow_days_5d": sum(1 for row in days[-5:] if (row.get("main") or 0) < 0),
        "consecutive_inflow_days": _consecutive_inflow(days),
    }
    return {
        "available": True,
        "symbol": inst.symbol,
        "code": inst.code,
        "name": inst.name_or_code,
        "unit": "元",
        "main_label": main_label,
        "basis": basis,
        "source": source,
        "days": days,
        "summary": summary,
        "fetched_at": _now_iso(),
    }


def _consecutive_inflow(days: list[dict[str, Any]]) -> int:
    count = 0
    for row in reversed(days):
        if (row.get("main") or 0) > 0:
            count += 1
        else:
            break
    return count


def fetch_moneyflow(inst: Instrument) -> dict[str, Any]:
    cache, stale = _cached(f"moneyflow:{inst.symbol}", 600, lambda: _load_moneyflow(inst))
    result = dict(cache)
    result["is_stale"] = stale
    result["is_mock"] = False
    result["name"] = result.get("name") or inst.name_or_code
    try:
        result["name"] = fetch_quote(inst).get("name") or result["name"]
    except Exception:  # noqa: BLE001
        pass
    return result


# ---------------------------------------------------------------------------
# Stock profile / industry
# ---------------------------------------------------------------------------


def _board_code(raw: Any) -> str | None:
    text = str(raw or "").strip()
    if not text:
        return None
    if text.upper().startswith("BK"):
        return text.upper()
    if text.isdigit():
        return f"BK{int(text):04d}"
    return text


def _load_profile(inst: Instrument) -> dict[str, Any]:
    if inst.is_index:
        return {
            "available": False,
            "reason": "指数没有所属行业",
            "symbol": inst.symbol,
            "name": inst.name_or_code,
            "is_index": True,
        }
    errors: list[str] = []
    company: dict[str, Any] = {}
    boards: list[dict[str, Any]] = []
    try:
        payload = _http_json(
            "https://emweb.securities.eastmoney.com/PC_HSF10/CompanySurvey/PageAjax",
            {"code": inst.symbol},
            referer="https://emweb.securities.eastmoney.com/",
        )
        company = (payload.get("jbzl") or [{}])[0]
        fxxg = (payload.get("fxxg") or [{}])[0]
        company["LISTING_DATE"] = company.get("LISTING_DATE") or fxxg.get("LISTING_DATE")
    except Exception as exc:  # noqa: BLE001
        errors.append(f"公司概况: {type(exc).__name__}")
    try:
        payload = _http_json(
            "https://emweb.securities.eastmoney.com/PC_HSF10/CoreConception/PageAjax",
            {"code": inst.symbol},
            referer="https://emweb.securities.eastmoney.com/",
        )
        boards = payload.get("ssbk") or []
    except Exception as exc:  # noqa: BLE001
        errors.append(f"核心题材: {type(exc).__name__}")
    if not company and not boards:
        raise MarketDataError("个股资料暂不可用（" + "；".join(errors) + "）")
    boards_sorted = sorted(boards, key=lambda item: int(item.get("BOARD_RANK") or 999))
    board_names = [str(item.get("BOARD_NAME")) for item in boards_sorted if item.get("BOARD_NAME")]
    board_code = _board_code(boards_sorted[0].get("BOARD_CODE")) if boards_sorted else None
    industry_path = str(company.get("EM2016") or "").strip()
    industry = board_names[0] if board_names else (industry_path.split("-")[0] if industry_path and industry_path != "-" else None)
    name = str(company.get("SECURITY_NAME_ABBR") or inst.name_or_code)
    return {
        "available": True,
        "symbol": inst.symbol,
        "code": inst.code,
        "name": name,
        "is_index": False,
        "company_name": company.get("ORG_NAME"),
        "security_type": company.get("SECURITY_TYPE"),
        "industry": industry,
        "industry_path": industry_path or None,
        "boards": board_names[:6],
        "board_code": board_code,
        "board_symbol": f"90.{board_code}" if board_code else None,
        "province": company.get("PROVINCE"),
        "listing_date": str(company.get("LISTING_DATE") or "")[:10] or None,
        "business": str(company.get("BUSINESS_SCOPE") or "")[:260] or None,
        "source": "东方财富 F10",
        "fetched_at": _now_iso(),
    }


def fetch_profile(inst: Instrument) -> dict[str, Any]:
    try:
        cache, stale = _cached(f"profile:{inst.symbol}", 86400, lambda: _load_profile(inst))
        result = dict(cache)
        result["is_stale"] = stale
        return result
    except Exception as exc:  # noqa: BLE001
        # Profile is supplementary: keep the quote/dashboard usable without it.
        logger.warning("profile unavailable for %s: %s", inst.symbol, exc)
        return {
            "available": False,
            "reason": str(exc),
            "symbol": inst.symbol,
            "code": inst.code,
            "name": inst.name_or_code,
            "is_index": inst.is_index,
            "industry": None,
            "board_code": None,
            "fetched_at": _now_iso(),
        }


# ---------------------------------------------------------------------------
# Search
# ---------------------------------------------------------------------------


def _static_popular() -> list[dict[str, Any]]:
    items = []
    for symbol, name in POPULAR:
        item = normalize_symbol(symbol)
        items.append(
            {
                "symbol": item.symbol,
                "code": item.code,
                "name": name,
                "market": item.market,
                "exchange": item.exchange,
                "exchange_name": item.exchange_name,
                "type": item.kind,
            }
        )
    return items


def _load_search(query: str) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    if query:
        try:
            payload = _http_json(
                "https://searchapi.eastmoney.com/api/suggest/get",
                {"input": query, "type": "14", "token": SEARCH_TOKEN, "count": "15"},
                referer="https://quote.eastmoney.com/",
            )
            rows = (((payload.get("QuotationCodeTable") or {}).get("Data")) or [])
            for row in rows:
                inst = instrument_from_search(row)
                if inst:
                    items.append(
                        {
                            "symbol": inst.symbol,
                            "code": inst.code,
                            "name": inst.name_or_code,
                            "market": inst.market,
                            "exchange": inst.exchange,
                            "exchange_name": inst.exchange_name,
                            "type": inst.kind,
                        }
                    )
        except Exception as exc:  # noqa: BLE001
            logger.warning("search source failed: %s", exc)
        # A directly entered index symbol such as SH000300 is still usable if search misses it.
        try:
            inst = normalize_symbol(query)
            if inst.is_index and not any(item["symbol"] == inst.symbol for item in items):
                items.insert(
                    0,
                    {
                        "symbol": inst.symbol,
                        "code": inst.code,
                        "name": inst.name_or_code,
                        "market": inst.market,
                        "exchange": inst.exchange,
                        "exchange_name": inst.exchange_name,
                        "type": inst.kind,
                    },
                )
        except ValueError:
            pass
    if not items:
        lowered = query.lower()
        pool = _static_popular() + [
            {
                "symbol": inst.symbol,
                "code": inst.code,
                "name": inst.name_or_code,
                "market": inst.market,
                "exchange": inst.exchange,
                "exchange_name": inst.exchange_name,
                "type": inst.kind,
            }
            for inst in (normalize_symbol(symbol) for symbol in INDEX_NAMES)
        ]
        for item in pool:
            if not lowered or lowered in item["symbol"].lower() or lowered in item["name"].lower() or lowered in item["code"]:
                items.append(item)
    deduped: list[dict[str, Any]] = []
    seen: set[str] = set()
    for item in items:
        if item["symbol"] in seen:
            continue
        seen.add(item["symbol"])
        deduped.append(item)
    return deduped[:8]


def search_stocks(query: str) -> list[dict[str, Any]]:
    query = (query or "").strip()
    if not query:
        return _static_popular()
    cache, _ = _cached(f"search:{query.lower()}", 600, lambda: _load_search(query))
    return cache


# ---------------------------------------------------------------------------
# Market overview
# ---------------------------------------------------------------------------


def _load_overview() -> dict[str, Any]:
    instruments = [normalize_symbol(symbol) for symbol in OVERVIEW_INDICES]
    try:
        quotes = _fetch_tencent_quotes(instruments)
        source = "腾讯财经"
    except Exception:  # noqa: BLE001
        quotes = _fetch_em_quotes(instruments)
        source = "东方财富"
    indices = []
    for inst in instruments:
        quote = quotes.get(inst.symbol)
        if not quote:
            continue
        indices.append(
            {
                "symbol": inst.symbol,
                "code": inst.code,
                "name": quote.get("name") or inst.name_or_code,
                "price": quote.get("price"),
                "change": quote.get("change"),
                "change_pct": quote.get("change_pct"),
                "open": quote.get("open"),
                "high": quote.get("high"),
                "low": quote.get("low"),
                "prev_close": quote.get("prev_close"),
                "volume": quote.get("volume"),
                "amount": quote.get("amount"),
                "timestamp": quote.get("timestamp"),
            }
        )
    if not indices:
        raise MarketDataError("大盘指数暂不可用")
    return {"indices": indices, "source": source, "fetched_at": _now_iso()}


def fetch_market_overview() -> dict[str, Any]:
    cache, stale = _cached("market-overview", 5, _load_overview)
    result = dict(cache)
    result["is_stale"] = stale
    result["is_mock"] = False
    result["market_phase"] = market_phase()
    return result


# ---------------------------------------------------------------------------
# Sector ranking
# ---------------------------------------------------------------------------


def _em_sector_rows(payload: dict[str, Any]) -> list[dict[str, Any]]:
    rows = ((payload.get("data") or {}).get("diff")) or []
    if isinstance(rows, dict):
        rows = list(rows.values())
    result = []
    for row in rows:
        result.append(
            {
                "code": row.get("f12"),
                "name": row.get("f14"),
                "level": _round(row.get("f2"), 2),
                "change_pct": _round(row.get("f3"), 2),
                "change": _round(row.get("f4"), 2),
                "main_net_inflow": _round(row.get("f62"), 2),
                "main_net_inflow_pct": _round(row.get("f184"), 2),
                "up_count": row.get("f104"),
                "down_count": row.get("f105"),
                "leader": row.get("f128"),
                "leader_code": row.get("f140"),
                "leader_change_pct": _round(row.get("f136"), 2),
            }
        )
    return [row for row in result if row.get("name")]


def _fetch_sector_list(kind: str) -> list[dict[str, Any]]:
    params = {
        "pn": "1",
        "pz": "8",
        "po": "1" if kind != "losers" else "0",
        "np": "1",
        "fltt": "2",
        "invt": "2",
        "fid": "f62" if kind == "inflow" else "f3",
        "fs": "m:90+t:2",
        "fields": "f12,f14,f2,f3,f4,f62,f184,f104,f105,f128,f136,f140",
    }
    payload = _http_json(
        "https://push2.eastmoney.com/api/qt/clist/get",
        params,
        referer="https://quote.eastmoney.com/",
    )
    return _em_sector_rows(payload)


def _sina_sector_rows() -> list[dict[str, Any]]:
    frame = _ak().stock_sector_spot(indicator="新浪行业")
    if frame is None or frame.empty:
        return []
    rows: list[dict[str, Any]] = []
    for _, row in frame.iterrows():
        rows.append(
            {
                "code": str(row.get("label") or ""),
                "name": str(row.get("板块") or ""),
                "level": None,
                "change_pct": _to_float(row.get("涨跌幅")),
                "change": _to_float(row.get("涨跌额")),
                "main_net_inflow": None,
                "main_net_inflow_pct": None,
                "up_count": _to_float(row.get("公司家数")),
                "down_count": None,
                "leader": row.get("股票名称"),
                "leader_code": str(row.get("股票代码") or "")[2:],
                "leader_change_pct": _to_float(row.get("个股-涨跌幅")),
            }
        )
    return [row for row in rows if row.get("name")]


def _load_sectors() -> dict[str, Any]:
    payload: dict[str, Any] = {
        "available": True,
        "source": "东方财富 · 行业板块",
        "gainers": [],
        "losers": [],
        "inflow": [],
        "fetched_at": _now_iso(),
        "warnings": [],
    }
    em_errors: list[str] = []
    for kind, key in (("gainers", "gainers"), ("losers", "losers"), ("inflow", "inflow")):
        try:
            payload[key] = _fetch_sector_list(kind)
            if not payload[key]:
                em_errors.append(f"{kind} empty")
        except Exception as exc:  # noqa: BLE001
            em_errors.append(f"{kind}: {type(exc).__name__}")
    if not payload["gainers"] or not payload["losers"]:
        try:
            rows = _sina_sector_rows()
            if rows:
                ordered = sorted(rows, key=lambda item: item.get("change_pct") or 0, reverse=True)
                payload["gainers"] = ordered[:8]
                payload["losers"] = list(reversed(ordered[-5:]))
                payload["source"] = "AkShare · 新浪行业（备用源）"
                payload["warnings"].append("板块资金流排名暂不可用，已切换新浪行业涨幅榜")
        except Exception as exc:  # noqa: BLE001
            em_errors.append(f"sina: {type(exc).__name__}")
    if not payload["gainers"] or not payload["losers"]:
        raise MarketDataError("行业板块数据暂不可用（" + "；".join(em_errors[:3]) + "）")
    if em_errors:
        payload["warnings"].append("；".join(em_errors[:3]))
    return payload


def fetch_sectors() -> dict[str, Any]:
    cache, stale = _cached("sector-ranking", 300, _load_sectors)
    result = dict(cache)
    result["is_stale"] = stale
    result["is_mock"] = False
    return result


# ---------------------------------------------------------------------------
# Stock vs index / industry comparison
# ---------------------------------------------------------------------------


def _benchmark_daily(symbol: str) -> tuple[str, pd.DataFrame, bool]:
    inst = normalize_symbol(symbol)
    frame, cache, stale = _daily_frame(inst, "none")
    return cache.get("source") or "", frame, stale


def _align_series(dates: list[str], frame: pd.DataFrame) -> list[float | None]:
    if frame.empty:
        return [None] * len(dates)
    base = frame.copy()
    base["dt"] = pd.to_datetime(base["time"])
    base = base.sort_values("dt")[["dt", "close"]]
    queries = pd.DataFrame({"dt": pd.to_datetime(dates)})
    merged = pd.merge_asof(queries, base, on="dt", direction="backward")
    return [_round(value, 4) for value in merged["close"].tolist()]


def fetch_comparison(inst: Instrument, range_key: str = "6M") -> dict[str, Any]:
    range_key = (range_key or "6M").upper()
    if range_key not in COMPARE_BARS:
        raise ValueError("对比区间仅支持 1M / 3M / 6M / 1Y / 2Y")
    adjust = "none" if inst.is_index else "qfq"
    stock_frame, stock_cache, stock_stale = _daily_frame(inst, adjust)
    count = COMPARE_BARS[range_key]
    dates = stock_frame["time"].tail(count).tolist()
    if len(dates) < 2:
        raise MarketDataError("可比对的历史数据不足")
    stock_closes = _align_series(dates, stock_frame)
    stock_values = _normalize_values(stock_closes)
    display_name = inst.name_or_code
    try:
        display_name = fetch_quote(inst).get("name") or display_name
    except Exception:  # noqa: BLE001
        pass
    series: list[dict[str, Any]] = [
        {
            "id": "stock",
            "symbol": inst.symbol,
            "name": display_name,
            "kind": "stock" if not inst.is_index else "index",
            "is_primary": True,
            "values": stock_values,
            "return_pct": _series_return(stock_values),
        }
    ]
    warnings: list[str] = []
    stale_any = stock_stale
    benchmarks: list[tuple[str, str, str]] = [
        ("SH000300", "沪深300", "index"),
        ("SH000001", "上证指数", "index"),
        ("SZ399001", "深证成指", "index"),
    ]
    if inst.symbol == "SH000300":
        benchmarks = [item for item in benchmarks if item[0] != "SH000300"]
    if inst.symbol == "SH000001":
        benchmarks = [item for item in benchmarks if item[0] != "SH000001"]
    if inst.symbol == "SZ399001":
        benchmarks = [item for item in benchmarks if item[0] != "SZ399001"]
    profile: dict[str, Any] = {}
    if not inst.is_index:
        profile = fetch_profile(inst)
    tasks: list[tuple[str, str, str, Callable[[], tuple[pd.DataFrame, str, bool]]]] = []

    def index_loader(symbol: str) -> Callable[[], tuple[pd.DataFrame, str, bool]]:
        def run() -> tuple[pd.DataFrame, str, bool]:
            frame, cache, stale = _daily_frame(normalize_symbol(symbol), "none")
            return frame, cache.get("source") or "", stale

        return run

    for symbol, name, kind in benchmarks:
        tasks.append((symbol, name, kind, index_loader(symbol)))
    if profile.get("board_code"):
        board_symbol = profile.get("board_symbol") or f"90.{profile['board_code']}"
        board_name = profile.get("industry")
        board_candidates = [
            *[str(item) for item in (profile.get("boards") or [])],
            *[part.strip() for part in str(profile.get("industry_path") or "").split("-")],
            str(profile.get("industry") or ""),
        ]

        def board_loader() -> tuple[pd.DataFrame, str, bool]:
            cache, stale = _cached(
                f"board:{board_symbol}",
                600,
                lambda: _load_board_bars(board_symbol, board_name, board_candidates),
            )
            frame = pd.DataFrame(cache["rows"])
            frame["time"] = pd.to_datetime(frame["time"], errors="coerce").dt.strftime("%Y-%m-%d")
            frame = frame.dropna(subset=["time"]).sort_values("time")
            return frame, cache.get("source") or "东方财富", stale

        tasks.append(("industry", f"所属行业 · {profile.get('industry') or '行业'}", "industry", board_loader))

    def load_task(task: tuple[str, str, str, Callable[[], tuple[pd.DataFrame, str, bool]]]):
        symbol, name, kind, loader = task
        try:
            frame, source, stale = loader()
            closes = _align_series(dates, frame)
            values = _normalize_values(closes)
            return {
                "id": symbol,
                "symbol": symbol,
                "name": name,
                "kind": kind,
                "is_primary": False,
                "values": values,
                "return_pct": _series_return(values),
                "source": source,
                "is_stale": stale,
            }
        except Exception as exc:  # noqa: BLE001
            return {"error": f"{name}: {type(exc).__name__}"}

    if tasks:
        with ThreadPoolExecutor(max_workers=4) as executor:
            results = list(executor.map(load_task, tasks))
        for result in results:
            if result and "error" in result:
                warnings.append(result["error"])
            elif result:
                series.append(result)
                stale_any = stale_any or bool(result.get("is_stale"))
    default_benchmark = next(
        (
            item.get("symbol")
            for item in series
            if not item.get("is_primary") and item.get("kind") == "index"
        ),
        None,
    )
    stock_return = series[0]["return_pct"]
    default_return = next(
        (
            item.get("return_pct")
            for item in series
            if not item.get("is_primary") and item.get("symbol") == default_benchmark
        ),
        None,
    )
    return {
        "symbol": inst.symbol,
        "name": display_name,
        "range": range_key,
        "dates": dates,
        "series": series,
        "default_benchmark": default_benchmark,
        "excess_return_vs_default_pct": _round((stock_return - default_return) if stock_return is not None and default_return is not None else None, 2),
        "warnings": warnings,
        "source": stock_cache.get("source"),
        "is_mock": False,
        "is_stale": bool(stale_any),
        "fetched_at": _now_iso(),
    }


def _normalize_values(values: list[float | None]) -> list[float | None]:
    first_index = next((index for index, value in enumerate(values) if value is not None), None)
    if first_index is None:
        return [None] * len(values)
    base = values[first_index]
    if not base:
        return [None] * len(values)
    return [None if value is None else round(value / base * 100, 3) for value in values]


def _series_return(values: list[float | None]) -> float | None:
    valid = [value for value in values if value is not None]
    if len(valid) < 2 or not valid[0]:
        return None
    return round((valid[-1] / valid[0] - 1) * 100, 2)


def _load_ths_industry_names() -> list[str]:
    try:
        frame = _ak().stock_board_industry_summary_ths()
        names = [str(value).strip() for value in frame["板块"].tolist() if str(value).strip()]
        return sorted(set(names))
    except Exception as exc:  # noqa: BLE001
        logger.debug("THS industry list unavailable: %s", exc)
        return []


def _match_ths_industry(candidates: list[str]) -> str | None:
    names_cache, _ = _cached("ths-industry-names", 86400, lambda: {"names": _load_ths_industry_names()})
    names = names_cache.get("names") or []
    if not names:
        return None
    normalized: list[tuple[str, str]] = []
    for candidate in candidates:
        if not candidate:
            continue
        cleaned = str(candidate).strip()
        for suffix in ("Ⅲ", "Ⅱ", "III", "II", "行业", "板块"):
            if cleaned.endswith(suffix):
                cleaned = cleaned[: -len(suffix)]
        if len(cleaned) >= 2:
            normalized.append((cleaned, str(candidate)))
    for candidate, _ in normalized:
        if candidate in names:
            return candidate
    for candidate, _ in normalized:
        matches = [name for name in names if name.startswith(candidate) or candidate.startswith(name)]
        if matches:
            # Prefer the shortest plausible extension, e.g. 汽车 -> 汽车整车.
            return sorted(matches, key=len)[0]
    return None


def _normalize_ths_industry_frame(frame: pd.DataFrame) -> list[dict[str, Any]]:
    if frame is None or frame.empty:
        return []
    frame = frame.rename(
        columns={
            "日期": "time",
            "开盘价": "open",
            "最高价": "high",
            "最低价": "low",
            "收盘价": "close",
            "成交量": "volume",
            "成交额": "amount",
        }
    )
    rows = []
    for _, row in frame.iterrows():
        time_value = row.get("time")
        if time_value is None or pd.isna(time_value):
            continue
        volume = _to_float(row.get("volume"))
        rows.append(
            {
                "time": str(time_value)[:10],
                "open": _to_float(row.get("open")),
                "high": _to_float(row.get("high")),
                "low": _to_float(row.get("low")),
                "close": _to_float(row.get("close")),
                "volume": round(volume) if volume is not None else 0,
                "amount": _to_float(row.get("amount")),
                "turnover_rate": None,
            }
        )
    return [row for row in rows if None not in (row["open"], row["high"], row["low"], row["close"])]


def _load_board_bars(
    board_symbol: str,
    board_name: str | None = None,
    candidates: list[str] | None = None,
) -> dict[str, Any]:
    start = (_now().date() - timedelta(days=365 * 12 + 90)).strftime("%Y%m%d")
    end = (_now().date() + timedelta(days=1)).strftime("%Y%m%d")
    try:
        rows = _fetch_em_kline(board_symbol, klt="101", fqt="0", lmt=3200, beg=start, end=end)
        return {"rows": rows, "source": "东方财富 · 行业指数", "fetched_at": _now_iso()}
    except Exception as first_error:  # noqa: BLE001
        if board_name:
            try:
                frame = _ak().stock_board_industry_hist_em(
                    symbol=board_name,
                    start_date=start,
                    end_date=end,
                    period="日k",
                    adjust="",
                )
                rows = _rows_from_em_frame(frame)
                if rows:
                    return {"rows": rows, "source": "AkShare · 东方财富行业指数", "fetched_at": _now_iso()}
            except Exception:  # noqa: BLE001
                pass
        try:
            matched = _match_ths_industry(candidates or ([board_name] if board_name else []))
            if matched:
                frame = _ak().stock_board_industry_index_ths(
                    symbol=matched, start_date=start, end_date=end
                )
                rows = _normalize_ths_industry_frame(frame)
                if rows:
                    return {"rows": rows, "source": f"AkShare · 同花顺行业指数（{matched}）", "fetched_at": _now_iso()}
        except Exception:  # noqa: BLE001
            pass
        raise MarketDataError(f"行业指数暂不可用（{type(first_error).__name__}）")


# ---------------------------------------------------------------------------
# Warm-up
# ---------------------------------------------------------------------------


def warmup() -> None:
    """Best-effort background warm-up for the first page request."""
    try:
        _ak()
        _calendar_dates()
    except Exception as exc:  # noqa: BLE001
        logger.debug("warmup skipped: %s", exc)
