from __future__ import annotations

import asyncio
import hashlib
import hmac
import os
import threading
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

import httpx
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app.analysis import build_analysis
from app.intel import EastmoneyAdapter, SOURCE_NAMES, fetch_sources
from app.intel_store import insert_items, last_run, list_items, save_run
from app.market import (
    MarketDataError,
    fetch_comparison,
    fetch_intraday,
    fetch_kline,
    fetch_market_overview,
    fetch_moneyflow,
    fetch_profile,
    fetch_quote,
    fetch_sectors,
    market_phase,
    search_stocks,
    warmup,
)
from app.stage5_m1 import Stage5M1DataError, get_latest_ticket, get_meta
from app.symbols import Instrument, normalize_symbol


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Warm AkShare and the trading calendar in the background; the first page
    # request should not wait for a slow import.
    threading.Thread(target=warmup, name="pulse-market-warmup", daemon=True).start()
    yield


app = FastAPI(
    title="Stock Pulse API",
    version="0.3.0",
    description="A 股真实行情、技术指标与场外情报 API",
    lifespan=lifespan,
)
origins = os.getenv("CORS_ORIGINS", "*").split(",")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[origin.strip() for origin in origins],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class SearchItem(BaseModel):
    symbol: str
    code: str
    name: str
    market: str
    exchange: str
    exchange_name: str
    type: Literal["stock", "index"]


class Quote(BaseModel):
    symbol: str
    code: str
    name: str
    market: str
    exchange: str
    exchange_name: str
    is_index: bool
    price: float
    prev_close: float | None = None
    open: float | None = None
    high: float | None = None
    low: float | None = None
    change: float | None = None
    change_pct: float | None = None
    volume: int
    amount: float | None = None
    turnover: float | None = None
    turnover_rate: float | None = None
    pe: float | None = None
    pe_dynamic: float | None = None
    pe_static: float | None = None
    pb: float | None = None
    market_cap: float | None = None
    float_market_cap: float | None = None
    amplitude: float | None = None
    volume_ratio: float | None = None
    avg_price: float | None = None
    limit_up: float | None = None
    limit_down: float | None = None
    limit_pct: float | None = None
    timestamp: str
    trade_date: str
    is_mock: bool = False
    is_stale: bool = False
    source: str
    fetched_at: str
    market_phase: str
    is_trading: bool
    has_fund_flow: bool


class Candle(BaseModel):
    time: str
    open: float | None = None
    high: float | None = None
    low: float | None = None
    close: float | None = None
    volume: int | None = None
    amount: float | None = None
    change_pct: float | None = None
    amplitude: float | None = None
    turnover_rate: float | None = None
    ma5: float | None = None
    ma10: float | None = None
    ma20: float | None = None
    ma60: float | None = None
    boll_upper: float | None = None
    boll_mid: float | None = None
    boll_lower: float | None = None
    dif: float | None = None
    dea: float | None = None
    macd: float | None = None
    rsi6: float | None = None
    rsi12: float | None = None
    rsi24: float | None = None
    volume_ma5: int | None = None
    volume_ma10: int | None = None
    volume_ratio: float | None = None


class KlineResponse(BaseModel):
    symbol: str
    code: str
    name: str
    market: str
    exchange: str
    exchange_name: str
    is_index: bool
    period: str
    range: str
    adjust: str
    source: str
    is_mock: bool = False
    is_stale: bool = False
    quote_is_stale: bool = False
    points: list[Candle]
    indicators: dict[str, Any]
    features: dict[str, Any]
    anomalies: list[dict[str, Any]]
    meta: dict[str, Any]


class IntradayPoint(BaseModel):
    time: str
    price: float
    avg_price: float | None = None
    volume: int | None = None
    amount: float | None = None
    change_pct: float | None = None


class IntradayResponse(BaseModel):
    symbol: str
    code: str
    name: str
    date: str
    prev_close: float | None = None
    points: list[IntradayPoint]
    summary: dict[str, Any]
    source: str
    is_mock: bool = False
    is_stale: bool = False
    limit_up: float | None = None
    limit_down: float | None = None


class IntelFetchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=40)
    limit: int = Field(default=10, ge=1, le=20)
    sources: list[str] = Field(default_factory=lambda: ["cninfo", "eastmoney_news", "eastmoney_search"])


_schedule_lock = asyncio.Lock()


async def _run_intel(query: str, limit: int, sources: list[str], trigger_type: str) -> dict:
    started = datetime.now(timezone.utc).isoformat()
    code, stock_name, by_source, errors = await fetch_sources(query, limit, sources)
    source_stats = {}
    all_items = []
    for source in sources:
        items = by_source.get(source, [])
        source_stats[source] = {
            "name": SOURCE_NAMES.get(source, source),
            "fetched": len(items),
            "failed": source in errors,
            "error": errors.get(source),
        }
        all_items.extend(items)
    fetched, inserted = insert_items(all_items)
    summary = {
        "query": query,
        "stock_code": code,
        "stock_name": stock_name,
        "fetched": fetched,
        "inserted": inserted,
        "skipped": fetched - inserted,
        "sources": source_stats,
    }
    failed = bool(errors) and not all_items
    save_run(trigger_type, started, "failed" if failed else "partial" if errors else "success", summary)
    return summary


def _resolve(raw: str) -> Instrument:
    try:
        return normalize_symbol(raw)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


def _market_call(func, *args, **kwargs):
    try:
        return func(*args, **kwargs)
    except MarketDataError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.get("/api/v1/health")
def health():
    return {
        "status": "ok",
        "data_source": {"quotes": "live", "history": "live", "intel": "live"},
        "market": {
            "is_mock": False,
            "providers": ["AkShare", "腾讯财经", "新浪财经", "东方财富"],
            "note": "实时报价来自腾讯财经；历史 K 线由 AkShare 接入腾讯/新浪数据并带东方财富备用源；资金流支持 AkShare、东方财富与新浪备用源。",
        },
        "market_phase": market_phase(),
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


@app.get("/api/v1/stocks/search", response_model=list[SearchItem])
def search(q: str = Query(default="", max_length=40)):
    return search_stocks(q)


@app.get("/api/v1/stocks/{symbol}/quote", response_model=Quote)
def get_quote(symbol: str):
    instrument = _resolve(symbol)
    return _market_call(fetch_quote, instrument)


@app.get("/api/v1/stocks/{symbol}/kline", response_model=KlineResponse)
def get_kline(
    symbol: str,
    period: str = Query(default="day", max_length=8),
    range_key: str = Query(default="1Y", alias="range", max_length=4),
    adjust: str = Query(default="qfq", max_length=8),
):
    instrument = _resolve(symbol)
    return _market_call(fetch_kline, instrument, period=period, range_key=range_key, adjust=adjust)


@app.get("/api/v1/stocks/{symbol}/history", response_model=KlineResponse)
def get_history(
    symbol: str,
    range_key: str = Query(default="1M", alias="range", max_length=4),
    period: str | None = Query(default=None, max_length=8),
    adjust: str = Query(default="qfq", max_length=8),
):
    """Legacy Phase-1/2 route kept as a thin alias of /kline."""
    instrument = _resolve(symbol)
    if period:
        kline_period = period
        kline_range = range_key
        kline_adjust = adjust
    else:
        legacy = {
            "1D": ("5m", "1D", "none"),
            "5D": ("5m", "5D", "none"),
            "1M": ("day", "1M", adjust),
            "3M": ("day", "3M", adjust),
            "6M": ("day", "6M", adjust),
            "1Y": ("day", "1Y", adjust),
            "2Y": ("day", "2Y", adjust),
            "5Y": ("day", "5Y", adjust),
        }
        kline_period, kline_range, kline_adjust = legacy.get(range_key, ("day", "1M", adjust))
    return _market_call(
        fetch_kline,
        instrument,
        period=kline_period,
        range_key=kline_range,
        adjust=kline_adjust,
    )


@app.get("/api/v1/stocks/{symbol}/intraday", response_model=IntradayResponse)
def get_intraday(symbol: str):
    instrument = _resolve(symbol)
    return _market_call(fetch_intraday, instrument)


@app.get("/api/v1/stocks/{symbol}/moneyflow")
def get_moneyflow(symbol: str):
    instrument = _resolve(symbol)
    return _market_call(fetch_moneyflow, instrument)


@app.get("/api/v1/stocks/{symbol}/comparison")
def get_comparison(
    symbol: str,
    range_key: str = Query(default="6M", alias="range", max_length=4),
):
    instrument = _resolve(symbol)
    return _market_call(fetch_comparison, instrument, range_key=range_key)


@app.get("/api/v1/stocks/{symbol}/profile")
def get_profile(symbol: str):
    instrument = _resolve(symbol)
    return _market_call(fetch_profile, instrument)


@app.get("/api/v1/market/overview")
def get_market_overview():
    return _market_call(fetch_market_overview)


@app.get("/api/v1/market/sectors")
def get_market_sectors():
    return _market_call(fetch_sectors)


@app.get("/api/v1/stocks/{symbol}/analysis")
def get_stock_analysis(
    symbol: str,
    anchor: str | None = Query(default=None, max_length=40),
    window_hours: float = Query(default=48.0, ge=1, le=240, description="回看窗口（小时），默认 48"),
):
    """Stage-4 comprehensive analysis; only information available at anchor is used."""
    instrument = _resolve(symbol)
    try:
        return build_analysis(instrument.symbol, anchor=anchor, window_hours=window_hours)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except MarketDataError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@app.post("/api/v1/stocks/{symbol}/analysis/refresh")
async def refresh_stock_analysis(
    symbol: str,
    anchor: str | None = Query(default=None, max_length=40),
    window_hours: float = Query(default=48.0, ge=1, le=240, description="回看窗口（小时），默认 48"),
    limit: int = Query(default=10, ge=1, le=20),
):
    """Fetch latest intel, store it idempotently, then build the analysis."""
    instrument = _resolve(symbol)
    try:
        summary = await _run_intel(
            instrument.code,
            limit,
            ["cninfo", "eastmoney_news", "eastmoney_search"],
            "analysis",
        )
        result = await asyncio.to_thread(build_analysis, instrument.symbol, anchor, window_hours)
        result["refresh"] = summary
        return result
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except MarketDataError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    except (httpx.HTTPError, OSError, RuntimeError) as exc:
        raise HTTPException(status_code=502, detail="情报抓取或分析暂时失败，请稍后重试") from exc


@app.get("/api/v1/stocks/{symbol}/m1")
def get_stage5_m1(symbol: str):
    """Read-only Stage-5 M1 offline ticket; never recomputes or uses live data."""
    instrument = _resolve(symbol)
    try:
        ticket = get_latest_ticket(instrument.code)
        meta = get_meta()
    except Stage5M1DataError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    if ticket is None:
        raise HTTPException(status_code=404, detail="该股票不在 Stage-5 M1 的300只研究快照中")
    return {"meta": meta, "ticket": ticket}


@app.post("/api/v1/intel/fetch")
async def fetch_intel(request: IntelFetchRequest):
    """Fetch real A-share filings/news/search discoveries and store idempotently."""
    try:
        return await _run_intel(request.query, request.limit, request.sources, "manual")
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except (httpx.HTTPError, OSError, RuntimeError) as exc:
        raise HTTPException(status_code=502, detail="采集或持久化暂时失败，请稍后重试") from exc


@app.get("/api/v1/intel")
async def get_intel(
    query: str = Query(min_length=1, max_length=40),
    source: str = Query(default="all", max_length=40),
    sort: Literal["time", "relevance", "hot"] = "time",
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
):
    try:
        code, _ = await EastmoneyAdapter().resolve(query)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    total, items = list_items(code, limit, offset, source, sort)
    return {"query": query, "stock_code": code, "total": total, "items": items}


@app.get("/api/v1/intel/status")
def get_intel_status():
    return {
        "scheduler": "github_actions_10m",
        "enabled": bool(os.getenv("INTEL_SCHEDULER_SECRET", "").strip()),
        "watchlist": [x.strip() for x in os.getenv("INTEL_WATCHLIST", "600519").split(",") if x.strip()],
        "sources": [x.strip() for x in os.getenv("INTEL_SCHEDULE_SOURCES", "cninfo,eastmoney_news,eastmoney_search").split(",") if x.strip()],
        "last_run": last_run(),
    }


@app.post("/api/v1/intel/scheduled")
async def run_scheduled_intel(request: Request):
    secret = os.getenv("INTEL_SCHEDULER_SECRET", "")
    timestamp = request.headers.get("x-pulse-timestamp", "")
    signature = request.headers.get("x-pulse-signature", "")
    if not secret or not timestamp.isdigit() or abs(int(time.time()) - int(timestamp)) > 300:
        raise HTTPException(status_code=401, detail="定时任务签名无效或已过期")
    body = await request.body()
    signed = timestamp.encode() + b"." + body
    expected = hmac.new(secret.encode(), signed, hashlib.sha256).hexdigest()
    if not hmac.compare_digest(expected, signature):
        raise HTTPException(status_code=401, detail="定时任务签名无效或已过期")
    if _schedule_lock.locked():
        return {"status": "skipped", "reason": "previous scheduled run is still active"}
    async with _schedule_lock:
        watchlist = [x.strip() for x in os.getenv("INTEL_WATCHLIST", "600519").split(",") if x.strip()]
        sources = [x.strip() for x in os.getenv("INTEL_SCHEDULE_SOURCES", "cninfo,eastmoney_news,eastmoney_search").split(",") if x.strip()]
        reports = []
        for query in watchlist[:20]:
            try:
                reports.append(await _run_intel(query, 10, sources, "scheduled"))
            except Exception as exc:
                reports.append({"query": query, "error": type(exc).__name__})
        return {"status": "ok", "ran_at": datetime.now(timezone.utc).isoformat(), "reports": reports}


# In a local production run, FastAPI serves the compiled web app and API from
# one origin. The mount is optional so API-only development still works before
# the frontend has been built.
FRONTEND_DIST = Path(__file__).resolve().parents[2] / "frontend" / "dist"
if FRONTEND_DIST.is_dir():
    app.mount("/", StaticFiles(directory=FRONTEND_DIST, html=True), name="frontend")
