from __future__ import annotations

import hashlib
import hmac
import math
import os
import random
import time
import asyncio
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Literal

import httpx
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from app.intel import EastmoneyAdapter, SOURCE_NAMES, fetch_sources
from app.intel_store import insert_items, last_run, list_items, save_run

app = FastAPI(title="Stock Pulse API", version="0.2.0", description="A 股行情与真实场外情报 API")
origins = os.getenv("CORS_ORIGINS", "*").split(",")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[origin.strip() for origin in origins],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

CATALOG = {
    "SZ399001": ("深证成指", "CN", "SZSE", 10392.56),
    "SH000001": ("上证指数", "CN", "SSE", 3247.88),
    "AAPL": ("Apple Inc.", "US", "NASDAQ", 232.14),
    "NVDA": ("NVIDIA Corporation", "US", "NASDAQ", 142.87),
    "TSLA": ("Tesla, Inc.", "US", "NASDAQ", 338.23),
    "00700.HK": ("腾讯控股", "HK", "HKEX", 412.80),
}


class SearchItem(BaseModel):
    symbol: str
    name: str
    market: str
    exchange: str


class Quote(BaseModel):
    symbol: str
    name: str
    market: str
    exchange: str
    price: float
    change: float
    change_pct: float
    open: float
    prev_close: float
    high: float
    low: float
    volume: int
    turnover: float
    pe: float
    market_cap: float
    is_mock: bool = True
    timestamp: str


class Candle(BaseModel):
    time: str
    open: float
    high: float
    low: float
    close: float
    volume: int


class History(BaseModel):
    symbol: str
    range: str
    points: list[Candle]
    is_mock: bool = True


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


def normalized(symbol: str) -> str:
    return symbol.strip().upper().replace(" ", "")


def quote_for(symbol: str) -> Quote:
    symbol = normalized(symbol)
    if not symbol or len(symbol) > 20:
        raise HTTPException(status_code=422, detail="股票代码不能为空且长度不能超过 20")
    name, market, exchange, base = CATALOG.get(
        symbol,
        (symbol, "CUSTOM", "MOCK", 20.0 + int(hashlib.sha256(symbol.encode()).hexdigest()[:4], 16) % 480),
    )
    rng = random.Random(int(hashlib.sha256((symbol + date.today().isoformat()).encode()).hexdigest()[:12], 16))
    change_pct = round(rng.uniform(-2.8, 2.8), 2)
    prev = base / (1 + change_pct / 100)
    price = round(base, 2)
    change = round(price - prev, 2)
    return Quote(
        symbol=symbol,
        name=name,
        market=market,
        exchange=exchange,
        price=price,
        change=change,
        change_pct=change_pct,
        open=round(prev * rng.uniform(0.992, 1.008), 2),
        prev_close=round(prev, 2),
        high=round(max(price, prev) * rng.uniform(1.001, 1.018), 2),
        low=round(min(price, prev) * rng.uniform(0.982, 0.999), 2),
        volume=rng.randint(8_000_000, 68_000_000),
        turnover=round(rng.uniform(1.2, 96.0), 2),
        pe=round(rng.uniform(12, 44), 2),
        market_cap=round(rng.uniform(320, 36000), 2),
        timestamp=datetime.now(timezone.utc).isoformat(),
    )


@app.get("/api/v1/health")
def health():
    return {"status": "ok", "data_source": {"quotes": "mock", "intel": "live"}, "timestamp": datetime.now(timezone.utc).isoformat()}


@app.get("/api/v1/stocks/search", response_model=list[SearchItem])
def search(q: str = Query(default="", max_length=40)):
    q = q.strip().lower()
    items = [SearchItem(symbol=s, name=n, market=m, exchange=e) for s, (n, m, e, _) in CATALOG.items()]
    if not q:
        return items[:5]
    matched = [item for item in items if q in item.symbol.lower() or q in item.name.lower()]
    if not matched and q:
        symbol = normalized(q)
        matched = [SearchItem(symbol=symbol, name=symbol, market="CUSTOM", exchange="MOCK")]
    return matched[:8]


@app.get("/api/v1/stocks/{symbol}/quote", response_model=Quote)
def get_quote(symbol: str):
    return quote_for(symbol)


@app.get("/api/v1/stocks/{symbol}/history", response_model=History)
def get_history(symbol: str, period: Literal["1D", "5D", "1M", "1Y"] = Query(default="1M", alias="range")):
    quote = quote_for(symbol)
    counts = {"1D": 48, "5D": 60, "1M": 30, "1Y": 60}
    seed = int(hashlib.sha256((quote.symbol + period).encode()).hexdigest()[:12], 16)
    rng = random.Random(seed)
    start = quote.price * rng.uniform(0.91, 1.09)
    points = []
    for i in range(counts[period]):
        drift = math.sin(i / 4.8) * 0.006 + rng.uniform(-0.012, 0.012)
        open_price = start
        close = max(0.01, open_price * (1 + drift))
        high = max(open_price, close) * (1 + rng.uniform(0.001, 0.012))
        low = min(open_price, close) * (1 - rng.uniform(0.001, 0.012))
        if period == "1D":
            timestamp = (datetime.now(timezone.utc).replace(hour=9, minute=30) + timedelta(minutes=5 * i)).isoformat()
        else:
            timestamp = (date.today() - timedelta(days=(counts[period] - 1 - i))).isoformat()
        points.append(Candle(time=timestamp, open=round(open_price, 2), high=round(high, 2), low=round(low, 2), close=round(close, 2), volume=rng.randint(250_000, 5_500_000)))
        start = close
    # Anchor last candle to the displayed quote for a coherent MVP experience.
    last = points[-1]
    points[-1] = last.model_copy(update={"close": quote.price, "high": max(last.high, quote.price), "low": min(last.low, quote.price)})
    return History(symbol=quote.symbol, range=period, points=points)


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
