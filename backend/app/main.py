from __future__ import annotations

import hashlib
import math
import os
import random
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

app = FastAPI(title="Stock Pulse API", version="0.1.0", description="Mock-first 股票行情 API")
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
    return {"status": "ok", "data_source": "mock", "timestamp": datetime.now(timezone.utc).isoformat()}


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


# In a local production run, FastAPI serves the compiled web app and API from
# one origin. The mount is optional so API-only development still works before
# the frontend has been built.
FRONTEND_DIST = Path(__file__).resolve().parents[2] / "frontend" / "dist"
if FRONTEND_DIST.is_dir():
    app.mount("/", StaticFiles(directory=FRONTEND_DIST, html=True), name="frontend")
