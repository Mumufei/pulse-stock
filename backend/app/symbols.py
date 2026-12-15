"""A-share / index symbol normalization.

The dashboard accepts the common user spellings (``600519``, ``sh600519``,
``600519.SH``, ``SH000300``) and converts them to one canonical identity used by
every data provider. Only A-share stocks, BSE stocks and A-share indices are
supported; the UI no longer falls back to invented symbols.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

INDEX_NAMES = {
    "SH000001": "上证指数",
    "SH000300": "沪深300",
    "SH000905": "中证500",
    "SH000016": "上证50",
    "SH000688": "科创50",
    "SH000015": "红利指数",
    "SZ399001": "深证成指",
    "SZ399006": "创业板指",
    "SZ399005": "中小100",
    "SZ399300": "沪深300",
    "BJ899050": "北证50",
}

POPULAR_SYMBOLS = [
    "SH600519",
    "SZ300750",
    "SZ002594",
    "SZ300308",
    "SZ300059",
    "SH601318",
    "SH000300",
    "SZ399001",
]

EXCHANGE_NAMES = {"SH": "上交所", "SZ": "深交所", "BJ": "北交所"}
EXCHANGE_CODES = {"SH": "SSE", "SZ": "SZSE", "BJ": "BSE"}

_PREFIX_RE = re.compile(r"^(SH|SZ|BJ)(\d{6})$")
_SUFFIX_RE = re.compile(r"^(\d{6})\.(SH|SZ|BJ|SS|XSHG|XSHE)$")
_SUFFIX_MAP = {"SH": "SH", "SS": "SH", "XSHG": "SH", "SZ": "SZ", "XSHE": "SZ", "BJ": "BJ"}


@dataclass(frozen=True)
class Instrument:
    symbol: str
    code: str
    market: str
    kind: str
    name: str | None = None

    @property
    def is_index(self) -> bool:
        return self.kind == "index"

    @property
    def exchange(self) -> str:
        return EXCHANGE_CODES[self.market]

    @property
    def exchange_name(self) -> str:
        return EXCHANGE_NAMES[self.market]

    @property
    def secid(self) -> str:
        # Eastmoney uses market 1 for Shanghai and 0 for Shenzhen/BSE/indices.
        return f"{1 if self.market == 'SH' else 0}.{self.code}"

    @property
    def tencent(self) -> str:
        return f"{self.market.lower()}{self.code}"

    @property
    def name_or_code(self) -> str:
        return self.name or INDEX_NAMES.get(self.symbol) or self.symbol


def _build(market: str, code: str, kind: str | None = None, name: str | None = None) -> Instrument:
    if kind is None:
        if market == "SH" and code.startswith("000"):
            kind = "index"
        elif market == "SZ" and (code.startswith("399") or code.startswith("899")):
            kind = "index"
        elif market == "BJ" and code.startswith("899"):
            kind = "index"
        else:
            kind = "stock"
    symbol = f"{market}{code}"
    return Instrument(
        symbol=symbol,
        code=code,
        market=market,
        kind=kind,
        name=name or INDEX_NAMES.get(symbol),
    )


def normalize_symbol(raw: str) -> Instrument:
    """Return the canonical instrument for a user supplied A-share symbol."""
    value = re.sub(r"\s+", "", (raw or "")).upper()
    if not value:
        raise ValueError("股票代码不能为空")

    prefix = _PREFIX_RE.match(value)
    if prefix:
        market, code = prefix.groups()
        return _build(market, code)

    suffix = _SUFFIX_RE.match(value)
    if suffix:
        code, market = suffix.groups()
        return _build(_SUFFIX_MAP[market], code)

    if not re.fullmatch(r"\d{6}", value):
        raise ValueError("请输入 6 位 A 股代码（如 600519、300750）或带交易所前缀的指数代码（如 SH000300）")

    if value.startswith(("920", "8", "4")):
        return _build("BJ", value)
    if value.startswith(("6", "9")):
        return _build("SH", value)
    if value.startswith(("0", "2", "3")):
        return _build("SZ", value)
    if value.startswith(("5", "1")):
        raise ValueError("暂不支持基金/ETF 代码，请输入 A 股或指数代码")
    raise ValueError("无法识别该股票代码，请输入 6 位 A 股代码或指数代码")


def instrument_from_search(item: dict) -> Instrument | None:
    """Convert an Eastmoney suggestion row into a canonical instrument."""
    code = str(item.get("Code") or "").strip()
    quote_id = str(item.get("QuoteID") or "")
    classify = str(item.get("Classify") or "")
    security_name = str(item.get("SecurityTypeName") or "")
    is_index = classify == "Index"
    is_stock = classify == "AStock" or security_name.endswith("京A")
    if not (is_index or is_stock) or not re.fullmatch(r"\d{6}", code):
        return None
    market_hint = quote_id.split(".", 1)[0] if "." in quote_id else ""
    if is_index:
        market = "SH" if market_hint == "1" else "SZ"
        if code.startswith("899"):
            market = "BJ"
        return _build(market, code, "index", item.get("Name"))
    if code.startswith(("920", "8", "4")):
        market = "BJ"
    elif market_hint == "1" or code.startswith(("6", "9")):
        market = "SH"
    else:
        market = "SZ"
    return _build(market, code, "stock", item.get("Name"))


def static_search_item(instrument: Instrument) -> dict:
    return {
        "symbol": instrument.symbol,
        "code": instrument.code,
        "name": instrument.name_or_code,
        "market": instrument.market,
        "exchange": instrument.exchange,
        "exchange_name": instrument.exchange_name,
        "type": instrument.kind,
    }


def limit_pct(instrument: Instrument, name: str | None = None) -> float | None:
    """Daily price limit in percent for the instrument, or None for indices."""
    if instrument.is_index:
        return None
    label = (name or instrument.name or "").upper()
    is_st = "ST" in label or "退" in label
    code = instrument.code
    if instrument.market == "BJ":
        return 30.0
    if code.startswith(("688", "689", "300", "301")):
        # STAR / ChiNext keep 20% even after the ST warning.
        return 20.0
    if is_st:
        return 5.0
    return 10.0
