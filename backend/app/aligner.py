"""Point-in-time alignment for stage 4 (30-minute bars, 11:30 anchors).

The rules are intentionally conservative so that no information published
after the anchor can enter the analysis:

* 30-minute bars are only usable when their close time is <= anchor.
* News published in a trading session is usable at publication time.
* Pre-market news becomes usable at 09:30; lunch-time news at 13:00.
* News after 15:00, at weekends and on holidays becomes usable at the next
  trading day's 09:30.
* CNINFO announcements (whose provider timestamp is normally a date at
  00:00 Asia/Shanghai) are conservatively treated as available on the next
  trading day at 09:30.
* Date-only timestamps are treated the same conservative way.
"""
from __future__ import annotations

from datetime import date, datetime, time, timedelta
from zoneinfo import ZoneInfo

from app import market

SHANGHAI = ZoneInfo("Asia/Shanghai")
SESSION_OPEN = time(9, 30)
MORNING_END = time(11, 30)
AFTERNOON_OPEN = time(13, 0)
SESSION_CLOSE = time(15, 0)
DEFAULT_ANCHOR_TIME = time(11, 30)
DEFAULT_FREQ = "30m"
DEFAULT_WINDOW_HOURS = 48.0

CNINFO_SOURCES = {"cninfo"}


def load_calendar() -> tuple[set[str] | None, str]:
    """Return the cached trading calendar and its source label."""
    try:
        cache, _ = market._cached("trade-calendar", 86400, market._load_calendar)
        dates = cache.get("dates") or []
        if dates:
            return set(dates), str(cache.get("source") or "akshare-sina")
    except Exception:  # noqa: BLE001 - calendar is optional, weekday fallback follows
        pass
    return None, "weekday-fallback"


def is_trading_day(day: date, calendar: set[str] | None = None) -> bool:
    """Whether ``day`` is a trading day.

    When an explicit calendar is supplied (mainly for unit tests), membership
    is authoritative. Otherwise the cached A-share calendar is used with a
    weekday fallback outside its range.
    """
    if calendar is not None:
        return day.isoformat() in calendar
    dates, _ = load_calendar()
    if dates:
        text = day.isoformat()
        if text < min(dates) or text > max(dates):
            return day.weekday() < 5
        return text in dates
    return day.weekday() < 5


def next_trading_day(day: date, calendar: set[str] | None = None, limit_days: int = 45) -> date:
    cursor = day + timedelta(days=1)
    for _ in range(limit_days):
        if is_trading_day(cursor, calendar):
            return cursor
        cursor += timedelta(days=1)
    raise ValueError(f"无法在 {limit_days} 天内找到下一个交易日（{day.isoformat()}）")


def previous_trading_day(day: date, calendar: set[str] | None = None, limit_days: int = 45) -> date:
    cursor = day - timedelta(days=1)
    for _ in range(limit_days):
        if is_trading_day(cursor, calendar):
            return cursor
        cursor -= timedelta(days=1)
    raise ValueError(f"无法在 {limit_days} 天内找到上一个交易日（{day.isoformat()}）")


def is_date_only(value: str | None) -> bool:
    if not value:
        return False
    text = str(value).strip()
    return len(text) <= 10 and bool(text[:4].isdigit())


def time_precision(value: str | None) -> str:
    if not value:
        return "missing"
    return "date" if is_date_only(value) else "datetime"


def parse_datetime(value: str | None) -> datetime | None:
    """Parse a provider timestamp into an Asia/Shanghai aware datetime."""
    if not value:
        return None
    text = str(value).strip().replace("/", "-")
    if len(text) <= 10:
        try:
            parsed_date = date.fromisoformat(text[:10])
        except ValueError:
            return None
        return datetime.combine(parsed_date, time(0, 0), tzinfo=SHANGHAI)
    try:
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        parsed = None
        for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M"):
            try:
                parsed = datetime.strptime(text, fmt)
                break
            except ValueError:
                continue
        if parsed is None:
            return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=SHANGHAI)
    return parsed.astimezone(SHANGHAI)


def _coerce_datetime(value: str | datetime) -> datetime:
    if isinstance(value, datetime):
        return value.astimezone(SHANGHAI) if value.tzinfo else value.replace(tzinfo=SHANGHAI)
    parsed = parse_datetime(str(value))
    if parsed is None:
        raise ValueError(f"无法解析时间：{value}")
    return parsed


def available_at(
    published_at: str | datetime | None,
    source: str,
    calendar: set[str] | None = None,
) -> tuple[datetime | None, str]:
    """Conservative earliest time an item may be used.

    Returns ``(available_at, policy)``. ``None`` means the timestamp was
    missing/unparseable and the item must not be used.
    """
    if published_at is None or str(published_at).strip() == "":
        return None, "missing_published_at"
    published = _coerce_datetime(published_at)
    day = published.date()
    if source in CNINFO_SOURCES:
        nxt = next_trading_day(day, calendar)
        return datetime.combine(nxt, SESSION_OPEN, tzinfo=SHANGHAI), "cninfo_t1"
    if is_date_only(str(published_at)) or published.timetz().replace(tzinfo=None) == time(0, 0):
        nxt = next_trading_day(day, calendar)
        return datetime.combine(nxt, SESSION_OPEN, tzinfo=SHANGHAI), "date_only_next_trading_day"
    if not is_trading_day(day, calendar):
        nxt = next_trading_day(day, calendar)
        return datetime.combine(nxt, SESSION_OPEN, tzinfo=SHANGHAI), "non_trading_day_next_open"
    t = published.timetz().replace(tzinfo=None)
    if t < SESSION_OPEN:
        return datetime.combine(day, SESSION_OPEN, tzinfo=SHANGHAI), "pre_market_next_open"
    if t <= MORNING_END:
        return published, "same_session"
    if t < AFTERNOON_OPEN:
        return datetime.combine(day, AFTERNOON_OPEN, tzinfo=SHANGHAI), "lunch_next_open"
    if t <= SESSION_CLOSE:
        return published, "same_session"
    nxt = next_trading_day(day, calendar)
    return datetime.combine(nxt, SESSION_OPEN, tzinfo=SHANGHAI), "after_close_next_open"


def default_anchor(now: datetime | None = None, calendar: set[str] | None = None) -> datetime:
    """Latest trading day's 11:30 that is not in the future."""
    current = (now or datetime.now(SHANGHAI))
    current = current.astimezone(SHANGHAI) if current.tzinfo else current.replace(tzinfo=SHANGHAI)
    day = current.date()
    if is_trading_day(day, calendar) and current.timetz().replace(tzinfo=None) >= DEFAULT_ANCHOR_TIME:
        anchor_day = day
    else:
        anchor_day = previous_trading_day(day, calendar)
    return datetime.combine(anchor_day, DEFAULT_ANCHOR_TIME, tzinfo=SHANGHAI)


def resolve_anchor(
    anchor: str | datetime | None,
    now: datetime | None = None,
    calendar: set[str] | None = None,
) -> tuple[datetime, str | None]:
    """Resolve the requested anchor (or default) and reject future anchors."""
    current = now or datetime.now(SHANGHAI)
    current = current.astimezone(SHANGHAI) if current.tzinfo else current.replace(tzinfo=SHANGHAI)
    requested = None
    if anchor is not None and str(anchor).strip():
        requested = anchor.isoformat() if isinstance(anchor, datetime) else str(anchor).strip()
        resolved = _coerce_datetime(anchor)
        if resolved > current + timedelta(seconds=2):
            raise ValueError("anchor 不能晚于当前时间")
        return resolved, requested
    return default_anchor(current, calendar), None


def filter_bars(
    rows: list[dict],
    anchor: datetime,
    freq: str = DEFAULT_FREQ,
) -> tuple[list[dict], list[datetime]]:
    """Keep only closed bars at or before ``anchor``."""
    eligible: list[dict] = []
    closes: list[datetime] = []
    for row in rows:
        close = bar_close_time(str(row.get("time") or ""), freq)
        if close <= anchor:
            item = dict(row)
            item["_bar_close_ts"] = close.isoformat()
            eligible.append(item)
            closes.append(close)
    return eligible, closes


def bar_close_time(value: str, freq: str = DEFAULT_FREQ) -> datetime:
    """Convert a provider bar timestamp to its close time.

    Verified against AMIS stage-3 payloads: the 30m ``time`` field is already
    the bar close time (10:00, 10:30, ..., 15:00). Daily bars close at 15:00.
    """
    if freq == "30m":
        parsed = datetime.strptime(value[:16], "%Y-%m-%d %H:%M")
        return parsed.replace(tzinfo=SHANGHAI)
    if freq == "day":
        parsed_date = date.fromisoformat(value[:10])
        return datetime.combine(parsed_date, SESSION_CLOSE, tzinfo=SHANGHAI)
    raise ValueError(f"暂不支持的 K 线频率：{freq}")


def align_item(
    item: dict,
    anchor: datetime,
    window_start: datetime,
    calendar: set[str] | None = None,
) -> dict:
    """Attach availability fields and classify one intel record."""
    record = dict(item)
    raw_published = item.get("published_at")
    available, policy = available_at(raw_published, str(item.get("source") or ""), calendar)
    record["available_at"] = available.isoformat() if available else None
    record["availability_policy"] = policy
    record["time_precision"] = time_precision(raw_published)
    if available is None:
        record["alignment_status"] = "missing_published_at"
    elif available > anchor:
        record["alignment_status"] = "future_relative_to_anchor"
    elif available < window_start:
        record["alignment_status"] = "outside_window"
    else:
        record["alignment_status"] = "eligible"
    return record
