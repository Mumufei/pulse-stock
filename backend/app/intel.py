"""A-share off-market information sources, normalization, and scoring."""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import html
import json
import math
import os
import re
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from html.parser import HTMLParser
from pathlib import Path
from typing import Any
from urllib.error import URLError
from urllib.parse import urlencode, urljoin, urlparse, urlunparse
from urllib.request import Request, urlopen
from zoneinfo import ZoneInfo

import httpx

CNINFO_QUERY_URL = "https://www.cninfo.com.cn/new/hisAnnouncement/query"
CNINFO_PDF_BASE = "https://static.cninfo.com.cn/"
EASTMONEY_SUGGEST_URL = "https://searchapi.eastmoney.com/api/suggest/get"
EASTMONEY_SEARCH_URL = "https://search-api-web.eastmoney.com/search/jsonp"
TAVILY_SEARCH_URL = "https://api.tavily.com/search"
HEADERS = {
    "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/126 Safari/537.36",
    "Accept": "application/json, text/plain, */*",
}
SHANGHAI = ZoneInfo("Asia/Shanghai")
SOURCE_NAMES = {
    "cninfo": "巨潮资讯公告",
    "eastmoney_news": "东方财富财经新闻",
    "eastmoney_search": "东方财富实时搜索",
    "tavily": "Tavily 网页搜索",
}
CODE_PATTERN = re.compile(r"^(?:(?:SH|SZ|BJ))?(\d{6})(?:\.(?:SH|SZ|BJ))?$", re.I)
TAG_PATTERN = re.compile(r"<[^>]*>")
SCRIPT_STYLE_PATTERN = re.compile(r"<(script|style)\b.*?</\1>", re.S | re.I)
SPACE_PATTERN = re.compile(r"[ \t\r\f\v\u3000]+")
BLANK_LINES_PATTERN = re.compile(r"\n{3,}")
NOISE_PATTERNS = (
    re.compile(r"[（(]\s*文章来源[:：][^）)]*[）)]", re.I),
    re.compile(r"免责声明[:：][^\n]*", re.I),
    re.compile(r"点击查看原文[^\n]*", re.I),
)


@dataclass(frozen=True)
class IntelItem:
    stock_code: str
    stock_name: str
    source: str
    source_type: str
    source_id: str
    title: str
    raw_content: str
    clean_content: str
    content_kind: str
    url: str
    original_pdf_url: str
    published_at: str | None
    fetched_at: str
    content_hash: str
    text_hash: str
    relevance_score: float
    heat_score: float
    heat_method: str
    source_metadata: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


class _PlainTextParser(HTMLParser):
    BLOCKS = {"p", "br", "div", "li", "tr", "h1", "h2", "h3", "h4", "section"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self.skip_depth = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in {"script", "style"}:
            self.skip_depth += 1
        elif tag in self.BLOCKS and not self.skip_depth:
            self.parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag in {"script", "style"} and self.skip_depth:
            self.skip_depth -= 1
        elif tag in self.BLOCKS and not self.skip_depth:
            self.parts.append("\n")

    def handle_data(self, data: str) -> None:
        if not self.skip_depth:
            self.parts.append(data)


def clean_text(raw: str | None) -> str:
    parser = _PlainTextParser()
    # Decode escaped HTML first, then strip actual tags in the parser. Search
    # providers commonly escape highlight tags as &lt;em&gt;. Decode only escaped
    # tag-shaped sequences so plain entities such as &amp; remain parser-safe.
    escaped_tag = re.compile(r"&lt;(/?[A-Za-z][^&<>]{0,80}/?)&gt;", re.I)
    parser.feed(escaped_tag.sub(r"<\1>", raw or ""))
    value = "".join(parser.parts)
    for pattern in NOISE_PATTERNS:
        value = pattern.sub("", value)
    lines = [SPACE_PATTERN.sub(" ", line).strip() for line in value.splitlines()]
    value = "\n".join(line for line in lines if line)
    return BLANK_LINES_PATTERN.sub("\n\n", value).strip()


def normalize_code_or_keyword(query: str) -> tuple[str | None, str]:
    value = query.strip()
    if not value:
        raise ValueError("请输入 A 股代码或股票名称")
    match = CODE_PATTERN.fullmatch(value)
    return (match.group(1), value) if match else (None, value)


def _parse_jsonp(text: str) -> dict[str, Any]:
    text = text.strip()
    if not text.startswith("{"):
        left, right = text.find("("), text.rfind(")")
        if left < 0 or right <= left:
            raise ValueError("搜索源返回了无法识别的响应")
        text = text[left + 1 : right]
    payload = json.loads(text)
    if not isinstance(payload, dict):
        raise ValueError("搜索源响应结构异常")
    return payload


# Backwards-compatible name kept for older local fixtures and tests.
_parse_json_or_jsonp = _parse_jsonp


async def _get_with_retry(client: httpx.AsyncClient, url: str, params: dict[str, Any]) -> httpx.Response:
    for attempt in range(3):
        try:
            response = await client.get(url, params=params)
            if response.status_code == 429 or response.status_code >= 500:
                if attempt < 2:
                    await asyncio.sleep(0.35 * (2 ** attempt))
                    continue
            response.raise_for_status()
            return response
        except (httpx.TimeoutException, httpx.TransportError):
            if attempt >= 2:
                raise
            await asyncio.sleep(0.35 * (2 ** attempt))
    raise RuntimeError("数据源连续重试后仍未返回有效响应")


def _parse_datetime(value: str | None) -> datetime | None:
    if not value:
        return None
    text = value.strip().replace("/", "-")
    text = re.sub(r"\.(\d{3})$", r".\1", text)
    for fmt in ("%Y-%m-%d %H:%M:%S:%f", "%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M", "%Y-%m-%d"):
        try:
            return datetime.strptime(text, fmt).replace(tzinfo=SHANGHAI)
        except ValueError:
            pass
    try:
        result = datetime.fromisoformat(text.replace("Z", "+00:00"))
        result = result if result.tzinfo else result.replace(tzinfo=SHANGHAI)
        return result.astimezone(SHANGHAI)
    except ValueError:
        try:
            result = parsedate_to_datetime(text)
            result = result if result.tzinfo else result.replace(tzinfo=SHANGHAI)
            return result.astimezone(SHANGHAI)
        except (TypeError, ValueError):
            return None


def _normalize_url(url: str) -> str:
    parsed = urlparse(url.strip())
    return urlunparse((parsed.scheme.lower(), parsed.netloc.lower(), parsed.path.rstrip("/"), "", "", ""))


def _safe_http_url(value: str) -> str:
    parsed = urlparse(value.strip())
    if parsed.scheme.lower() not in {"http", "https"} or not parsed.hostname:
        raise ValueError("来源返回了无效的网页链接")
    return value.strip()


def _scores(query: str, stock_name: str, title: str, text: str, published_at: datetime | None) -> tuple[float, float]:
    haystack = f"{title} {text}".lower()
    code_match = query.isdigit() and query in haystack
    name_match = bool(stock_name and stock_name.lower() in haystack)
    title_match = bool(stock_name and stock_name.lower() in title.lower())
    relevance = min(1.0, (0.45 if code_match else 0) + (0.45 if name_match else 0) + (0.10 if title_match else 0))
    if published_at is None:
        freshness = 0.15
    else:
        age_hours = max(0.0, (datetime.now(timezone.utc) - published_at.astimezone(timezone.utc)).total_seconds() / 3600)
        freshness = math.exp(-age_hours / 72.0)
    heat = 0.55 * relevance + 0.45 * freshness
    return round(relevance, 4), round(heat, 4)


def _fingerprint(stock_code: str, source: str, source_id: str, title: str, url: str, published_at: datetime | None) -> str:
    canonical = source_id.strip() or (_normalize_url(url) if url else f"{title.strip().lower()}|{published_at.date().isoformat() if published_at else ''}")
    return hashlib.sha256(f"{stock_code}|{source}|{canonical}".encode("utf-8")).hexdigest()


def _make_item(
    *, query: str, stock_code: str, stock_name: str, source: str, source_type: str,
    source_id: str, title: str, raw_content: str, content_kind: str, url: str,
    published_at: str | None, original_pdf_url: str = "", metadata: dict[str, Any] | None = None,
) -> IntelItem:
    url = _safe_http_url(url)
    if original_pdf_url:
        original_pdf_url = _safe_http_url(original_pdf_url)
    published = _parse_datetime(published_at)
    clean_content = clean_text(raw_content)
    fetched = datetime.now(SHANGHAI)
    assert fetched.tzinfo is not None and fetched.utcoffset() is not None, "fetched_at must be timezone-aware"
    assert published is None or published.tzinfo is not None, "published_at must be timezone-aware when present"
    assert published is None or published <= fetched, (
        f"published_at {published.isoformat()} must not be later than fetched_at {fetched.isoformat()}"
    )
    relevance, heat = _scores(query, stock_name, title, clean_content, published)
    return IntelItem(
        stock_code=stock_code,
        stock_name=clean_text(stock_name),
        source=source,
        source_type=source_type,
        source_id=source_id,
        title=clean_text(title),
        raw_content=raw_content,
        clean_content=clean_content,
        content_kind=content_kind,
        url=url,
        original_pdf_url=original_pdf_url,
        published_at=published.isoformat() if published else None,
        fetched_at=fetched.isoformat(),
        content_hash=_fingerprint(stock_code, source, source_id, title, url, published),
        text_hash=hashlib.md5(clean_content.encode("utf-8")).hexdigest(),
        relevance_score=relevance,
        heat_score=heat,
        heat_method="0.55*relevance+0.45*72h_exponential_freshness; no provider interaction metrics",
        source_metadata=metadata or {},
    )


class EastmoneyAdapter:
    def __init__(self) -> None:
        self.headers = {**HEADERS, "Referer": "https://so.eastmoney.com/"}

    async def resolve(self, query: str) -> tuple[str, str]:
        code, value = normalize_code_or_keyword(query)
        async with httpx.AsyncClient(headers=self.headers, timeout=httpx.Timeout(12, connect=8)) as client:
            try:
                response = await _get_with_retry(client, EASTMONEY_SUGGEST_URL, {"input": code or value, "type": 14})
            except httpx.HTTPError:
                if code:
                    # Official CNINFO lookup can still proceed if the symbol-name
                    # helper is temporarily unavailable.
                    return code, value
                raise
        rows = response.json().get("QuotationCodeTable", {}).get("Data", [])
        for row in rows:
            if row.get("Classify") == "AStock" and re.fullmatch(r"\d{6}", str(row.get("Code", ""))):
                if code and str(row.get("Code")) != code:
                    continue
                return str(row["Code"]), str(row.get("Name") or value)
        if code:
            return code, value
        raise ValueError(f"无法将“{value}”匹配到 A 股标的，请改用股票代码")

    async def search_news(self, query: str, code: str, stock_name: str, limit: int, broad: bool = False) -> list[IntelItem]:
        keyword = f"{stock_name} 最新 研报 公告 业绩" if broad else code
        param = {
            "uid": "", "keyword": keyword, "type": ["cmsArticleWebOld"], "client": "web",
            "clientType": "web", "clientVersion": "curr",
            "param": {"cmsArticleWebOld": {"searchScope": "default", "sort": "default", "pageIndex": 1,
                                             "pageSize": min(20, max(1, limit)), "preTag": "<em>", "postTag": "</em>"}},
        }
        async with httpx.AsyncClient(headers=self.headers, timeout=httpx.Timeout(15, connect=8)) as client:
            response = await _get_with_retry(client, EASTMONEY_SEARCH_URL, {"cb": "pulseSearch", "param": json.dumps(param, ensure_ascii=False, separators=(",", ":"))})
        data = _parse_jsonp(response.text).get("result", {}).get("cmsArticleWebOld", [])
        source, source_type, kind = ("eastmoney_search", "search", "search_snippet") if broad else ("eastmoney_news", "news", "summary")
        items = []
        for row in data:
            url = str(row.get("url") or "")
            if not url:
                continue
            content = str(row.get("content") or "")
            items.append(_make_item(
                query=query, stock_code=code, stock_name=stock_name, source=source, source_type=source_type,
                source_id=str(row.get("code") or url), title=str(row.get("title") or ""), raw_content=content,
                content_kind=kind, url=url, published_at=row.get("date"),
                metadata={"media_name": row.get("mediaName", ""), "image": row.get("image", ""), "search_keyword": keyword},
            ))
        return items


def _cninfo_request(params: dict[str, Any] | None = None, data: dict[str, Any] | None = None, url: str = CNINFO_QUERY_URL) -> bytes:
    headers = {
        **HEADERS, "Referer": "https://www.cninfo.com.cn/",
        "Content-Type": "application/x-www-form-urlencoded; charset=UTF-8",
        "X-Requested-With": "XMLHttpRequest",
    }
    if data is None:
        target = f"{url}?{urlencode(params or {})}"
        request = Request(target, headers=headers)
    else:
        request = Request(url, data=urlencode(data).encode("utf-8"), headers=headers)
    for attempt in range(3):
        try:
            with urlopen(request, timeout=20) as response:
                return response.read()
        except URLError:
            if attempt >= 2:
                raise
            time.sleep(0.35 * (2 ** attempt))
    raise RuntimeError("巨潮资讯连续重试后仍未返回有效响应")


class CninfoAdapter:
    @staticmethod
    def _column(code: str) -> str:
        if code.startswith(("60", "68", "9")):
            return "sse"
        if code.startswith(("4", "8")):
            return "bjse"
        return "szse"

    async def _query_page(self, code: str, page: int, page_size: int) -> list[dict[str, Any]]:
        column = self._column(code)
        params = {
            "pageNum": str(page), "pageSize": str(page_size), "column": column,
            "tabName": "fulltext", "plate": column, "stock": "", "searchkey": code,
            "secid": "", "category": "", "trade": "", "seDate": "",
            "sortName": "announcementTime", "sortType": "desc", "isHLtitle": "true",
        }
        raw = await asyncio.to_thread(_cninfo_request, None, params)
        payload = json.loads(raw.decode("utf-8", "replace"))
        return [row for row in payload.get("announcements", []) if str(row.get("secCode")) == code]

    @staticmethod
    def _extract_pdf(url: str) -> str:
        from pypdf import PdfReader
        parsed = urlparse(url)
        if parsed.scheme != "https" or parsed.hostname != "static.cninfo.com.cn":
            raise ValueError("巨潮公告 PDF 域名校验失败")
        req = Request(url, headers={**HEADERS, "Referer": "https://www.cninfo.com.cn/"})
        with urlopen(req, timeout=25) as response:
            data = response.read(20 * 1024 * 1024 + 1)
        if len(data) > 20 * 1024 * 1024:
            raise ValueError("公告 PDF 超过 20MB 限制")
        import io
        reader = PdfReader(io.BytesIO(data), strict=False)
        if reader.is_encrypted:
            try:
                reader.decrypt("")
            except Exception as exc:
                raise ValueError("公告 PDF 已加密，无法提取正文") from exc
        chunks = []
        for page in reader.pages[:100]:
            chunks.append(page.extract_text() or "")
            if sum(map(len, chunks)) >= 250_000:
                break
        text = "\n".join(chunks).strip()
        if len(text) < 80:
            raise ValueError("该公告 PDF 未能提取到足够正文")
        return text[:250_000]

    async def fetch(self, query: str, code: str, stock_name: str, limit: int) -> list[IntelItem]:
        rows: list[dict[str, Any]] = []
        for page in range(1, 4):
            rows.extend(await self._query_page(code, page, min(30, max(limit * 2, 10))))
            if len(rows) >= limit:
                break
        semaphore = asyncio.Semaphore(2)
        items: list[IntelItem] = []
        pdf_count = 0
        extraction_failures = 0

        async def one(row: dict[str, Any]) -> IntelItem | None:
            path = str(row.get("adjunctUrl") or "")
            if not path.lower().endswith(".pdf"):
                return None
            pdf_url = urljoin(CNINFO_PDF_BASE, path)
            async with semaphore:
                content = await asyncio.to_thread(self._extract_pdf, pdf_url)
            code_row = str(row.get("secCode") or code)
            date_ms = row.get("announcementTime")
            published = None
            if isinstance(date_ms, (int, float)):
                published = datetime.fromtimestamp(date_ms / 1000, timezone.utc).astimezone(SHANGHAI).isoformat()
            url = "https://www.cninfo.com.cn/new/disclosure/detail?stockCode=" + code_row + "&announcementId=" + str(row.get("announcementId", ""))
            return _make_item(
                query=query, stock_code=code, stock_name=str(row.get("secName") or stock_name),
                source="cninfo", source_type="announcement", source_id=str(row.get("announcementId") or path),
                title=str(row.get("announcementTitle") or ""), raw_content=content, content_kind="full_text",
                url=url, original_pdf_url=pdf_url, published_at=published,
                metadata={"org_id": row.get("orgId", ""), "announcement_type": row.get("announcementType", ""),
                          "pdf_bytes_kb": row.get("adjunctSize", "")},
            )

        for row in rows:
            path = str(row.get("adjunctUrl") or "")
            if path.lower().endswith(".pdf"):
                pdf_count += 1
            try:
                item = await one(row)
            except Exception:
                item = None
                if path.lower().endswith(".pdf"):
                    extraction_failures += 1
            if item:
                items.append(item)
                if len(items) >= limit:
                    break
            await asyncio.sleep(0.12)
        if pdf_count and extraction_failures == pdf_count and not items:
            raise RuntimeError(f"巨潮资讯 {pdf_count} 份公告 PDF 均未能抽取正文")
        return items


class TavilyAdapter:
    async def search(self, query: str, code: str, stock_name: str, limit: int) -> list[IntelItem]:
        api_key = os.getenv("TAVILY_API_KEY", "").strip()
        if not api_key:
            raise RuntimeError("Tavily 未配置 TAVILY_API_KEY")
        body = {"api_key": api_key, "query": f"{stock_name} A股 最新 新闻 公告 研报", "topic": "news", "time_range": "week", "max_results": min(limit, 10), "include_answer": False}
        async with httpx.AsyncClient(timeout=httpx.Timeout(15, connect=8)) as client:
            response = await client.post(TAVILY_SEARCH_URL, json=body)
            response.raise_for_status()
        items = []
        for row in response.json().get("results", []):
            url = str(row.get("url") or "")
            if not url:
                continue
            items.append(_make_item(
                query=query, stock_code=code, stock_name=stock_name, source="tavily", source_type="search",
                source_id=url, title=str(row.get("title") or ""), raw_content=str(row.get("content") or ""),
                content_kind="search_snippet", url=url, published_at=row.get("published_date"),
                metadata={"score": row.get("score"), "provider": "tavily"},
            ))
        return items


async def fetch_sources(query: str, limit: int, sources: list[str] | None = None) -> tuple[str, str, dict[str, list[IntelItem]], dict[str, str]]:
    eastmoney = EastmoneyAdapter()
    code, stock_name = await eastmoney.resolve(query)
    selected = sources or ["cninfo", "eastmoney_news", "eastmoney_search"]
    result: dict[str, list[IntelItem]] = {}
    errors: dict[str, str] = {}
    runners = {
        "cninfo": lambda: CninfoAdapter().fetch(query, code, stock_name, limit),
        "eastmoney_news": lambda: eastmoney.search_news(query, code, stock_name, limit, False),
        "eastmoney_search": lambda: eastmoney.search_news(query, code, stock_name, limit, True),
        "tavily": lambda: TavilyAdapter().search(query, code, stock_name, limit),
    }
    invalid = [source for source in selected if source not in runners]
    if invalid:
        raise ValueError(f"未知数据源：{', '.join(invalid)}")
    tasks = await asyncio.gather(*(runners[source]() for source in selected), return_exceptions=True)
    for source, task in zip(selected, tasks):
        if isinstance(task, Exception):
            errors[source] = str(task)[:300]
        else:
            result[source] = task
    return code, stock_name, result, errors


async def _cli(query: str, limit: int, save_raw: Path | None = None) -> None:
    code, name, results, errors = await fetch_sources(query, limit, ["cninfo"])
    items = [item for group in results.values() for item in group]
    print(f"{name} ({code}): {len(items)} 条真实记录")
    for index, item in enumerate(items, 1):
        print(f"\n[{index}] [{SOURCE_NAMES.get(item.source, item.source)}] {item.title}\n类型: {item.content_kind}\n发布时间: {item.published_at}\n原文: {item.url}\n正文预览: {item.raw_content[:240]}")
    for source, error in errors.items():
        print(f"\n来源失败 [{source}]: {error}")
    if save_raw:
        save_raw.parent.mkdir(parents=True, exist_ok=True)
        save_raw.write_text(json.dumps([item.as_dict() for item in items], ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n原始快照已写入：{save_raw}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fetch original A-share off-market intelligence")
    parser.add_argument("query", help="A-share six-digit code or company name")
    parser.add_argument("--limit", type=int, default=10, choices=range(1, 21))
    parser.add_argument("--save-raw", type=Path, help="Optional JSON snapshot path")
    args = parser.parse_args()
    asyncio.run(_cli(args.query, args.limit, args.save_raw))
