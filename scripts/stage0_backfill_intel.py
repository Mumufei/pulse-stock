# -*- coding: utf-8 -*-
"""Stage 0: backfill historical A-share intel for a small stock pool.

Sources:
* Eastmoney news search (JSONP API), paginated back to ``--start``;
* CNINFO announcements (date-range query + PDF text extraction).

Output: one JSONL per stock in ``--out`` plus ``summary.json``.
Only intel with relevance_score >= 0.45 is kept.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
import urllib.parse
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "backend"))

from app import intel  # noqa: E402

SH = ZoneInfo("Asia/Shanghai")

DEFAULT_STOCKS = [
    ("600519", "贵州茅台"),
    ("300750", "宁德时代"),
    ("002594", "比亚迪"),
    ("300308", "中际旭创"),
    ("300059", "东方财富"),
    ("601318", "中国平安"),
    ("000858", "五粮液"),
    ("600036", "招商银行"),
]


def parse_day(text: str) -> datetime:
    return datetime.strptime(text, "%Y-%m-%d").replace(tzinfo=SH)


async def _em_page(client, code: str, page: int, page_size: int) -> list[dict]:
    param = {
        "uid": "",
        "keyword": code,
        "type": ["cmsArticleWebOld"],
        "client": "web",
        "clientType": "web",
        "clientVersion": "curr",
        "param": {
            "cmsArticleWebOld": {
                "searchScope": "default",
                "sort": "default",
                "pageIndex": page,
                "pageSize": page_size,
                "preTag": "<em>",
                "postTag": "</em>",
            }
        },
    }
    response = await intel._get_with_retry(
        client,
        intel.EASTMONEY_SEARCH_URL,
        {"cb": "pulseSearch", "param": json.dumps(param, ensure_ascii=False, separators=(",", ":"))},
    )
    return intel._parse_jsonp(response.text).get("result", {}).get("cmsArticleWebOld", [])


async def fetch_eastmoney(code: str, name: str, start: datetime, end: datetime, max_pages: int, page_size: int = 20) -> list[dict]:
    headers = {**intel.HEADERS, "Referer": "https://so.eastmoney.com/"}
    rows_out: list[dict] = []
    seen: set[str] = set()
    async with intel.httpx.AsyncClient(headers=headers, timeout=intel.httpx.Timeout(30, connect=10)) as client:
        for page in range(1, max_pages + 1):
            try:
                rows = await _em_page(client, code, page, page_size)
            except Exception as exc:  # noqa: BLE001
                print(f"  [eastmoney] {code} page {page} failed: {type(exc).__name__}: {exc}")
                break
            if not rows:
                break
            dates = []
            for row in rows:
                url = str(row.get("url") or "").strip()
                published = row.get("date")
                parsed = intel._parse_datetime(published)
                if parsed is not None:
                    dates.append(parsed)
                if not url or parsed is None:
                    continue
                if parsed < start or parsed > end:
                    continue
                try:
                    item = intel._make_item(
                        query=code,
                        stock_code=code,
                        stock_name=name,
                        source="eastmoney_news",
                        source_type="news",
                        source_id=str(row.get("code") or url),
                        title=str(row.get("title") or ""),
                        raw_content=str(row.get("content") or ""),
                        content_kind="summary",
                        url=url,
                        published_at=published,
                        metadata={"media_name": row.get("mediaName", ""), "search_keyword": code, "backfill": "stage0"},
                    )
                except Exception:  # noqa: BLE001
                    continue
                if item.relevance_score < 0.45 or item.content_hash in seen:
                    continue
                seen.add(item.content_hash)
                rows_out.append(asdict(item))
            if dates and min(dates) < start:
                break
            await asyncio.sleep(0.25)
    return rows_out


async def fetch_cninfo(code: str, name: str, start: datetime, end: datetime) -> list[dict]:
    column = intel.CninfoAdapter._column(code)
    se_date = f"{start.strftime('%Y-%m-%d')}~{end.strftime('%Y-%m-%d')}"
    rows: list[dict] = []
    for page in range(1, 6):
        params = {
            "pageNum": str(page),
            "pageSize": "30",
            "column": column,
            "tabName": "fulltext",
            "plate": column,
            "stock": "",
            "searchkey": code,
            "secid": "",
            "category": "",
            "trade": "",
            "seDate": se_date,
            "sortName": "announcementTime",
            "sortType": "desc",
            "isHLtitle": "true",
        }
        try:
            raw = await asyncio.to_thread(intel._cninfo_request, None, params)
            payload = json.loads(raw.decode("utf-8", "replace"))
        except Exception as exc:  # noqa: BLE001
            print(f"  [cninfo] {code} page {page} failed: {type(exc).__name__}: {exc}")
            break
        announcements = [r for r in (payload.get("announcements") or []) if str(r.get("secCode")) == code]
        if not announcements:
            break
        rows.extend(announcements)
        if len(announcements) < 30:
            break
        await asyncio.sleep(0.25)

    out: list[dict] = []
    seen: set[str] = set()
    for row in rows:
        adjunct = str(row.get("adjunctUrl") or "")
        if not adjunct.lower().endswith(".pdf"):
            continue
        pdf_url = urllib.parse.urljoin(intel.CNINFO_PDF_BASE, adjunct)
        try:
            content = await asyncio.to_thread(intel.CninfoAdapter._extract_pdf, pdf_url)
        except Exception as exc:  # noqa: BLE001
            print(f"  [cninfo] {code} pdf failed: {type(exc).__name__}: {str(exc)[:120]}")
            continue
        date_ms = row.get("announcementTime")
        published = None
        if isinstance(date_ms, (int, float)):
            published = datetime.fromtimestamp(date_ms / 1000, intel.timezone.utc).astimezone(SH).isoformat()
        detail_url = (
            "https://www.cninfo.com.cn/new/disclosure/detail?stockCode=" + code + "&announcementId=" + str(row.get("announcementId", ""))
        )
        try:
            item = intel._make_item(
                query=code,
                stock_code=code,
                stock_name=name,
                source="cninfo",
                source_type="announcement",
                source_id=str(row.get("announcementId") or adjunct),
                title=str(row.get("announcementTitle") or "").replace("<em>", "").replace("</em>", ""),
                raw_content=content,
                content_kind="full_text",
                url=detail_url,
                published_at=published,
                original_pdf_url=pdf_url,
                metadata={"org_id": row.get("orgId", ""), "announcement_type": row.get("announcementType", ""), "backfill": "stage0"},
            )
        except Exception as exc:  # noqa: BLE001
            print(f"  [cninfo] {code} make_item failed: {exc}")
            continue
        if item.relevance_score >= 0.45 and item.content_hash not in seen:
            seen.add(item.content_hash)
            out.append(asdict(item))
        await asyncio.sleep(0.15)
    return out


async def backfill(
    codes: list[tuple[str, str]],
    start: datetime,
    end: datetime,
    out_dir: Path,
    max_pages: int,
    include_cninfo: bool,
    concurrency: int = 1,
    resume: bool = False,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {"start": start.isoformat(), "end": end.isoformat(), "stocks": {}}
    semaphore = asyncio.Semaphore(max(1, concurrency))

    async def process_one(code: str, name: str) -> tuple[str, str, int, int, str | None]:
        async with semaphore:
            path = out_dir / f"{code}.jsonl"
            if resume and path.exists() and path.stat().st_size > 0:
                items = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
                em_count = sum(1 for item in items if item.get("source") == "eastmoney_news")
                cn_count = sum(1 for item in items if item.get("source") == "cninfo")
                print(f"skip existing {code} {name}: {len(items)} items", flush=True)
                return code, name, em_count, cn_count, None
            print(f"backfill {code} {name} ...", flush=True)
            try:
                em_items = await fetch_eastmoney(code, name, start, end, max_pages)
                cn_items = await fetch_cninfo(code, name, start, end) if include_cninfo else []
                items = em_items + cn_items
                with path.open("w", encoding="utf-8") as handle:
                    for item in items:
                        handle.write(json.dumps(item, ensure_ascii=False) + "\n")
                print(f"  -> {code} news {len(em_items)}, cninfo {len(cn_items)}", flush=True)
                return code, name, len(em_items), len(cn_items), None
            except Exception as exc:  # noqa: BLE001
                print(f"  ERROR {code}: {type(exc).__name__}: {str(exc)[:200]}", flush=True)
                return code, name, 0, 0, f"{type(exc).__name__}: {str(exc)[:200]}"

    results = await asyncio.gather(*(process_one(code, name) for code, name in codes))
    for code, name, em_count, cn_count, error in results:
        summary["stocks"][code] = {
            "name": name,
            "eastmoney_news": em_count,
            "cninfo": cn_count,
            "total": em_count + cn_count,
        }
        if error:
            summary["stocks"][code]["error"] = error
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", default="2026-08-15")
    parser.add_argument("--end", default="2026-12-18")
    parser.add_argument("--out", default=str(Path(__file__).resolve().parents[2] / "stage0" / "intel_history"))
    parser.add_argument("--max-pages", type=int, default=30)
    parser.add_argument("--codes", default="")
    parser.add_argument("--universe-json", default="", help="JSON list of {code,name}; overrides the built-in stock list")
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--resume", action="store_true", help="skip stocks that already have a non-empty JSONL")
    parser.add_argument("--no-cninfo", action="store_true")
    args = parser.parse_args()
    codes = DEFAULT_STOCKS
    if args.universe_json:
        raw_universe = json.loads(Path(args.universe_json).read_text(encoding="utf-8"))
        codes = [(str(item["code"]), str(item["name"])) for item in raw_universe]
    elif args.codes:
        wanted = {code.strip() for code in args.codes.split(",") if code.strip()}
        codes = [(code, name) for code, name in DEFAULT_STOCKS if code in wanted]
    asyncio.run(
        backfill(
            codes,
            parse_day(args.start),
            parse_day(args.end),
            Path(args.out),
            args.max_pages,
            not args.no_cninfo,
            concurrency=args.concurrency,
            resume=args.resume,
        )
    )


if __name__ == "__main__":
    main()
