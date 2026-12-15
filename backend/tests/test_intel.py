import hashlib
import hmac
import json
import os
import tempfile
import time
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import AsyncMock, patch

import httpx

from app.intel import SHANGHAI, IntelItem, _make_item, _parse_datetime, _parse_json_or_jsonp, _safe_http_url, clean_text, normalize_code_or_keyword
from app.intel_store import insert_items, list_items
from app.main import app


def item(source="cninfo", hash_value="hash-1", published="2026-12-02T09:00:00+00:00", score=0.8, heat=0.7):
    return IntelItem(
        stock_code="600519", stock_name="贵州茅台", source=source, source_type="announcement",
        source_id=hash_value, title="贵州茅台会议决议公告", raw_content="<p>原文</p>", clean_content="原文",
        content_kind="full_text", url="https://www.cninfo.com.cn/item/" + hash_value,
        original_pdf_url="https://static.cninfo.com.cn/item.pdf", published_at=published,
        fetched_at="2026-12-02T17:00:00+08:00", content_hash=hash_value, text_hash="md5-text-hash",
        relevance_score=score, heat_score=heat, heat_method="test", source_metadata={"fixture": True},
    )


class IntelUtilsTest(unittest.TestCase):
    def test_clean_text_removes_markup_noise_and_collapses_spacing(self):
        raw = "<p>公告正文</p><script>ignored()</script><p>（文章来源：东方财富）</p><p>免责声明：仅供参考</p>"
        self.assertEqual(clean_text(raw), "公告正文")
        self.assertEqual(clean_text("&lt;em&gt;命中词&lt;/em&gt;&amp;正文"), "命中词&正文")

    def test_normalize_code_or_company_keyword(self):
        self.assertEqual(normalize_code_or_keyword("SH600519"), ("600519", "SH600519"))
        self.assertEqual(normalize_code_or_keyword("贵州茅台"), (None, "贵州茅台"))
        with self.assertRaises(ValueError):
            normalize_code_or_keyword("  ")

    def test_jsonp_response_is_decoded(self):
        self.assertEqual(_parse_json_or_jsonp("callback({\"data\":1});"), {"data": 1})

    def test_external_links_reject_script_schemes(self):
        with self.assertRaises(ValueError):
            _safe_http_url("javascript:alert(1)")
        self.assertEqual(_safe_http_url("https://example.org/item"), "https://example.org/item")

    def test_company_names_from_highlighted_source_are_cleaned(self):
        record = _make_item(query="600519", stock_code="600519", stock_name="&lt;em&gt;贵州茅台&lt;/em&gt;",
            source="cninfo", source_type="announcement", source_id="announcement-1",
            title="公告", raw_content="正文", content_kind="full_text",
            url="https://www.cninfo.com.cn/item/1", published_at="2026-12-01")
        self.assertEqual(record.stock_name, "贵州茅台")

    def test_naive_provider_time_is_interpreted_as_shanghai_time(self):
        parsed = _parse_datetime("2026-12-08 17:35:00")
        self.assertEqual(parsed.tzinfo, SHANGHAI)
        self.assertEqual(parsed.isoformat(), "2026-12-08T17:35:00+08:00")

    def test_item_asserts_publish_time_is_not_after_fetch_time(self):
        record = _make_item(query="600519", stock_code="600519", stock_name="贵州茅台",
            source="eastmoney_news", source_type="news", source_id="old-news",
            title="新闻", raw_content="正文", content_kind="summary",
            url="https://example.com/news", published_at="2026-12-08 17:35:00")
        published = _parse_datetime(record.published_at)
        fetched = _parse_datetime(record.fetched_at)
        self.assertEqual(fetched.tzinfo, SHANGHAI)
        self.assertLessEqual(published, fetched)
        with self.assertRaises(AssertionError):
            _make_item(query="600519", stock_code="600519", stock_name="贵州茅台",
                source="eastmoney_news", source_type="news", source_id="future-news",
                title="未来新闻", raw_content="正文", content_kind="summary",
                url="https://example.com/future", published_at="2099-01-01 00:00:00")

    def test_real_announcement_snapshot_contains_ten_original_records(self):
        fixture = Path(__file__).parent / "fixtures" / "cninfo_600519.json"
        records = json.loads(fixture.read_text(encoding="utf-8"))
        self.assertEqual(len(records), 10)
        for row in records:
            self.assertEqual(row["stock_code"], "600519")
            self.assertTrue(row["title"] and row["published_at"] and row["raw_content"].strip())
            self.assertIn("www.cninfo.com.cn", row["url"])
            self.assertTrue(row["original_pdf_url"].startswith("https://static.cninfo.com.cn/"))
            self.assertEqual(row["content_kind"], "full_text")


class IntelStoreTest(unittest.TestCase):
    def test_hash_unique_insert_is_idempotent_and_keeps_raw_and_clean(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "intel.sqlite"
            self.assertEqual(insert_items([item()], path), (1, 1))
            self.assertEqual(insert_items([item()], path), (1, 0))
            total, rows = list_items("600519", path=path)
        self.assertEqual(total, 1)
        self.assertEqual(rows[0]["raw_content"], "<p>原文</p>")
        self.assertEqual(rows[0]["clean_content"], "原文")
        self.assertEqual(rows[0]["source_metadata"]["fixture"], True)
        self.assertEqual(rows[0]["source_metadata"]["original_pdf_url"], "https://static.cninfo.com.cn/item.pdf")

    def test_clean_text_hash_is_second_idempotency_key(self):
        first = item(hash_value="source-id-one")
        second = replace(first, source_id="source-id-two", content_hash="another-content-hash", url="https://www.cninfo.com.cn/item/two")
        self.assertEqual(first.text_hash, second.text_hash)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "intel.sqlite"
            self.assertEqual(insert_items([first], path), (1, 1))
            self.assertEqual(insert_items([second], path), (1, 0))
            total, rows = list_items("600519", path=path)
        self.assertEqual(total, 1)
        self.assertEqual(rows[0]["text_hash"], first.text_hash)

    def test_source_filter_and_deterministic_score_sort(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "intel.sqlite"
            insert_items([item("cninfo", "a", score=.3), item("eastmoney_news", "b", score=.9, heat=.2)], path)
            total, rows = list_items("600519", source="all", sort="relevance", path=path)
            filtered, news = list_items("600519", source="eastmoney_news", path=path)
        self.assertEqual(total, 2)
        self.assertEqual(rows[0]["content_hash"], "b")
        self.assertEqual((filtered, len(news)), (1, 1))

    def test_missing_publish_time_is_not_replaced_with_fetch_time(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "intel.sqlite"
            insert_items([item(hash_value="unknown-time", published=None)], path)
            _, rows = list_items("600519", path=path)
        self.assertEqual(rows[0]["published_at"], "")

    def test_legacy_stock_name_markup_is_cleaned_when_read(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "intel.sqlite"
            legacy = replace(item(hash_value="legacy-name"), stock_name="<em>贵州茅台</em>")
            insert_items([legacy], path)
            _, rows = list_items("600519", path=path)
        self.assertEqual(rows[0]["stock_name"], "贵州茅台")


class IntelApiTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.client = httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test")

    async def asyncTearDown(self):
        await self.client.aclose()

    async def test_manual_fetch_persists_and_returns_source_partial_failure(self):
        os.environ["STOCK_INTEL_DB_PATH"] = tempfile.mktemp(suffix=".sqlite")
        report = {"query": "600519", "stock_code": "600519", "stock_name": "贵州茅台", "fetched": 1,
                  "inserted": 1, "skipped": 0, "sources": {"cninfo": {"name": "巨潮资讯公告", "fetched": 1, "failed": False},
                  "eastmoney_news": {"name": "东方财富财经新闻", "fetched": 0, "failed": True, "error": "timeout"}}}
        with patch("app.main._run_intel", new=AsyncMock(return_value=report)):
            response = await self.client.post("/api/v1/intel/fetch", json={"query": "600519", "sources": ["cninfo"]})
        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.json()["sources"]["eastmoney_news"]["failed"])

    async def test_health_reports_live_market_sources(self):
        with patch("app.main.market_phase", return_value={"phase": "已收盘"}):
            response = await self.client.get("/api/v1/health")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.json()["data_source"],
            {"quotes": "live", "history": "live", "intel": "live"},
        )
        self.assertFalse(response.json()["market"]["is_mock"])

    async def test_scheduled_endpoint_rejects_missing_signature(self):
        os.environ["INTEL_SCHEDULER_SECRET"] = "test-secret"
        response = await self.client.post("/api/v1/intel/scheduled", content=b"{}")
        self.assertEqual(response.status_code, 401)

    async def test_scheduled_endpoint_accepts_valid_hmac(self):
        secret, body, timestamp = "test-secret", b"{}", str(int(time.time()))
        os.environ["INTEL_SCHEDULER_SECRET"] = secret
        signature = hmac.new(secret.encode(), timestamp.encode() + b"." + body, hashlib.sha256).hexdigest()
        with patch("app.main._run_intel", new=AsyncMock(return_value={"stock_code": "600519"})):
            response = await self.client.post("/api/v1/intel/scheduled", content=body,
                headers={"X-Pulse-Timestamp": timestamp, "X-Pulse-Signature": signature})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["status"], "ok")


if __name__ == "__main__":
    unittest.main()
