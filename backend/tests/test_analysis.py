from __future__ import annotations

import unittest
from datetime import date, datetime, timedelta
from unittest.mock import patch

from app import aligner, analysis
from app.sentiment import quantify_item

SH = aligner.SHANGHAI
CAL = {"2026-12-15", "2026-12-16", "2026-12-17", "2026-12-18", "2026-12-21", "2026-12-22"}


def make_item(**overrides):
    base = {
        "content_hash": "hash-a",
        "stock_code": "600519",
        "stock_name": "贵州茅台",
        "source": "eastmoney_news",
        "source_type": "news",
        "source_id": "a",
        "title": "贵州茅台拟今日发放320亿元现金红利",
        "raw_content": "贵州茅台拟发放现金红利，每10股派256元，合计320亿元。",
        "clean_content": "贵州茅台拟发放现金红利，每10股派256元，合计320亿元。",
        "content_kind": "summary",
        "url": "https://example.com/a",
        "original_pdf_url": "",
        "published_at": "2026-12-18T06:43:13+08:00",
        "fetched_at": "2026-12-20T10:00:00+08:00",
        "text_hash": "text-a",
        "relevance_score": 0.45,
        "heat_score": 0.5,
        "heat_method": "test",
        "source_metadata": {},
    }
    base.update(overrides)
    return base


class AlignerTest(unittest.TestCase):
    def test_session_rules(self):
        cases = [
            ("2026-12-18 14:00:00", "eastmoney_news", "2026-12-18 14:00:00", "same_session"),
            ("2026-12-18 09:28:00", "eastmoney_news", "2026-12-18 09:30:00", "pre_market_next_open"),
            ("2026-12-18 12:00:00", "eastmoney_news", "2026-12-18 13:00:00", "lunch_next_open"),
            ("2026-12-18 15:30:00", "eastmoney_news", "2026-12-21 09:30:00", "after_close_next_open"),
            ("2026-12-19 10:00:00", "eastmoney_news", "2026-12-21 09:30:00", "non_trading_day_next_open"),
            ("2026-12-17 20:42:00", "eastmoney_news", "2026-12-18 09:30:00", "after_close_next_open"),
            ("2026-12-17", "eastmoney_news", "2026-12-18 09:30:00", "date_only_next_trading_day"),
            ("2026-12-17T00:00:00+08:00", "cninfo", "2026-12-18 09:30:00", "cninfo_t1"),
        ]
        for raw, source, expected, policy in cases:
            available, actual_policy = aligner.available_at(raw, source, CAL)
            self.assertEqual(available.isoformat() if available else None, datetime.fromisoformat(expected).replace(tzinfo=SH).isoformat(), raw)
            self.assertEqual(actual_policy, policy, raw)
        self.assertEqual(aligner.available_at(None, "eastmoney_news", CAL), (None, "missing_published_at"))

    def test_lunch_news_cannot_be_used_at_1130_anchor(self):
        anchor = datetime(2026, 12, 18, 11, 30, tzinfo=SH)
        window_start = anchor - timedelta(hours=48)
        try:
            news = aligner.align_item(make_item(published_at="2026-12-18T12:00:00+08:00"), anchor, window_start, CAL)
            self.assertEqual(news["alignment_status"], "future_relative_to_anchor")
            self.assertEqual(news["available_at"], "2026-12-18T13:00:00+08:00")
        except Exception as exc:  # pragma: no cover
            self.fail(exc)

    def test_pre_market_news_is_usable_at_1130(self):
        anchor = datetime(2026, 12, 18, 11, 30, tzinfo=SH)
        window_start = anchor - timedelta(hours=48)
        news = aligner.align_item(make_item(), anchor, window_start, CAL)
        self.assertEqual(news["alignment_status"], "eligible")
        self.assertEqual(news["available_at"], "2026-12-18T09:30:00+08:00")

    def test_status_classification(self):
        anchor = datetime(2026, 12, 18, 11, 30, tzinfo=SH)
        window_start = anchor - timedelta(hours=48)
        self.assertEqual(
            aligner.align_item(make_item(published_at="2026-12-18T12:44:16+08:00"), anchor, window_start, CAL)["alignment_status"],
            "future_relative_to_anchor",
        )
        self.assertEqual(
            aligner.align_item(make_item(published_at="2026-12-14T10:00:00+08:00"), anchor, window_start, CAL)["alignment_status"],
            "outside_window",
        )
        self.assertEqual(
            aligner.align_item(make_item(published_at="2026-12-17T20:42:00+08:00"), anchor, window_start, CAL)["alignment_status"],
            "eligible",
        )

    def test_default_anchor_and_future_anchor(self):
        now = datetime(2026, 12, 20, 10, 0, tzinfo=SH)
        self.assertEqual(aligner.default_anchor(now, CAL).isoformat(), "2026-12-18T11:30:00+08:00")
        self.assertEqual(aligner.default_anchor(datetime(2026, 12, 18, 12, 0, tzinfo=SH), CAL).isoformat(), "2026-12-18T11:30:00+08:00")
        self.assertEqual(aligner.default_anchor(datetime(2026, 12, 18, 10, 0, tzinfo=SH), CAL).isoformat(), "2026-12-17T11:30:00+08:00")
        with self.assertRaises(ValueError):
            aligner.resolve_anchor("2026-12-21 11:30", now=now, calendar=CAL)

    def test_bar_filter_uses_close_time(self):
        rows = [
            {"time": "2026-12-18 10:00", "open": 1, "high": 1, "low": 1, "close": 1, "volume": 1},
            {"time": "2026-12-18 11:00", "open": 1, "high": 1, "low": 1, "close": 1, "volume": 1},
            {"time": "2026-12-18 11:30", "open": 1, "high": 1, "low": 1, "close": 1, "volume": 1},
            {"time": "2026-12-18 13:30", "open": 1, "high": 1, "low": 1, "close": 1, "volume": 1},
        ]
        eligible, closes = aligner.filter_bars(rows, datetime(2026, 12, 18, 11, 30, tzinfo=SH), "30m")
        self.assertEqual([row["time"] for row in eligible], ["2026-12-18 10:00", "2026-12-18 11:00", "2026-12-18 11:30"])
        self.assertEqual(len(closes), 3)
        daily, _ = aligner.filter_bars([{"time": "2026-12-18"}, {"time": "2026-12-17"}], datetime(2026, 12, 18, 11, 30, tzinfo=SH), "day")
        self.assertEqual([row["time"] for row in daily], ["2026-12-17"])


class SentimentTest(unittest.TestCase):
    def test_dividend_is_positive_with_evidence(self):
        result = quantify_item(make_item())
        self.assertEqual(result["event_type"], "DIVIDEND_BUYBACK")
        self.assertGreater(result["polarity_score"], 0.4)
        self.assertGreater(result["impact_intensity"], 0.5)
        self.assertEqual(result["half_life_hours"], 240.0)
        self.assertIn("现金红利", result["evidence_span"])
        self.assertEqual(result["method"], "rule-v1")

    def test_regulatory_investigation_is_negative(self):
        item = make_item(
            title="某公司因涉嫌信息披露违法违规被立案调查",
            clean_content="公司收到中国证监会立案告知书，因涉嫌信息披露违法违规被立案调查。",
            raw_content="公司收到中国证监会立案告知书，因涉嫌信息披露违法违规被立案调查。",
        )
        result = quantify_item(item)
        self.assertEqual(result["event_type"], "REGULATION_RISK")
        self.assertLess(result["polarity_score"], -0.4)
        self.assertGreater(result["impact_intensity"], 0.8)

    def test_negated_negative_term_is_not_counted(self):
        item = make_item(
            title="控股股东承诺未减持公司股份",
            clean_content="公司控股股东承诺未减持公司股份。",
            raw_content="公司控股股东承诺未减持公司股份。",
        )
        result = quantify_item(item)
        self.assertEqual(result["polarity_score"], 0.0)

    def test_neutral_notice_is_neutral_and_reproducible(self):
        item = make_item(
            title="关于召开2026年第一次临时股东大会的通知",
            clean_content="公司拟于近期召开2026年第一次临时股东大会，审议相关议案。",
            raw_content="公司拟于近期召开2026年第一次临时股东大会，审议相关议案。",
        )
        first = quantify_item(item)
        second = quantify_item(item)
        self.assertEqual(first, second)
        self.assertEqual(first["polarity_score"], 0.0)
        self.assertEqual(first["event_type"], "OTHER")
        self.assertLess(first["confidence"], 0.65)

    def test_order_contract_event(self):
        item = make_item(
            title="公司中标重大项目",
            clean_content="公司中标某重大项目，合同金额约5亿元。",
            raw_content="公司中标某重大项目，合同金额约5亿元。",
        )
        result = quantify_item(item)
        self.assertEqual(result["event_type"], "ORDER_CONTRACT")
        self.assertGreater(result["polarity_score"], 0.3)


class TextAggregationTest(unittest.TestCase):
    def test_alignment_filter_dedupe_and_weighted_aggregation(self):
        anchor = datetime(2026, 12, 18, 11, 30, tzinfo=SH)
        window_start = anchor - timedelta(hours=48)
        items = [
            make_item(content_hash="a", title="贵州茅台拟今日发放320亿元现金红利", text_hash="ta"),
            make_item(
                content_hash="b",
                source="eastmoney_search",
                source_type="search",
                content_kind="search_snippet",
                title="贵州茅台拟今日发放320亿元现金红利",
                text_hash="tb",
                published_at="2026-12-18T09:28:00+08:00",
            ),
            make_item(
                content_hash="c",
                title="食品饮料行业资金流出榜：贵州茅台等5股净流出资金超亿元",
                clean_content="食品饮料行业资金流出榜：贵州茅台等5股净流出资金超亿元。",
                raw_content="食品饮料行业资金流出榜：贵州茅台等5股净流出资金超亿元。",
                text_hash="tc",
                published_at="2026-12-17T20:00:00+08:00",
            ),
            make_item(
                content_hash="d",
                source="eastmoney_search",
                content_kind="search_snippet",
                title="港股评级汇总：东吴证券维持百胜中国买入评级",
                clean_content="港股评级汇总：东吴证券维持百胜中国买入评级。",
                raw_content="港股评级汇总：东吴证券维持百胜中国买入评级。",
                relevance_score=0.0,
                published_at="2026-12-17T15:19:00+08:00",
            ),
            make_item(
                content_hash="e",
                title="贵州茅台：2027年全面推进渠道转型",
                clean_content="贵州茅台：2027年全面推进渠道转型。",
                raw_content="贵州茅台：2027年全面推进渠道转型。",
                published_at="2026-12-19T22:34:00+08:00",
            ),
            make_item(
                content_hash="f",
                title="贵州茅台2026年度中期分红方案",
                clean_content="贵州茅台2026年度中期分红方案。",
                raw_content="贵州茅台2026年度中期分红方案。",
                published_at="2026-12-14T10:00:00+08:00",
            ),
        ]
        text = analysis.build_text_snapshot("600519", anchor, window_start, CAL, items_override=items)
        counts = text["counts"]
        self.assertEqual(counts["stored"], 6)
        self.assertEqual(counts["eligible_time"], 4)
        self.assertEqual(counts["irrelevant"], 1)
        self.assertEqual(counts["deduped"], 1)
        self.assertEqual(counts["used"], 2)
        self.assertEqual(counts["future_relative_to_anchor"], 1)
        self.assertEqual(counts["outside_window"], 1)
        window = text["window"]
        self.assertEqual(window["n_items"], 2)
        scores = text["items"]
        self.assertTrue(all(item["available_at"] <= anchor.isoformat() for item in scores))
        self.assertTrue(all(item["source"] == "eastmoney_news" for item in scores))
        weight_sum = sum(item["weight"] for item in scores)
        manual_s = sum(item["weight"] * item["polarity_score"] for item in scores) / weight_sum
        manual_i = sum(item["weight"] * item["impact_intensity"] for item in scores) / weight_sum
        manual_d = (sum(item["weight"] * (item["polarity_score"] - manual_s) ** 2 for item in scores) / weight_sum) ** 0.5
        self.assertAlmostEqual(window["S_ext"], round(manual_s, 4), places=3)
        self.assertAlmostEqual(window["I_ext"], round(manual_i, 4), places=3)
        self.assertAlmostEqual(window["D_ext"], round(manual_d, 4), places=3)
        self.assertEqual(window["source_mix"], {"eastmoney_news": 2})
        self.assertEqual(window["n_positive"], 1)
        self.assertEqual(window["n_negative"], 1)


def _synthetic_bars():
    start_day = date(2026, 12, 14)
    times = ["10:00", "10:30", "11:00", "11:30", "13:30", "14:00", "14:30", "15:00"]
    bars = []
    index = 0
    for offset in range(5):
        day = start_day + timedelta(days=offset)
        for clock in times:
            close = 1500.0 + index * 0.5
            bars.append(
                {
                    "time": f"{day.isoformat()} {clock}",
                    "open": close - 0.3,
                    "high": close + 1.0,
                    "low": close - 1.0,
                    "close": close,
                    "volume": 100000 + index * 1000,
                    "amount": (100000 + index * 1000) * close,
                    "turnover_rate": 0.5,
                }
            )
            index += 1
    daily = []
    day = date(2026, 9, 1)
    close = 1400.0
    while day <= date(2026, 12, 18):
        if day.weekday() < 5:
            close += 1.0
            daily.append(
                {
                    "time": day.isoformat(),
                    "open": close - 0.5,
                    "high": close + 2.0,
                    "low": close - 2.0,
                    "close": close,
                    "volume": 200000,
                    "amount": 200000 * close,
                    "turnover_rate": 0.4,
                }
            )
        day += timedelta(days=1)
    return bars, daily


class BuildAnalysisTest(unittest.TestCase):
    def test_build_analysis_with_mocked_market_and_intel(self):
        bars30, daily = _synthetic_bars()
        raw30 = {"name": "贵州茅台", "source": "test-sina", "is_stale": False, "points": bars30, "meta": {}}
        rawday = {"name": "贵州茅台", "source": "test-tencent", "is_stale": False, "points": daily, "meta": {}}
        items = [
            make_item(),
            make_item(
                content_hash="c",
                title="食品饮料行业资金流出榜：贵州茅台等5股净流出资金超亿元",
                clean_content="食品饮料行业资金流出榜：贵州茅台等5股净流出资金超亿元。",
                raw_content="食品饮料行业资金流出榜：贵州茅台等5股净流出资金超亿元。",
                text_hash="tc",
                published_at="2026-12-17T20:00:00+08:00",
            ),
            make_item(
                content_hash="e",
                title="贵州茅台：2027年全面推进渠道转型",
                clean_content="贵州茅台：2027年全面推进渠道转型。",
                raw_content="贵州茅台：2027年全面推进渠道转型。",
                published_at="2026-12-19T22:34:00+08:00",
            ),
        ]

        def fake_kline(inst, *, period="day", range_key="1Y", adjust="qfq"):
            return raw30 if period == "30m" else rawday

        with patch.object(analysis.market, "fetch_kline", side_effect=fake_kline), patch.object(
            analysis.market, "fetch_profile", return_value={"name": "贵州茅台", "industry": "食品饮料"}
        ), patch.object(analysis.intel_store, "list_items", return_value=(len(items), items)):
            result = analysis.build_analysis(
                "600519",
                anchor="2026-12-18 11:30",
                window_hours=48,
                now=datetime(2026, 12, 20, 10, 0, tzinfo=SH),
                calendar=CAL,
            )

        self.assertEqual(result["meta"]["code"], "600519")
        self.assertEqual(result["meta"]["name"], "贵州茅台")
        self.assertEqual(result["meta"]["freq"], "30m")
        self.assertEqual(result["meta"]["window_hours"], 48.0)
        self.assertTrue(result["assertions"]["no_future_items_used"])
        self.assertTrue(result["assertions"]["all_published_le_anchor"])
        self.assertTrue(result["assertions"]["all_available_le_anchor"])
        self.assertTrue(result["assertions"]["kline_all_closed_le_anchor"])
        self.assertEqual(result["market"]["anchor_bar"]["time"], "2026-12-18 11:30")
        self.assertEqual(result["market"]["daily_context"]["as_of"], "2026-12-17")
        self.assertEqual(result["text"]["window"]["n_items"], 2)
        self.assertEqual(result["text"]["counts"]["future_relative_to_anchor"], 1)
        self.assertIn("CSI", result["fusion"]["proxy_note"] + result["report_md"])
        self.assertIn("不是上涨概率", result["fusion"]["disclaimer"])
        self.assertIn("场内外综合分析", result["report_md"])
        self.assertRegex(result["meta"]["snapshot_hash"], r"^[0-9a-f]{16}$")


if __name__ == "__main__":
    unittest.main()
