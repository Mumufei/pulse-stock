import json
import math
import time
import unittest
from datetime import datetime
from pathlib import Path
from unittest.mock import patch
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

import app.market as market
from app.indicators import compute_features, compute_indicators, detect_anomalies, indicator_snapshot
from app.market import (
    _normalize_values,
    _parse_em_quote_row,
    _parse_tencent_quote_line,
    _rows_from_em_kline_payload,
)
from app.symbols import Instrument, instrument_from_search, limit_pct, normalize_symbol

FIXTURES = Path(__file__).parent / "fixtures"


def make_frame(closes, volumes=None, opens=None, highs=None, lows=None):
    size = len(closes)
    volumes = volumes or [1_000_000] * size
    opens = opens or list(closes)
    highs = highs or [max(open_value, close) for open_value, close in zip(opens, closes)]
    lows = lows or [min(open_value, close) for open_value, close in zip(opens, closes)]
    times = pd.date_range("2026-01-01", periods=size, freq="B").strftime("%Y-%m-%d").tolist()
    return pd.DataFrame(
        {
            "time": times,
            "open": opens,
            "high": highs,
            "low": lows,
            "close": closes,
            "volume": volumes,
            "amount": [volume * close for volume, close in zip(volumes, closes)],
        }
    )


class SymbolTest(unittest.TestCase):
    def test_common_a_share_spellings(self):
        self.assertEqual(normalize_symbol("600519").symbol, "SH600519")
        self.assertEqual(normalize_symbol("sh600519").symbol, "SH600519")
        self.assertEqual(normalize_symbol("600519.SH").symbol, "SH600519")
        self.assertEqual(normalize_symbol("300750").symbol, "SZ300750")
        self.assertEqual(normalize_symbol("000001").symbol, "SZ000001")
        self.assertEqual(normalize_symbol("000001").kind, "stock")
        self.assertEqual(normalize_symbol("920001").symbol, "BJ920001")
        self.assertEqual(normalize_symbol("920001").kind, "stock")

    def test_indices_require_exchange_disambiguation(self):
        self.assertEqual(normalize_symbol("SH000001").symbol, "SH000001")
        self.assertEqual(normalize_symbol("SH000001").kind, "index")
        self.assertEqual(normalize_symbol("SZ399001").kind, "index")
        self.assertEqual(normalize_symbol("sh000300").symbol, "SH000300")
        self.assertEqual(normalize_symbol("SH000300").kind, "index")

    def test_unsupported_symbols_are_rejected(self):
        for value in ("", "AAPL", "00700.HK", "12345", "abcdef"):
            with self.assertRaises(ValueError):
                normalize_symbol(value)

    def test_limit_rules(self):
        self.assertEqual(limit_pct(normalize_symbol("600519"), "贵州茅台"), 10.0)
        self.assertEqual(limit_pct(normalize_symbol("600519"), "*ST测试"), 5.0)
        self.assertEqual(limit_pct(normalize_symbol("300750"), "宁德时代"), 20.0)
        self.assertEqual(limit_pct(normalize_symbol("688981"), "中芯国际"), 20.0)
        self.assertEqual(limit_pct(normalize_symbol("920001"), "纬达光电"), 30.0)
        self.assertIsNone(limit_pct(normalize_symbol("SH000300"), "沪深300"))

    def test_search_row_mapping_filters_funds(self):
        stock = instrument_from_search({"Code": "300750", "Name": "宁德时代", "Classify": "AStock", "SecurityTypeName": "深A", "QuoteID": "0.300750"})
        self.assertEqual(stock.symbol, "SZ300750")
        index = instrument_from_search({"Code": "000001", "Name": "上证指数", "Classify": "Index", "SecurityTypeName": "指数", "QuoteID": "1.000001"})
        self.assertEqual(index.symbol, "SH000001")
        self.assertEqual(index.kind, "index")
        self.assertIsNone(instrument_from_search({"Code": "510300", "Name": "沪深300ETF", "Classify": "Fund", "QuoteID": "1.510300"}))


class IndicatorTest(unittest.TestCase):
    def setUp(self):
        self.closes = [10 + 0.12 * i + math.sin(i / 3) * 0.25 for i in range(90)]
        self.frame = make_frame(self.closes)

    def test_ma_boll_macd_and_rsi_are_consistent(self):
        frame = compute_indicators(self.frame)
        last = frame.iloc[-1]
        self.assertAlmostEqual(last["ma5"], np.mean(self.closes[-5:]), places=6)
        self.assertAlmostEqual(last["ma20"], np.mean(self.closes[-20:]), places=6)
        mid = np.mean(self.closes[-20:])
        std = np.std(self.closes[-20:], ddof=0)
        self.assertAlmostEqual(last["boll_mid"], mid, places=6)
        self.assertAlmostEqual(last["boll_upper"], mid + 2 * std, places=6)
        self.assertAlmostEqual(last["boll_lower"], mid - 2 * std, places=6)
        self.assertAlmostEqual(last["macd"], 2 * (last["dif"] - last["dea"]), places=6)
        for column in ("rsi6", "rsi12", "rsi24"):
            self.assertGreaterEqual(last[column], 0)
            self.assertLessEqual(last[column], 100)
        self.assertEqual(frame["ma60"].notna().sum(), len(frame) - 59)

    def test_monotonic_series_rsi_is_high_and_flat_is_neutral(self):
        rising = compute_indicators(make_frame([10 + i for i in range(40)]))
        self.assertAlmostEqual(rising.iloc[-1]["rsi6"], 100.0, places=2)
        flat = compute_indicators(make_frame([10] * 40))
        self.assertAlmostEqual(flat.iloc[-1]["rsi6"], 50.0, places=2)

    def test_snapshot_has_multiple_indicator_signals(self):
        frames = compute_indicators(self.frame)
        snapshot = indicator_snapshot(frames)
        self.assertIn("ma20", snapshot["latest"])
        self.assertIn("dif", snapshot["latest"])
        self.assertIn("rsi6", snapshot["latest"])
        labels = " ".join(signal["indicator"] for signal in snapshot["signals"])
        for indicator in ("MA", "MACD", "RSI", "BOLL"):
            self.assertIn(indicator, labels)

    def test_features_include_return_volatility_and_price_range(self):
        frames = compute_indicators(self.frame)
        features = compute_features(frames, bars_per_year=250)
        self.assertAlmostEqual(features["return_5d_pct"], (self.closes[-1] / self.closes[-6] - 1) * 100, places=1)
        self.assertGreater(features["volatility_20d_annualized_pct"], 0)
        self.assertGreaterEqual(features["price_q95"], features["price_median"])
        self.assertGreaterEqual(features["price_median"], features["price_q05"])
        self.assertGreaterEqual(features["up_ratio_20d_pct"], 0)
        self.assertLessEqual(features["up_ratio_20d_pct"], 100)


class AnomalyTest(unittest.TestCase):
    def test_limit_up_limit_down_and_volume_spike(self):
        closes = [10.0] * 30 + [11.0, 9.9]
        volumes = [1_000_000] * 30 + [3_000_000, 1_000_000]
        opens = [10.0] * 30 + [10.5, 10.4]
        highs = [10.0] * 30 + [11.0, 10.5]
        lows = [10.0] * 30 + [10.4, 9.9]
        frame = compute_indicators(make_frame(closes, volumes, opens, highs, lows))
        anomalies = detect_anomalies(frame, normalize_symbol("000001"), period="day", name="平安银行")
        types = {item["type"] for item in anomalies}
        self.assertIn("limit_up", types)
        self.assertIn("limit_down", types)
        self.assertIn("volume_spike", types)

    def test_st_and_chinext_limits_use_board_rules(self):
        st_closes = [10.0] * 30 + [10.5]
        st_opens = [10.0] * 30 + [10.2]
        st_frame = compute_indicators(make_frame(st_closes, opens=st_opens, highs=[10.0] * 30 + [10.5], lows=[10.0] * 30 + [10.0]))
        st_anomalies = detect_anomalies(st_frame, normalize_symbol("600519"), period="day", name="*ST测试")
        self.assertTrue(any(item["type"] == "limit_up" for item in st_anomalies))

        cyb_closes = [10.0] * 30 + [12.0]
        cyb_frame = compute_indicators(make_frame(cyb_closes, opens=[10.0] * 30 + [10.8], highs=[10.0] * 30 + [12.0], lows=[10.0] * 30 + [10.5]))
        cyb_anomalies = detect_anomalies(cyb_frame, normalize_symbol("300750"), period="day", name="宁德时代")
        self.assertTrue(any(item["type"] == "limit_up" for item in cyb_anomalies))

    def test_minute_volume_spike_is_supported(self):
        closes = [10.0] * 10 + [10.1]
        volumes = [100_000] * 10 + [500_000]
        frame = compute_indicators(make_frame(closes, volumes))
        anomalies = detect_anomalies(frame, normalize_symbol("600519"), period="5m", name="贵州茅台")
        self.assertTrue(any(item["type"] == "volume_spike" for item in anomalies))


class ProviderParserTest(unittest.TestCase):
    def test_tencent_quote_fixture(self):
        line = (FIXTURES / "tencent_quote_600519.txt").read_text(encoding="utf-8")
        quote = _parse_tencent_quote_line(normalize_symbol("600519"), line)
        self.assertEqual(quote["name"], "贵州茅台")
        self.assertEqual(quote["price"], 1539.8)
        self.assertEqual(quote["change_pct"], -0.14)
        self.assertEqual(quote["volume"], 2_760_900)
        self.assertEqual(quote["amount"], 4262662515.0)
        self.assertEqual(quote["limit_up"], 1696.2)
        self.assertEqual(quote["limit_down"], 1387.8)
        self.assertFalse(quote["is_mock"])
        self.assertEqual(quote["source"], "腾讯财经")

    def test_eastmoney_quote_fallback_fixture(self):
        payload = json.loads((FIXTURES / "eastmoney_quote_600519.json").read_text(encoding="utf-8"))
        row = payload["data"]["diff"][0]
        quote = _parse_em_quote_row(normalize_symbol("600519"), row)
        self.assertEqual(quote["name"], "贵州茅台")
        self.assertEqual(quote["price"], 1539.8)
        self.assertEqual(quote["volume"], 2_760_900)
        self.assertAlmostEqual(quote["market_cap"], 19248.76, places=2)
        self.assertEqual(quote["limit_up"], 1696.2)

    def test_eastmoney_kline_payload_parsing(self):
        payload = {"data": {"klines": ["2026-12-14,1535.00,1539.80,1549.89,1533.01,27609,4262662515.00,1.09,-0.14,-2.20,0.22"]}}
        rows = _rows_from_em_kline_payload(payload)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["time"], "2026-12-14")
        self.assertEqual(rows[0]["volume"], 2_760_900)
        self.assertEqual(rows[0]["amount"], 4262662515.0)
        self.assertEqual(rows[0]["turnover_rate"], 0.22)

    def test_normalize_relative_series(self):
        values = _normalize_values([None, 10.0, 12.0, 8.0])
        self.assertIsNone(values[0])
        self.assertEqual(values[1], 100.0)
        self.assertEqual(values[2], 120.0)
        self.assertEqual(values[3], 80.0)

    def test_invalid_query_parameters_raise_value_error(self):
        inst = normalize_symbol("600519")
        with self.assertRaises(ValueError):
            market.fetch_kline(inst, period="year")
        with self.assertRaises(ValueError):
            market.fetch_kline(inst, period="day", range_key="10Y")
        with self.assertRaises(ValueError):
            market.fetch_kline(inst, period="day", range_key="1Y", adjust="bad")
        with self.assertRaises(ValueError):
            market.fetch_kline(inst, period="5m", range_key="1M")
        with self.assertRaises(ValueError):
            market.fetch_comparison(inst, "10Y")

    def test_adjust_normalization(self):
        self.assertEqual(market._normalize_adjust("", normalize_symbol("600519")), "qfq")
        self.assertEqual(market._normalize_adjust("RAW", normalize_symbol("600519")), "none")
        self.assertEqual(market._normalize_adjust("hfq", normalize_symbol("600519")), "hfq")
        self.assertEqual(market._normalize_adjust("qfq", normalize_symbol("SH000300")), "none")

    def test_cache_ttl_is_respected_in_memory(self):
        key = "unit-test-market-cache-ttl"
        calls: list[int] = []

        def loader():
            calls.append(len(calls) + 1)
            return {"value": calls[-1]}

        first, stale_first = market._cached(key, 1, loader)
        second, stale_second = market._cached(key, 1, loader)
        self.assertEqual(first["value"], 1)
        self.assertEqual(second["value"], 1)
        self.assertEqual(len(calls), 1)
        self.assertFalse(stale_first or stale_second)
        # A shorter TTL must be evaluated against the stored fetch time.
        time.sleep(0.02)
        third, _ = market._cached(key, 0, loader)
        time.sleep(0.02)
        fourth, _ = market._cached(key, 0, loader)
        self.assertEqual(third["value"], 2)
        self.assertEqual(fourth["value"], 3)
        self.assertEqual(len(calls), 3)


class ComparisonTest(unittest.TestCase):
    def test_index_comparison_uses_other_index_as_benchmark(self):
        frame = make_frame([100 + i * 0.2 for i in range(160)])
        with patch.object(market, "_daily_frame", side_effect=lambda inst, adjust: (frame, {"source": "test"}, False)), \
                patch.object(market, "fetch_quote", return_value={"name": "沪深300"}):
            result = market.fetch_comparison(normalize_symbol("SH000300"), "6M")
        primary = result["series"][0]
        self.assertEqual(primary["symbol"], "SH000300")
        self.assertTrue(primary["is_primary"])
        self.assertEqual(result["default_benchmark"], "SH000001")
        self.assertIsNotNone(result["excess_return_vs_default_pct"])

    def test_market_phase_boundaries(self):
        at_trading = datetime(2026, 12, 14, 10, 30, tzinfo=ZoneInfo("Asia/Shanghai"))
        at_close = datetime(2026, 12, 14, 15, 30, tzinfo=ZoneInfo("Asia/Shanghai"))
        at_lunch = datetime(2026, 12, 14, 12, 0, tzinfo=ZoneInfo("Asia/Shanghai"))
        with patch.object(market, "_is_trade_day", return_value=True):
            self.assertEqual(market.market_phase(at=at_trading)["phase"], "交易中")
            self.assertEqual(market.market_phase(at=at_lunch)["phase"], "午间休市")
            self.assertEqual(market.market_phase(at=at_close)["phase"], "已收盘")
        with patch.object(market, "_is_trade_day", return_value=False):
            self.assertEqual(market.market_phase(at=at_trading)["phase"], "休市")


if __name__ == "__main__":
    unittest.main()
