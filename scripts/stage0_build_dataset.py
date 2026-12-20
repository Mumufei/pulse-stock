# -*- coding: utf-8 -*-
"""Stage 0: build a time-indexed modelling dataset for 30m/11:30 anchors.

For each stock and each trading-day 11:30 anchor:
* features use only bars/news available at or before the anchor;
* labels use the next 40 closed 30m bars (about 5 trading days);
* text features come from the backfilled intel (rule version, plus optional
  model-quantised version);
* train/valid/test are separated by anchor date with an embargo gap longer than
  the 5-day label horizon.

Outputs (under work/deepseek/stage0):
* raw_market/<code>_30m.json, <code>_daily.json
* dataset/stage0_samples.csv
* dataset/stage0_summary.json
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
from datetime import date, datetime, time as dtime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
STAGE0 = Path(__file__).resolve().parents[2] / "stage0"
os.environ.setdefault("MARKET_CACHE_DIR", str(STAGE0 / "market_cache"))
sys.path.insert(0, str(REPO / "backend"))

from app import aligner, market  # noqa: E402
from app.indicators import compute_indicators  # noqa: E402
from app.sentiment import quantify_item  # noqa: E402
from app.symbols import normalize_symbol  # noqa: E402

SH = ZoneInfo("Asia/Shanghai")
STOCKS = [
    ("600519", "贵州茅台"),
    ("300750", "宁德时代"),
    ("002594", "比亚迪"),
    ("300308", "中际旭创"),
    ("300059", "东方财富"),
    ("601318", "中国平安"),
    ("000858", "五粮液"),
    ("600036", "招商银行"),
]
SPLIT_PROFILES = {
    "pilot": {
        "train": ("2026-07-01", "2026-10-23"),
        "valid": ("2026-11-03", "2026-11-20"),
        "test": ("2026-12-01", "2026-12-11"),
    },
    "full2026": {
        # 228 anchor dates from 2026-01-05 to 2026-12-11; 5-trading-day purge gaps
        "train": ("2026-01-05", "2026-07-16"),
        "valid": ("2026-07-24", "2026-09-17"),
        "test": ("2026-09-28", "2026-12-11"),
    },
}
SPLIT_RANGES = SPLIT_PROFILES["pilot"]
WINDOW_HOURS = 48.0
HORIZON_BARS = 40
MIN_RELEVANCE = 0.45
SOURCE_PRIORITY = {"cninfo": 0, "eastmoney_news": 1, "eastmoney_search": 2, "tavily": 3}


def bars_frame(rows: list[dict]) -> pd.DataFrame:
    columns = ["time", "open", "high", "low", "close", "volume", "amount", "turnover_rate"]
    frame = pd.DataFrame(rows)
    for column in columns:
        if column not in frame.columns:
            frame[column] = np.nan
    frame["time"] = frame["time"].astype(str)
    for column in columns[1:]:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    return frame[columns]


def add_common_features(frame: pd.DataFrame) -> pd.DataFrame:
    out = compute_indicators(frame.copy())
    out = out.sort_values("time").reset_index(drop=True)
    close = out["close"]
    log_ret = np.log(close / close.shift(1))
    out["log_ret"] = log_ret
    for bars in (1, 5, 20, 60):
        out[f"ret_{bars}bar"] = close / close.shift(bars) - 1.0
    for window in (20, 60):
        out[f"vol_{window}bar"] = log_ret.rolling(window, min_periods=window).std(ddof=1)
        out[f"up_ratio_{window}bar"] = (log_ret > 0).rolling(window, min_periods=window).mean()
    for window in (5, 20, 60):
        out[f"ma{window}_gap"] = close / out[f"ma{window}"] - 1.0
    out["boll_pos"] = (close - out["boll_lower"]) / (out["boll_upper"] - out["boll_lower"])
    out["dif_norm"] = out["dif"] / close
    out["dea_norm"] = out["dea"] / close
    out["macd_norm"] = out["macd"] / close
    out["turnover_5bar"] = out["turnover_rate"].rolling(5, min_periods=5).mean()
    return out


def daily_context_features(daily_frame: pd.DataFrame) -> pd.DataFrame:
    out = add_common_features(daily_frame)
    close = out["close"]
    log_ret = out["log_ret"]
    out["mu_ret_20d"] = log_ret.rolling(20, min_periods=20).mean()
    out["sigma_vol_20d"] = log_ret.rolling(20, min_periods=20).std(ddof=1)
    out["p_up_20d"] = (log_ret > 0).rolling(20, min_periods=20).mean()
    out["vol20_ann_pct"] = out["sigma_vol_20d"] * math.sqrt(250) * 100
    out["z_in_proxy"] = (
        1.5 * out["mu_ret_20d"] / (out["sigma_vol_20d"] + 0.001) + 2.0 * (out["p_up_20d"] - 0.5)
    ).clip(-2.0, 2.0)
    # 60-day max drawdown (using only past data at each row)
    out["max_dd_60d"] = close.rolling(60, min_periods=60).apply(
        lambda values: (values / np.maximum.accumulate(values) - 1.0).min(), raw=True
    )
    out["close"] = close
    return out


def _split_for(day: str) -> str | None:
    for split, (start, end) in SPLIT_RANGES.items():
        if start <= day <= end:
            return split
    return None


def load_intel(code: str, intel_dir: Path, calendar: set[str] | None) -> list[dict]:
    path = intel_dir / f"{code}.jsonl"
    if not path.exists():
        return []
    items = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        item = json.loads(line)
        if float(item.get("relevance_score") or 0) < MIN_RELEVANCE:
            continue
        available, policy = aligner.available_at(item.get("published_at"), str(item.get("source") or ""), calendar)
        if available is None:
            continue
        item["available_at"] = available.isoformat()
        item["_available_dt"] = available
        item["_policy"] = policy
        item["_quant"] = quantify_item(item)
        items.append(item)
    items.sort(key=lambda item: item["_available_dt"])
    return items


def _norm_title(title: str) -> str:
    return re.sub(r"[\s\W_]+", "", str(title or "").lower())


def dedupe_items(items: list[dict]) -> list[dict]:
    ordered = sorted(
        items,
        key=lambda item: (
            SOURCE_PRIORITY.get(str(item.get("source") or ""), 9),
            -len(str(item.get("clean_content") or item.get("raw_content") or "")),
        ),
    )
    seen: set[str] = set()
    kept: list[dict] = []
    for item in ordered:
        key = _norm_title(item.get("title")) or str(item.get("text_hash") or item.get("content_hash") or "")
        if key in seen:
            continue
        seen.add(key)
        kept.append(item)
    return kept


def aggregate_quant(items: list[dict], anchor: datetime, key: str) -> dict:
    """Aggregate one quant source (``_quant`` or ``_model_quant``) for an anchor."""
    scored = []
    for item in items:
        quant = item.get(key)
        if not quant:
            continue
        available = item["_available_dt"]
        if available > anchor:
            continue
        hours = max(0.0, (anchor - available).total_seconds() / 3600.0)
        half_life = max(1e-6, float(quant.get("half_life_hours") or 48.0))
        decay = 2.0 ** (-hours / half_life)
        weight = float(quant.get("impact_intensity") or 0.0) * float(quant.get("confidence") or 0.0) * decay
        scored.append((weight, float(quant.get("polarity_score") or 0.0), float(quant.get("impact_intensity") or 0.0)))
    weight_sum = sum(row[0] for row in scored)
    if weight_sum <= 0:
        return {"n": 0, "S_ext": 0.0, "I_ext": 0.0, "D_ext": 0.0, "bull_ratio": 0.0, "weight_sum": 0.0}
    s_ext = sum(w * p for w, p, _ in scored) / weight_sum
    i_ext = sum(w * i for w, _, i in scored) / weight_sum
    d_ext = math.sqrt(sum(w * (p - s_ext) ** 2 for w, p, _ in scored) / weight_sum)
    bull = sum(w for w, p, _ in scored if p > 0.1) / weight_sum
    return {
        "n": len(scored),
        "S_ext": round(s_ext, 4),
        "I_ext": round(i_ext, 4),
        "D_ext": round(d_ext, 4),
        "bull_ratio": round(bull, 3),
        "weight_sum": round(weight_sum, 4),
    }


def text_features_for_anchor(items: list[dict], anchor: datetime) -> dict:
    """Select eligible items for one anchor and compute rule (+optional model) features."""
    window_start = anchor - timedelta(hours=WINDOW_HOURS)
    eligible = [
        item
        for item in items
        if window_start <= item["_available_dt"] <= anchor and float(item.get("relevance_score") or 0) >= MIN_RELEVANCE
    ]
    kept = dedupe_items(eligible)
    rule = aggregate_quant(kept, anchor, "_quant")
    model = aggregate_quant(kept, anchor, "_model_quant")
    # Coverage: weight share of kept items that have a model score.
    model_covered = [item for item in kept if item.get("_model_quant")]
    total_weight = 0.0
    covered_weight = 0.0
    for item in kept:
        quant = item["_quant"]
        hours = max(0.0, (anchor - item["_available_dt"]).total_seconds() / 3600.0)
        decay = 2.0 ** (-hours / max(1e-6, float(quant.get("half_life_hours") or 48.0)))
        weight = float(quant.get("impact_intensity") or 0) * float(quant.get("confidence") or 0) * decay
        total_weight += weight
        if item.get("_model_quant"):
            covered_weight += weight
    return {
        "text_n_window": len(eligible),
        "text_n_used": rule["n"],
        "S_ext_rule": rule["S_ext"],
        "I_ext_rule": rule["I_ext"],
        "D_ext_rule": rule["D_ext"],
        "bull_ratio_rule": rule["bull_ratio"],
        "text_weight_sum": rule["weight_sum"],
        "text_window_start": window_start.isoformat(),
        "text_window_end": anchor.isoformat(),
        "text_n_model": model["n"],
        "S_ext_model": model["S_ext"] if model["n"] else np.nan,
        "I_ext_model": model["I_ext"] if model["n"] else np.nan,
        "D_ext_model": model["D_ext"] if model["n"] else np.nan,
        "bull_ratio_model": model["bull_ratio"] if model["n"] else np.nan,
        "text_model_coverage": round(covered_weight / total_weight, 3) if total_weight > 0 else 0.0,
    }


def load_model_quant(path: Path | None) -> dict[str, dict]:
    if not path or not path.exists():
        return {}
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        key = str(row.get("content_hash") or "")
        if key:
            out[key] = row
    return out


def build_stock_rows(code: str, name: str, calendar: set[str] | None, raw_dir: Path, intel_dir: Path, model_quant: dict[str, dict], refresh: bool, full_minute: bool = False) -> list[dict]:
    inst = normalize_symbol(code)
    stem = f"{code}_30m_full" if full_minute else f"{code}_30m"
    raw30_path = raw_dir / f"{stem}.json"
    rawday_path = raw_dir / f"{code}_daily.json"
    if refresh or not raw30_path.exists():
        if full_minute:
            loaded = market._load_minute_bars(inst, "30")
            raw30 = {"points": loaded["rows"], "source": loaded.get("source"), "fetched_at": loaded.get("fetched_at")}
        else:
            raw30 = market.fetch_kline(inst, period="30m", range_key="6M", adjust="none")
        raw30_path.write_text(json.dumps(raw30, ensure_ascii=False), encoding="utf-8")
    else:
        raw30 = json.loads(raw30_path.read_text(encoding="utf-8"))
    if refresh or not rawday_path.exists():
        rawday = market.fetch_kline(inst, period="day", range_key="2Y", adjust="qfq")
        rawday_path.write_text(json.dumps(rawday, ensure_ascii=False), encoding="utf-8")
    else:
        rawday = json.loads(rawday_path.read_text(encoding="utf-8"))

    points30 = raw30.get("points") if isinstance(raw30, dict) else raw30
    frame30 = add_common_features(bars_frame(points30 or []))
    daily = daily_context_features(bars_frame(rawday.get("points") or []))
    # For daily context use the last completed daily bar strictly before the anchor date.
    daily_dates = daily["time"].str[:10].tolist()
    daily_positions = {d: idx for idx, d in enumerate(daily_dates)}

    items = load_intel(code, intel_dir, calendar)
    for item in items:
        item["_model_quant"] = model_quant.get(str(item.get("content_hash") or ""))

    rows: list[dict] = []
    close_series = frame30["close"].to_numpy(dtype=float)
    time_series = frame30["time"].tolist()
    for i, time_text in enumerate(time_series):
        if not time_text.endswith("11:30"):
            continue
        anchor_date = time_text[:10]
        split = _split_for(anchor_date)
        if split is None:
            continue
        if i + HORIZON_BARS >= len(frame30):
            continue
        day = frame30.iloc[i]
        close_anchor = float(day["close"])
        if not np.isfinite(close_anchor) or close_anchor <= 0:
            continue
        anchor = datetime.strptime(time_text, "%Y-%m-%d %H:%M").replace(tzinfo=SH)
        # Daily context strictly before anchor date.
        prior_date = anchor_date
        idx = bisect_prior(daily_dates, prior_date)
        if idx is None:
            continue
        drow = daily.iloc[idx]
        prev_close = float(drow["close"])
        if not np.isfinite(prev_close) or prev_close <= 0:
            continue
        today = frame30[frame30["time"].str.startswith(anchor_date)]
        today = today[today["time"] <= time_text]
        first_open = float(today.iloc[0]["open"]) if not today.empty else float(day["open"])
        day_high = float(today["high"].max())
        day_low = float(today["low"].min())
        future_close = float(close_series[i + HORIZON_BARS])
        fwd_ret = future_close / close_anchor - 1.0
        future_log_ret = np.diff(np.log(close_series[i : i + HORIZON_BARS + 1]))
        fwd_vol = float(np.std(future_log_ret, ddof=1))
        text_feat = text_features_for_anchor(items, anchor)

        row = {
            "stock_code": code,
            "stock_name": name,
            "anchor_ts": anchor.isoformat(),
            "anchor_date": anchor_date,
            "anchor_time": time_text,
            "split": split,
            "anchor_close": round(close_anchor, 4),
            "prev_daily_close": round(prev_close, 4),
            "label_fwd_40bar_ret": round(fwd_ret, 6),
            "label_dir": int(fwd_ret > 0),
            "label_fwd_40bar_vol": round(fwd_vol, 6),
            "horizon_bars": HORIZON_BARS,
            "n_30m_bars": int(i + 1),
            "daily_as_of": str(drow["time"])[:10],
            "calendar_source": "akshare-sina" if calendar else "weekday-fallback",
            "z_in_proxy": round(float(drow["z_in_proxy"]), 4) if np.isfinite(drow["z_in_proxy"]) else np.nan,
            # 30m anchor features
            "m30_change_pct": float(day["change_pct"]) if np.isfinite(day["change_pct"]) else np.nan,
            "m30_amplitude": float(day["amplitude"]) if np.isfinite(day["amplitude"]) else np.nan,
            "m30_volume_ratio": float(day["volume_ratio"]) if np.isfinite(day["volume_ratio"]) else np.nan,
            "m30_ret_5bar": float(day["ret_5bar"]) if np.isfinite(day["ret_5bar"]) else np.nan,
            "m30_ret_20bar": float(day["ret_20bar"]) if np.isfinite(day["ret_20bar"]) else np.nan,
            "m30_ret_60bar": float(day["ret_60bar"]) if np.isfinite(day["ret_60bar"]) else np.nan,
            "m30_vol_20bar": float(day["vol_20bar"]) if np.isfinite(day["vol_20bar"]) else np.nan,
            "m30_up_ratio_20bar": float(day["up_ratio_20bar"]) if np.isfinite(day["up_ratio_20bar"]) else np.nan,
            "m30_ma5_gap": float(day["ma5_gap"]) if np.isfinite(day["ma5_gap"]) else np.nan,
            "m30_ma20_gap": float(day["ma20_gap"]) if np.isfinite(day["ma20_gap"]) else np.nan,
            "m30_ma60_gap": float(day["ma60_gap"]) if np.isfinite(day["ma60_gap"]) else np.nan,
            "m30_boll_pos": float(day["boll_pos"]) if np.isfinite(day["boll_pos"]) else np.nan,
            "m30_dif_norm": float(day["dif_norm"]) if np.isfinite(day["dif_norm"]) else np.nan,
            "m30_dea_norm": float(day["dea_norm"]) if np.isfinite(day["dea_norm"]) else np.nan,
            "m30_macd_norm": float(day["macd_norm"]) if np.isfinite(day["macd_norm"]) else np.nan,
            "m30_rsi6": float(day["rsi6"]) if np.isfinite(day["rsi6"]) else np.nan,
            "m30_rsi12": float(day["rsi12"]) if np.isfinite(day["rsi12"]) else np.nan,
            "m30_rsi24": float(day["rsi24"]) if np.isfinite(day["rsi24"]) else np.nan,
            "intraday_gap": round((first_open / prev_close - 1.0), 6),
            "intraday_morning_ret": round((close_anchor / prev_close - 1.0), 6),
            "intraday_day_range": round((day_high - day_low) / prev_close, 6),
            # daily context features (strictly before anchor date)
            "d_ret_1d": float(drow["ret_1bar"]) if np.isfinite(drow["ret_1bar"]) else np.nan,
            "d_ret_5d": float(drow["ret_5bar"]) if np.isfinite(drow["ret_5bar"]) else np.nan,
            "d_ret_20d": float(drow["ret_20bar"]) if np.isfinite(drow["ret_20bar"]) else np.nan,
            "d_ret_60d": float(drow["ret_60bar"]) if np.isfinite(drow["ret_60bar"]) else np.nan,
            "d_vol20_ann": float(drow["vol20_ann_pct"]) if np.isfinite(drow["vol20_ann_pct"]) else np.nan,
            "d_up_ratio_20d": float(drow["p_up_20d"]) if np.isfinite(drow["p_up_20d"]) else np.nan,
            "d_max_dd_60d": float(drow["max_dd_60d"]) if np.isfinite(drow["max_dd_60d"]) else np.nan,
            "d_turnover_5d": float(drow["turnover_5bar"]) if np.isfinite(drow["turnover_5bar"]) else np.nan,
            "d_ma5_gap": float(drow["ma5_gap"]) if np.isfinite(drow["ma5_gap"]) else np.nan,
            "d_ma20_gap": float(drow["ma20_gap"]) if np.isfinite(drow["ma20_gap"]) else np.nan,
            "d_ma60_gap": float(drow["ma60_gap"]) if np.isfinite(drow["ma60_gap"]) else np.nan,
            "d_boll_pos": float(drow["boll_pos"]) if np.isfinite(drow["boll_pos"]) else np.nan,
            "d_dif_norm": float(drow["dif_norm"]) if np.isfinite(drow["dif_norm"]) else np.nan,
            "d_dea_norm": float(drow["dea_norm"]) if np.isfinite(drow["dea_norm"]) else np.nan,
            "d_macd_norm": float(drow["macd_norm"]) if np.isfinite(drow["macd_norm"]) else np.nan,
            "d_rsi6": float(drow["rsi6"]) if np.isfinite(drow["rsi6"]) else np.nan,
            "d_rsi12": float(drow["rsi12"]) if np.isfinite(drow["rsi12"]) else np.nan,
            "d_rsi24": float(drow["rsi24"]) if np.isfinite(drow["rsi24"]) else np.nan,
            "d_mu_ret_20d": float(drow["mu_ret_20d"]) if np.isfinite(drow["mu_ret_20d"]) else np.nan,
            "d_sigma_vol_20d": float(drow["sigma_vol_20d"]) if np.isfinite(drow["sigma_vol_20d"]) else np.nan,
            "d_p_up_20d": float(drow["p_up_20d"]) if np.isfinite(drow["p_up_20d"]) else np.nan,
        }
        row.update(text_feat)
        rows.append(row)
    return rows


def bisect_prior(dates: list[str], anchor_date: str) -> int | None:
    """Index of the last daily date strictly before ``anchor_date``."""
    lo, hi = 0, len(dates)
    while lo < hi:
        mid = (lo + hi) // 2
        if dates[mid] < anchor_date:
            lo = mid + 1
        else:
            hi = mid
    return lo - 1 if lo > 0 else None


def main() -> None:
    global SPLIT_RANGES
    parser = argparse.ArgumentParser()
    parser.add_argument("--codes", default="")
    parser.add_argument("--universe-json", default="", help="JSON list of {code,name}; overrides --codes")
    parser.add_argument("--split-profile", choices=sorted(SPLIT_PROFILES), default="pilot")
    parser.add_argument("--full-minute", action="store_true", help="fetch the full ~1970-bar 30m history instead of 6M")
    parser.add_argument("--refresh-market", action="store_true")
    parser.add_argument("--intel-dir", default=str(STAGE0 / "intel_history"))
    parser.add_argument("--model-quant", default=str(STAGE0.parent / "stage1" / "model_quant" / "model_quant.jsonl"))
    parser.add_argument("--out-dir", default=str(STAGE0 / "dataset"))
    parser.add_argument("--raw-dir", default=str(STAGE0 / "raw_market"))
    args = parser.parse_args()
    SPLIT_RANGES = SPLIT_PROFILES[args.split_profile]

    codes = STOCKS
    if args.universe_json:
        raw_universe = json.loads(Path(args.universe_json).read_text(encoding="utf-8"))
        codes = [(str(item["code"]), str(item["name"])) for item in raw_universe]
    elif args.codes:
        wanted = {code.strip() for code in args.codes.split(",") if code.strip()}
        codes = [(code, name) for code, name in STOCKS if code in wanted]
    calendar, cal_source = aligner.load_calendar()
    print("calendar:", cal_source, len(calendar or []))
    model_quant = load_model_quant(Path(args.model_quant))
    print("model_quant records:", len(model_quant))
    raw_dir = Path(args.raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    all_rows: list[dict] = []
    for code, name in codes:
        print("build", code, name, flush=True)
        try:
            rows = build_stock_rows(
                code, name, calendar, raw_dir, Path(args.intel_dir), model_quant, args.refresh_market, full_minute=args.full_minute
            )
        except Exception as exc:  # noqa: BLE001
            print(f"  ERROR {code}: {type(exc).__name__}: {exc}")
            continue
        print(f"  rows: {len(rows)}", flush=True)
        all_rows.extend(rows)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(all_rows)
    frame.to_csv(out_dir / "stage0_samples.csv", index=False, encoding="utf-8-sig")
    summary = {
        "stocks": [{"code": c, "name": n} for c, n in codes],
        "split_profile": args.split_profile,
        "split_ranges": SPLIT_RANGES,
        "full_minute": bool(args.full_minute),
        "label": f"forward return over next {HORIZON_BARS} closed 30m bars (anchor close -> close of bar i+{HORIZON_BARS}); dir = ret>0",
        "window_hours": WINDOW_HOURS,
        "row_count": int(len(frame)),
        "rows_by_split": {str(k): int(v) for k, v in frame["split"].value_counts().items()} if not frame.empty else {},
        "rows_by_stock": {str(k): int(v) for k, v in frame["stock_code"].value_counts().items()} if not frame.empty else {},
        "text_coverage": {
            "anchors_with_text": int((frame["text_n_used"] > 0).sum()) if not frame.empty else 0,
            "anchors_with_model_text": int((frame["text_n_model"] > 0).sum()) if not frame.empty and "text_n_model" in frame else 0,
            "model_quant_records_loaded": len(model_quant),
        },
        "calendar_source": cal_source,
        "feature_columns": [c for c in frame.columns.tolist() if c not in {
            "stock_code", "stock_name", "anchor_ts", "anchor_date", "anchor_time", "split",
            "label_fwd_40bar_ret", "label_dir", "label_fwd_40bar_vol",
        }],
    }
    (out_dir / "stage0_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("saved", out_dir / "stage0_samples.csv", "rows", len(frame))


if __name__ == "__main__":
    main()
