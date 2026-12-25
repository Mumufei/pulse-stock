# -*- coding: utf-8 -*-
"""Stage 5 data loading, KiT proxy and 2-hour feature construction.

All feature work is point-in-time: the only 30-minute bars used for the 11:30
anchor are bars ending at or before 11:30; 2-hour bars are built from 30m bars
and matched with a backward merge_asof.
"""
from __future__ import annotations

import json
from datetime import time
from pathlib import Path

import numpy as np
import pandas as pd

PROXY_COLS = [
    "kit_ret_mean", "kit_ret_std", "kit_p_up", "kit_q05", "kit_q25", "kit_q50",
    "kit_q75", "kit_q95", "kit_realized_vol",
]


def norm_code(s: pd.Series) -> pd.Series:
    return s.astype(str).str.replace(r"\.0$", "", regex=True).str.strip().str.zfill(6)


def load_config(path: str | Path) -> dict:
    import yaml
    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    cfg["_config_path"] = str(Path(path).resolve())
    return cfg


def paths(cfg: dict) -> dict:
    root = Path(cfg.get("data_root", "/cold_disk/gaolinfei/pulse-stock"))
    out = Path(cfg.get("output_dir", "data/stage5"))
    if not out.is_absolute():
        out = root / out
    return {
        "root": root,
        "out": out,
        "samples": root / cfg["data"]["samples"],
        "kit": root / cfg["data"]["kit"],
        "events": root / cfg["data"]["events"],
        "raw_market": root / cfg["data"]["raw_market"],
        "intel": root / cfg["data"]["intel"],
    }


def _h2_features_one(raw_path: Path) -> pd.DataFrame:
    raw = json.loads(raw_path.read_text(encoding="utf-8"))
    pts = raw.get("points", raw) if isinstance(raw, dict) else raw
    if not pts:
        return pd.DataFrame()
    df = pd.DataFrame(pts)
    df["ts"] = pd.to_datetime(df["time"])
    df["date"] = df["ts"].dt.strftime("%Y-%m-%d")
    df["hour"] = df["ts"].dt.hour
    df["minute"] = df["ts"].dt.minute
    df["am"] = (df["hour"] < 12)
    # 4x30m = 2h. Anchor at 11:30 uses the completed AM 2h bar.
    g = df.groupby(["date", "am"], sort=True)
    bars = g.agg(open=("open", "first"), high=("high", "max"), low=("low", "min"),
                 close=("close", "last"), volume=("volume", "sum")).reset_index()
    bars["end_ts"] = pd.to_datetime(
        bars["date"] + np.where(bars["am"], " 11:30:00", " 15:00:00")
    ).dt.tz_localize("Asia/Shanghai").dt.tz_convert("UTC")
    bars = bars.sort_values("end_ts").drop_duplicates("end_ts").reset_index(drop=True)
    close = pd.to_numeric(bars["close"], errors="coerce")
    high = pd.to_numeric(bars["high"], errors="coerce")
    low = pd.to_numeric(bars["low"], errors="coerce")
    vol = pd.to_numeric(bars["volume"], errors="coerce")
    ret = close.pct_change()
    out = pd.DataFrame({"end_ts": bars["end_ts"]})
    out["h2_ret_4"] = close / close.shift(4) - 1.0
    out["h2_ret_20"] = close / close.shift(20) - 1.0
    out["h2_vol_20"] = ret.rolling(20, min_periods=8).std(ddof=0) * np.sqrt(20.0)
    mean20 = close.rolling(20, min_periods=8).mean()
    out["h2_ma20_gap"] = close / mean20 - 1.0
    sd20 = close.rolling(20, min_periods=8).std(ddof=0)
    mid = mean20
    upper = mid + 2.0 * sd20
    lower = mid - 2.0 * sd20
    span = (upper - lower).replace(0, np.nan)
    out["h2_boll_pos"] = ((close - lower) / span).clip(0, 1).fillna(0.5)
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    dif = ema12 - ema26
    dea = dif.ewm(span=9, adjust=False).mean()
    out["h2_macd_norm"] = (2.0 * (dif - dea) / close.replace(0, np.nan)).fillna(0.0)
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(12, min_periods=6).mean()
    loss = (-delta.clip(upper=0)).rolling(12, min_periods=6).mean()
    rs = gain / loss.replace(0, np.nan)
    rsi = 100.0 - 100.0 / (1.0 + rs)
    rsi = rsi.where(~((loss == 0) & (gain > 0)), 100.0).where(~((loss == 0) & (gain == 0)), 50.0)
    out["h2_rsi12"] = rsi
    vmean20 = vol.rolling(20, min_periods=8).mean()
    out["h2_volume_ratio"] = vol / vmean20.replace(0, np.nan)
    out = out.replace([np.inf, -np.inf], np.nan)
    return out


def build_h2_features(panel: pd.DataFrame, raw_dir: Path, cache_path: Path | None = None) -> pd.DataFrame:
    """Create h2_* columns for every panel row; cache uses stock_code+anchor_date."""
    h2cols = ["h2_ret_4", "h2_ret_20", "h2_vol_20", "h2_ma20_gap", "h2_boll_pos",
              "h2_macd_norm", "h2_rsi12", "h2_volume_ratio"]
    if cache_path and cache_path.exists():
        cached = pd.read_parquet(cache_path)
        cached["stock_code"] = norm_code(cached["stock_code"])
        cached["anchor_date"] = cached["anchor_date"].astype(str)
        if len(cached) == len(panel) and cached["anchor_date"].nunique() == panel["anchor_date"].nunique():
            m = panel[["stock_code", "anchor_date"]].merge(cached, on=["stock_code", "anchor_date"], how="left")
            if set(h2cols).issubset(m.columns):
                out = panel.copy()
                for c in h2cols:
                    out[c] = m[c].to_numpy()
                return out
    out = panel[["stock_code", "anchor_date", "anchor_ts"]].copy()
    out["_ts"] = pd.to_datetime(out["anchor_ts"], utc=True)
    out = out.sort_values("_ts")
    pieces = []
    for code, anchors in out.groupby("stock_code", sort=False):
        raw_path = raw_dir / f"{code}_30m_full.json"
        if not raw_path.exists():
            continue
        b = _h2_features_one(raw_path)
        if b.empty:
            continue
        m = pd.merge_asof(anchors.sort_values("_ts"), b.sort_values("end_ts"),
                          left_on="_ts", right_on="end_ts", direction="backward")
        m["stock_code"] = code
        pieces.append(m)
    if not pieces:
        for c in h2cols:
            out[c] = np.nan
        return out.drop(columns=["_ts"])
    h2 = pd.concat(pieces, ignore_index=True)
    h2["_ts"] = pd.to_datetime(h2["_ts"], utc=True)
    h2 = h2.sort_values(["_ts", "stock_code"])
    # map back to original row order via original coordinates
    key = panel[["stock_code", "anchor_ts"]].copy()
    key["_ts"] = pd.to_datetime(key["anchor_ts"], utc=True)
    key["_row"] = np.arange(len(key))
    m = key.merge(h2, on=["stock_code", "_ts"], how="left", suffixes=("", "_h2"))
    m = m.sort_values("_row")
    for c in h2cols:
        panel[c] = m[c].to_numpy()
    if cache_path:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache = panel[["stock_code", "anchor_date"] + h2cols].copy()
        cache.to_parquet(cache_path, index=False)
    return panel


def load_panel(cfg: dict, kit_mode: str | None = None, use_h2_cache: bool = True) -> pd.DataFrame:
    p = paths(cfg)
    kit_mode = kit_mode or cfg.get("kit_mode", "auto")
    d = pd.read_csv(p["samples"], dtype={"stock_code": str})
    d["stock_code"] = norm_code(d["stock_code"])
    d["anchor_date"] = d["anchor_date"].astype(str)
    kit = pd.read_csv(p["kit"], dtype={"stock_code": str})
    kit["stock_code"] = norm_code(kit["stock_code"])
    kit["anchor_date"] = kit["anchor_date"].astype(str)
    kit = kit.drop(columns=[c for c in ["split"] if c in kit.columns and c != "anchor_date"], errors="ignore")
    ev = pd.read_csv(p["events"], dtype={"stock_code": str})
    ev["stock_code"] = norm_code(ev["stock_code"])
    ev["anchor_date"] = ev["anchor_date"].astype(str)
    df = d.merge(kit, on=["stock_code", "anchor_date"], how="left", validate="one_to_one")
    df = df.merge(ev, on=["stock_code", "anchor_date"], how="left", validate="one_to_one")
    if use_h2_cache:
        cache_path = p["out"] / "cache" / "h2_features.parquet"
        h2cols = ["h2_ret_4", "h2_ret_20", "h2_vol_20", "h2_ma20_gap", "h2_boll_pos",
                  "h2_macd_norm", "h2_rsi12", "h2_volume_ratio"]
        need_h2 = not all(c in df.columns for c in h2cols)
        if need_h2:
            df = build_h2_features(df, p["raw_market"], cache_path)
    else:
        need_h2 = True
        if need_h2:
            df = build_h2_features(df, p["raw_market"], None)
    # Strict point-in-time checks.
    anchor = pd.to_datetime(df["anchor_ts"], utc=True)
    tw_end = pd.to_datetime(df["text_window_end"], utc=True)
    tw_start = pd.to_datetime(df["text_window_start"], utc=True)
    if not (tw_end == anchor).all():
        raise AssertionError("text_window_end must equal anchor_ts")
    if not (tw_start == anchor - pd.Timedelta(hours=48)).all():
        raise AssertionError("text_window_start must equal anchor_ts - 48h")
    daily = pd.to_datetime(df["daily_as_of"])
    ad = pd.to_datetime(df["anchor_date"])
    if not (daily < ad).all():
        raise AssertionError("daily_as_of must be earlier than anchor_date")
    actual_mask = df["kit_ret_mean"].notna()
    if actual_mask.any():
        he = pd.to_datetime(df.loc[actual_mask, "kit_history_end"], errors="coerce")
        if getattr(he.dt, "tz", None) is None:
            he = he.dt.tz_localize("Asia/Shanghai", ambiguous="NaT", nonexistent="shift_forward").dt.tz_convert("UTC")
        else:
            he = he.dt.tz_convert("UTC")
        if not (he <= anchor[actual_mask]).all():
            raise AssertionError("kit_history_end after anchor")
    # kit_mode selection and proxy mapping.
    proxy = {
        "kit_ret_mean": pd.to_numeric(df["d_mu_ret_20d"], errors="coerce"),
        "kit_p_up": pd.to_numeric(df["d_p_up_20d"], errors="coerce"),
        "kit_realized_vol": pd.to_numeric(df["d_sigma_vol_20d"], errors="coerce"),
        "kit_ret_std": pd.to_numeric(df["d_vol20_ann"], errors="coerce"),
        "d_sigma_vol_20d": pd.to_numeric(df["d_sigma_vol_20d"], errors="coerce"),
        "d_vol20_ann": pd.to_numeric(df["d_vol20_ann"], errors="coerce"),
    }
    proxy["kit_q50"] = proxy["kit_ret_mean"]
    proxy["kit_q25"] = proxy["kit_ret_mean"] - 0.5 * proxy["d_sigma_vol_20d"]
    proxy["kit_q75"] = proxy["kit_ret_mean"] + 0.5 * proxy["d_sigma_vol_20d"]
    proxy["kit_q05"] = proxy["kit_ret_mean"] - 1.645 * proxy["d_sigma_vol_20d"]
    proxy["kit_q95"] = proxy["kit_ret_mean"] + 1.645 * proxy["d_sigma_vol_20d"]

    if kit_mode == "actual_only":
        keep = actual_mask.to_numpy()
        df = df.loc[keep].copy()
        actual_mask = actual_mask.loc[keep]
        df["kit_source"] = "actual"
    elif kit_mode == "proxy_only":
        for c in PROXY_COLS:
            df[c] = np.nan
        df["kit_source"] = "proxy"
        for c in PROXY_COLS:
            df[c] = proxy[c].to_numpy()
    elif kit_mode == "auto":
        for c in PROXY_COLS:
            df[c] = pd.to_numeric(df[c], errors="coerce").fillna(proxy[c])
        df["kit_source"] = np.where(actual_mask.to_numpy(), "actual", "proxy")
    else:
        raise ValueError(f"unknown kit_mode {kit_mode}")
    # actual_only may still have missing helper cols; leave as numeric.
    if kit_mode == "actual_only":
        for c in PROXY_COLS:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    # Derived abs-RSI features for RISK roles.
    for prefix, rsi_col in [("m30", "m30_rsi12"), ("h2", "h2_rsi12"), ("d", "d_rsi12")]:
        df[f"{prefix}_abs_rsi50"] = (pd.to_numeric(df[rsi_col], errors="coerce") - 50.0).abs()
    return df.reset_index(drop=True)


def assert_no_label_features(features: list[str]) -> None:
    bad = [f for f in features if f.startswith("label_")]
    if bad:
        raise AssertionError(f"label columns can not be features: {bad}")


if __name__ == "__main__":
    import sys
    cfg = load_config(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).with_name("config.yaml"))
    frame = load_panel(cfg)
    print(frame.shape, frame["split"].value_counts().to_dict())
    print("kit_source", frame["kit_source"].value_counts().to_dict())
    print("h2 non-null", frame["h2_ret_4"].notna().mean())
