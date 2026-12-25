# -*- coding: utf-8 -*-
"""Stage 5 portfolio backtest helpers.

The main portfolio is a 5-day non-overlap top-N equal-weight strategy. It
enters at the 13:30 open after the 11:30 anchor, exits at the next rebalance
open, charges commission/transfer/stamp/slippage on the correct side, skips
limit-up entries, and reports both a 300-name equal-weight buy-and-hold
benchmark and (when available) a CSI 300 price-index benchmark.

The v0 portfolio uses fixed 5-day holding; stop-loss/take-profit are ticket
fields and are not simulated in the portfolio engine (known limitation).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


def limit_pct_for(code: str, name: str = "") -> float:
    code = str(code).zfill(6)
    label = str(name or "").upper()
    if "ST" in label or "退" in label:
        if not code.startswith(("688", "689", "300", "301")):
            return 5.0
    if code.startswith(("688", "689", "300", "301")):
        return 20.0
    if code.startswith(("8", "4", "92")):
        return 30.0
    return 10.0


def limit_prices(prev_close: float, pct: float) -> tuple[float, float]:
    up = round(float(prev_close) * (1 + pct / 100.0), 2)
    dn = round(float(prev_close) * (1 - pct / 100.0), 2)
    return up, dn


def can_fill(price: float, prev_close: float, pct: float, side: str) -> bool:
    """Return False when a buy is at limit-up or a sell is at limit-down."""
    if side == "BUY":
        up, _ = limit_prices(prev_close, pct)
        return not (price >= up - 1e-6)
    if side == "SELL":
        _, dn = limit_prices(prev_close, pct)
        return not (price <= dn + 1e-6)
    raise ValueError(side)


def t_plus_one_allowed(entry_date, exit_date) -> bool:
    return pd.Timestamp(exit_date).normalize() > pd.Timestamp(entry_date).normalize()


def resolve_weight(action: str, target_weight, current_weight: float) -> float:
    """HOLD keeps the current position; SELL goes flat; BUY uses its ticket."""
    if action == "HOLD":
        return float(current_weight)
    if action == "SELL":
        return 0.0
    if action == "BUY":
        if target_weight is None or pd.isna(target_weight):
            return float(current_weight)
        return float(min(max(float(target_weight), 0.0), 1.0))
    return float(current_weight)


def trade_return_net(entry_open: float, exit_open: float, commission: float, transfer: float,
                     stamp: float, slippage: float) -> tuple[float, float]:
    """Return (gross return, net return) for a long round-trip.

    entry/exit are open prices; slippage is applied to both sides, commission
    and transfer fee to both sides, stamp duty to sell only.
    """
    entry = float(entry_open) * (1 + slippage)
    exit_ = float(exit_open) * (1 - slippage)
    if not np.isfinite(entry) or not np.isfinite(exit_) or entry <= 0:
        return float("nan"), float("nan")
    gross = exit_ / entry - 1.0
    net_factor = (1 - commission - transfer) * exit_ / entry * (1 - commission - transfer - stamp)
    return float(gross), float(net_factor - 1.0)


def load_exec_open(raw_dir: Path, stock_codes: list[str], dates: list[str]) -> pd.DataFrame:
    """13:30 open prices for 30m bars; missing values are NaN."""
    dset = set(map(str, dates))
    rows = []
    for code in stock_codes:
        raw_path = Path(raw_dir) / f"{code}_30m_full.json"
        if not raw_path.exists():
            continue
        raw = json.loads(raw_path.read_text(encoding="utf-8"))
        pts = raw.get("points", raw) if isinstance(raw, dict) else raw
        for p in pts:
            t = str(p.get("time", ""))
            if len(t) >= 16 and t[:10] in dset and t[11:16] == "13:30":
                rows.append({"stock_code": code, "anchor_date": t[:10],
                             "exec_open": float(p.get("open")) if p.get("open") is not None else np.nan})
    if not rows:
        return pd.DataFrame(columns=["stock_code", "anchor_date", "exec_open"])
    return pd.DataFrame(rows).drop_duplicates(["stock_code", "anchor_date"])


def benchmark_curve(panel: pd.DataFrame, dates: list[str]) -> pd.Series:
    """300-name equal-weight buy-and-hold (anchor-close basis)."""
    p = panel[panel["split"] == "test"].pivot_table(index="anchor_date", columns="stock_code",
                                                       values="anchor_close", aggfunc="first")
    p = p.reindex(dates).ffill()
    if p.empty or p.iloc[0].isna().all():
        return pd.Series(1.0, index=dates)
    norm = p.div(p.iloc[0], axis=1)
    return norm.mean(axis=1, skipna=True).fillna(1.0)


def run_backtest(agg: pd.DataFrame, panel: pd.DataFrame, config: dict, raw_dir: Path,
                 signal_col: str = "mu_swarm") -> tuple[dict, pd.DataFrame, pd.DataFrame, pd.Series]:
    bt = config["backtest"]
    top_n = int(bt["top_n"]); reb_days = int(bt["rebalance_days"])
    test_dates = sorted(panel.loc[panel["split"] == "test", "anchor_date"].astype(str).unique())
    # Each rebalance uses a 5-trading-day block; the final partial block ends at test end.
    rebal_dates = test_dates[::reb_days]
    exec_px = load_exec_open(Path(raw_dir), sorted(panel["stock_code"].astype(str).unique()), test_dates)
    pv = exec_px.pivot(index="anchor_date", columns="stock_code", values="exec_open")
    pv = pv.reindex(index=test_dates)
    bench = benchmark_curve(panel, test_dates)
    prev_close = panel.pivot_table(index="anchor_date", columns="stock_code", values="prev_daily_close", aggfunc="first")
    names = panel.drop_duplicates("stock_code").set_index("stock_code")["stock_name"].to_dict() if "stock_name" in panel.columns else {}
    a = agg.copy()
    a["anchor_date"] = a["anchor_date"].astype(str)
    equity = 1.0
    rows = []
    trades = []
    skipped = {"limit_up_entry": 0, "missing_entry": 0, "missing_exit": 0}
    for i, date in enumerate(rebal_dates):
        next_date = rebal_dates[i + 1] if i + 1 < len(rebal_dates) else test_dates[-1]
        # final period uses the last anchor close (11:30) rather than a next open.
        last_block = i + 1 >= len(rebal_dates)
        sig = a[a["anchor_date"] == date].copy()
        if "action" in sig:
            sig = sig[sig["action"] == "BUY"]
        if "target_weight" in sig:
            sig = sig[sig["target_weight"].notna()]
        sig = sig.sort_values(signal_col, ascending=False).head(top_n)
        period_trades = []
        if len(sig):
            weight_each = 1.0 / top_n
            period_net = 0.0; period_gross = 0.0
            for r in sig.itertuples():
                code = str(r.stock_code).zfill(6)
                entry_open = pv.loc[date, code] if date in pv.index and code in pv.columns else np.nan
                if not np.isfinite(entry_open):
                    skipped["missing_entry"] += 1
                    continue
                pc = prev_close.loc[date, code] if date in prev_close.index and code in prev_close.columns else np.nan
                pct = limit_pct_for(code, names.get(code, ""))
                if np.isfinite(pc) and not can_fill(float(entry_open), float(pc), pct, "BUY"):
                    skipped["limit_up_entry"] += 1
                    continue
                if last_block:
                    exit_open = float(panel.loc[(panel["anchor_date"] == next_date) & (panel["stock_code"] == code), "anchor_close"].mean())
                else:
                    exit_open = pv.loc[next_date, code] if next_date in pv.index and code in pv.columns else np.nan
                if not np.isfinite(exit_open):
                    skipped["missing_exit"] += 1
                    continue
                gross, net = trade_return_net(float(entry_open), float(exit_open), bt["commission"], bt["transfer_fee"], bt["stamp_duty_sell"], bt["slippage"])
                period_net += weight_each * net
                period_gross += weight_each * gross
                period_trades.append({"date": date, "exit_date": next_date, "stock_code": code, "entry_open": float(entry_open),
                                      "exit_open": float(exit_open), "gross_return": gross, "net_return": net,
                                      "weight": weight_each})
            period_return = period_net
            gross_return = period_gross
        else:
            period_return = 0.0; gross_return = 0.0
        equity *= (1 + period_return)
        rows.append({"date": next_date, "period_start": date, "equity": equity,
                     "benchmark_equity": float(bench.get(next_date, bench.iloc[-1])),
                     "n_selected": int(len(sig)), "n_filled": int(len(period_trades)),
                     "period_return": period_return, "gross_period_return": gross_return,
                     "is_final_partial": last_block})
        trades.extend(period_trades)
    eq = pd.DataFrame(rows)
    eq["drawdown"] = eq["equity"] / eq["equity"].cummax() - 1.0
    eq["benchmark_drawdown"] = eq["benchmark_equity"] / eq["benchmark_equity"].cummax() - 1.0
    # metrics
    final_eq = float(eq["equity"].iloc[-1]) if len(eq) else 1.0
    final_b = float(eq["benchmark_equity"].iloc[-1]) if len(eq) else 1.0
    n_days = max(1, len(test_dates))
    ann_ret = final_eq ** (250.0 / n_days) - 1.0 if final_eq > 0 else np.nan
    ann_vol = float(eq["period_return"].std(ddof=1) * np.sqrt(250.0 / reb_days)) if len(eq) > 1 else np.nan
    sharpe = float((eq["period_return"].mean() * 250.0 / reb_days) / (eq["period_return"].std(ddof=1) * np.sqrt(250.0 / reb_days))) if len(eq) > 1 and eq["period_return"].std(ddof=1) > 0 else np.nan
    mdd = float(eq["drawdown"].min()) if len(eq) else 0.0
    calmar = float(ann_ret / abs(mdd)) if mdd < 0 and np.isfinite(ann_ret) else np.nan
    tr = pd.DataFrame(trades)
    if len(tr):
        win_rate = float((tr["net_return"] > 0).mean())
        pf_num = tr.loc[tr["net_return"] > 0, "net_return"].sum()
        pf_den = -tr.loc[tr["net_return"] < 0, "net_return"].sum()
        profit_factor = float(pf_num / pf_den) if pf_den > 0 else np.nan
    else:
        win_rate = None; profit_factor = None
    metrics = {
        "strategy": "swarm_topN_equal_weight",
        "test_start": test_dates[0], "test_end": test_dates[-1],
        "n_test_dates": len(test_dates), "n_rebalances": len(rebal_dates), "n_trades": len(tr),
        "top_n": top_n, "rebalance_days": reb_days,
        "final_equity": round(final_eq, 6), "total_return": round(final_eq - 1.0, 6),
        "annualized_return": round(float(ann_ret), 6) if np.isfinite(ann_ret) else None,
        "annualized_volatility": round(ann_vol, 6) if np.isfinite(ann_vol) else None,
        "sharpe": round(sharpe, 4) if np.isfinite(sharpe) else None,
        "max_drawdown": round(mdd, 6), "calmar": round(calmar, 4) if np.isfinite(calmar) else None,
        "win_rate": round(win_rate, 4) if win_rate is not None else None,
        "profit_factor": round(profit_factor, 4) if profit_factor is not None else None,
        "benchmark_final_equity": round(final_b, 6),
        "benchmark_total_return": round(final_b - 1.0, 6),
        "excess_return_vs_equal_weight_300": round((final_eq - final_b), 6),
        "excess_return_vs_equal_weight_300_pct": round((final_eq - final_b) * 100.0, 4),
        "fee_drag_total": round(float((eq["gross_period_return"] - eq["period_return"]).sum()), 6),
        "skipped": skipped,
        "fee_assumptions": {"commission": bt["commission"], "transfer_fee": bt["transfer_fee"],
                            "stamp_duty_sell": bt["stamp_duty_sell"], "slippage": bt["slippage"]},
        "stop_loss_take_profit_simulated": False,
        "benchmark": "300-name equal-weight buy-and-hold (anchor-close basis); CSI300 price index not available in local cache",
        "note": "equity at rebalance-period end; final period ends at last test anchor close",
    }
    return metrics, eq, tr, bench
