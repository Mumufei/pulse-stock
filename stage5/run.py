# -*- coding: utf-8 -*-
"""Stage 5 CLI: coverage, swarm, backtest, full."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from stage5.backtest import run_backtest, benchmark_curve
from stage5.data import load_config, load_panel, paths
from stage5.diagnose import diagnostic_report, diagnostic_json
from stage5.swarm import aggregate_votes, build_role_cards, build_votes, role_reputation, signal_metrics


def jd(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, (pd.Timestamp,)):
        return str(o)
    return str(o)


def save_json(obj, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=jd), encoding="utf-8")


def coverage_report(cfg: dict) -> dict:
    p = paths(cfg)
    d = pd.read_csv(p["samples"], dtype={"stock_code": str})
    d["stock_code"] = d["stock_code"].str.replace(r"\.0$", "", regex=True).str.zfill(6)
    k = pd.read_csv(p["kit"], dtype={"stock_code": str})
    k["stock_code"] = k["stock_code"].str.replace(r"\.0$", "", regex=True).str.zfill(6)
    ev = pd.read_csv(p["events"], dtype={"stock_code": str})
    ev["stock_code"] = ev["stock_code"].str.replace(r"\.0$", "", regex=True).str.zfill(6)
    both = d.merge(k[["stock_code", "anchor_date"]], on=["stock_code", "anchor_date"], how="left", indicator=True)
    kit_hit = both["_merge"].eq("both")
    raw_files = list(p["raw_market"].glob("*_30m_full.json"))
    raw_daily = list(p["raw_market"].glob("*_daily.json"))
    intel_files = list(p["intel"].glob("*.jsonl"))
    intel_count = 0
    for f in intel_files:
        with f.open("rb") as fh:
            intel_count += sum(1 for _ in fh)
    h2_cache = p["out"] / "cache" / "h2_features.parquet"
    h2_cov = None
    if h2_cache.exists():
        h = pd.read_parquet(h2_cache)
        h2_cov = float(h["h2_ret_4"].notna().mean()) if "h2_ret_4" in h else None
    out = {
        "samples": {"rows": int(len(d)), "cols": int(len(d.columns)), "stocks": int(d["stock_code"].nunique()),
                    "anchor_dates": int(d["anchor_date"].nunique()),
                    "split": {s: {"rows": int(len(g)), "dates": int(g["anchor_date"].nunique()),
                                  "stocks": int(g["stock_code"].nunique())} for s, g in d.groupby("split")}},
        "kit": {"rows": int(len(k)), "stocks": int(k["stock_code"].nunique()), "dates": int(k["anchor_date"].nunique()),
                "overlap_rows": int(kit_hit.sum()), "overlap_dates": int(d.loc[kit_hit, "anchor_date"].nunique()),
                "full_rows": int(len(d)), "full_dates": int(d["anchor_date"].nunique()),
                "note": "actual Kit K16 = 33 anchors / 9,252 rows; remaining dates use explicit proxy in auto mode"},
        "events": {"rows": int(len(ev)), "stocks": int(ev["stock_code"].nunique()), "dates": int(ev["anchor_date"].nunique())},
        "text": {"anchors_with_rule_text": int((d["text_n_used"].fillna(0) > 0).mean().round(4) * len(d)),
                 "rule_cover_rate": float((d["text_n_used"].fillna(0) > 0).mean()),
                 "anchors_with_model_text": int((d["text_n_model"].fillna(0) > 0).sum()),
                 "model_cover_rate": float((d["text_n_model"].fillna(0) > 0).mean())},
        "raw_market": {"30m_files": len(raw_files), "daily_files": len(raw_daily), "h2_cover_rate": h2_cov},
        "intel": {"files": len(intel_files), "records": intel_count},
        "labels": {"label_dir_mean": float(d["label_dir"].mean()), "label_fwd_mean": float(d["label_fwd_40bar_ret"].mean()),
                   "label_fwd_std": float(d["label_fwd_40bar_ret"].std())},
        "benchmark": {"csi300_price_index_cached": False, "equal_weight_300_buy_hold": "available from anchor_close in stage0_samples"},
        "time_checks": "text window end=anchor; window start=anchor-48h; daily_as_of<anchor_date; kit_history_end<=anchor when actual",
    }
    return out


def evaluate_agg(agg: pd.DataFrame, panel: pd.DataFrame) -> dict:
    lab = panel[["stock_code", "anchor_date", "label_fwd_40bar_ret", "label_dir"]].drop_duplicates()
    a = agg.merge(lab, on=["stock_code", "anchor_date"], how="left")
    out = {}
    for s in ("train", "valid", "test"):
        out[s] = signal_metrics(a[a["split"] == s], "mu_swarm")
    return out


def ablation(votes: pd.DataFrame, panel: pd.DataFrame, agg: pd.DataFrame, cfg: dict) -> dict:
    lab = panel[["stock_code", "anchor_date", "label_fwd_40bar_ret", "label_dir", "kit_source", "split"]].drop_duplicates()
    v = votes.drop(columns=["split"]).merge(lab, on=["stock_code", "anchor_date"], how="left")
    out = {}
    # single role selection by valid RankIC
    rows = []
    for aid, g in v.groupby("agent_id", sort=True):
        gv = g[(g["split"] == "valid") & g["active"]]
        if len(gv) < 100:
            continue
        m = signal_metrics(gv, "score")
        rows.append((aid, m.get("rank_ic_mean") if m else None))
    rows = [r for r in rows if r[1] is not None]
    rows.sort(key=lambda x: x[1], reverse=True)
    if rows:
        best = rows[0][0]
        gb = v[v["agent_id"] == best]
        out["best_single_role_valid"] = {"agent_id": best,
                                         "valid": signal_metrics(gb[gb["split"] == "valid"], "score"),
                                         "test": signal_metrics(gb[gb["split"] == "test"], "score")}
    # timescale subset mean score (all active roles of that timescale)
    for ts in ("30M", "2H", "1D"):
        sub = v[(v["timescale"] == ts) & v["active"]]
        if sub.empty:
            continue
        s = sub.groupby(["stock_code", "anchor_date"])["score"].mean().reset_index()
        s = s.merge(lab, on=["stock_code", "anchor_date"], how="left")
        out[f"timescale_{ts}"] = {"test": signal_metrics(s[s["split"] == "test"], "score")}
    # Kit actual vs proxy subsets of the auto aggregate
    a = agg.merge(lab[["stock_code", "anchor_date", "label_fwd_40bar_ret", "label_dir"]],
                  on=["stock_code", "anchor_date"], how="left")
    if "kit_source" not in a.columns:
        a = a.merge(lab[["stock_code", "anchor_date", "kit_source"]],
                    on=["stock_code", "anchor_date"], how="left")
    for src in ("actual", "proxy"):
        ss = a[(a["split"] == "test") & (a["kit_source"] == src)]
        out[f"kit_subset_{src}_test"] = signal_metrics(ss, "mu_swarm") if len(ss) else {"n": 0}
    out["action_counts"] = agg["action"].value_counts().to_dict()
    out["gate_reason_counts"] = agg["gate_reason"].value_counts().to_dict()
    out["note"] = "ablations are signal-level; portfolio backtest is reported separately"
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(Path(__file__).with_name("config.yaml")))
    ap.add_argument("--mode", choices=["coverage", "swarm", "backtest", "post", "full"], default="full")
    args = ap.parse_args()
    cfg = load_config(args.config)
    p = paths(cfg)
    p["out"].mkdir(parents=True, exist_ok=True)
    if args.mode == "coverage":
        save_json(coverage_report(cfg), p["out"] / "coverage_report.json")
        print(json.dumps(coverage_report(cfg), ensure_ascii=False, indent=2)); return
    panel = load_panel(cfg)
    cards = build_role_cards()
    save_json(cards, p["out"] / "role_cards.json")
    if args.mode in ("backtest", "post"):
        agg = pd.read_parquet(p["out"] / "aggregate.parquet")
    else:
        votes = build_votes(panel, cards)
        votes.to_parquet(p["out"] / "votes.parquet", index=False)
        agg = aggregate_votes(votes, panel, None, cfg["aggregation"], seed=cfg["random_seed"])
        rep, diag = role_reputation(votes, panel, seed=cfg["random_seed"])
        save_json({"weights": rep, "diagnostics": diag}, p["out"] / "reputation.json")
        save_json(evaluate_agg(agg, panel), p["out"] / "signal_metrics_equal.json")
        agg_rep = aggregate_votes(votes, panel, rep, cfg["aggregation"], seed=cfg["random_seed"])
        save_json(evaluate_agg(agg_rep, panel), p["out"] / "signal_metrics_reputation.json")
        # choose main by valid RankIC (valid only; test never used for selection)
        em = evaluate_agg(agg, panel)["valid"].get("rank_ic_mean", -9)
        rm = evaluate_agg(agg_rep, panel)["valid"].get("rank_ic_mean", -9)
        chosen = agg_rep if rm > em else agg
        chosen_name = "reputation" if rm > em else "equal"
        print(f"choose main swarm: {chosen_name} valid_equal={em} valid_rep={rm}", flush=True)
        chosen.to_parquet(p["out"] / "aggregate.parquet", index=False)
        agg_rep.to_parquet(p["out"] / "aggregate_reputation.parquet", index=False)
        agg.to_parquet(p["out"] / "aggregate_equal.parquet", index=False)
        save_json(ablation(votes, panel, chosen, cfg), p["out"] / "ablation.json")
        save_json({"chosen": chosen_name}, p["out"] / "main_choice.json")
        del votes, agg_rep
    if args.mode == "post":
        votes = pd.read_parquet(p["out"] / "votes.parquet")
        save_json(ablation(votes, panel, agg, cfg), p["out"] / "ablation.json")
    if args.mode in ("backtest", "post", "full"):
        m, eq, tr, bench = run_backtest(agg, panel, cfg, p["raw_market"])
        eq.to_csv(p["out"] / "backtest_equity.csv", index=False)
        tr.to_csv(p["out"] / "trades.csv", index=False)
        save_json(m, p["out"] / "metrics.json")
        # a 600519 example ticket
        t = agg[(agg["stock_code"] == "600519")].sort_values("anchor_date")
        if len(t):
            ex = t.iloc[-1].to_dict()
            save_json(ex, p["out"] / "example_ticket_600519.json")
            (p["out"] / "diagnostic_report_600519.md").write_text(diagnostic_report(ex), encoding="utf-8")
            save_json(diagnostic_json(ex), p["out"] / "diagnostic_report_600519.json")
        print(json.dumps(m, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
