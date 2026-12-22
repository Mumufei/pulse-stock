import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

BASE = Path("/cold_disk/gaolinfei/pulse-stock")
KIT = BASE / "third_party/KiT"
DATASET = BASE / "data/stage0_full/dataset_model/stage0_samples.csv"
OUT_DIR = BASE / "data/stage0_full/dataset_model/kit_stats"
DEFAULT_INSTRUMENTS = KIT / "data_stage0/instruments.json"
DEFAULT_EXTRA_MARKET = BASE / "data/stage0_full/kit_30m_extra"
sys.path.insert(0, str(KIT))
from kit_v1.data.calendar import load_trading_days  # noqa: E402
from kit_v1.data.normalize import load_stats  # noqa: E402
from kit_v1.infer import denormalize_paths, flow_sample, load_model_and_config, prepare_inference_window  # noqa: E402


def build_eligible(extra_market_dir=None):
    df = pd.read_csv(DATASET, usecols=["stock_code", "anchor_date", "split"], dtype={"stock_code": str})
    df["key"] = df["stock_code"].map(lambda c: c + (".SH" if c.startswith(("600", "601", "603", "688")) else ".SZ"))
    frames = {}
    for key in df["key"].unique():
        p = KIT / "data_stage0/ashare/30m" / f"{key}.parquet"
        if not p.exists() and extra_market_dir is not None:
            p = Path(extra_market_dir) / f"{key}.parquet"
        if p.exists():
            frames[key] = pd.DatetimeIndex(pd.read_parquet(p, columns=["datetime"])["datetime"])
    rows = []
    for key, g in df.groupby("key", sort=False):
        ts = frames.get(key)
        if ts is None:
            continue
        for _, row in g.iterrows():
            anchor = pd.Timestamp(row["anchor_date"]) + pd.Timedelta(hours=11, minutes=30)
            if int((ts <= anchor).sum()) >= 640 and int((ts > anchor).sum()) >= 40:
                rows.append((row["stock_code"], key, row["anchor_date"], row["split"]))
    return pd.DataFrame(rows, columns=["stock_code", "key", "anchor_date", "split"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--paths", type=int, default=8)
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--chunk", type=int, default=48)
    ap.add_argument("--out", type=Path, default=OUT_DIR)
    ap.add_argument("--stride", type=int, default=1, help="take every Nth unique anchor within each split")
    ap.add_argument("--instruments", type=Path, default=DEFAULT_INSTRUMENTS)
    ap.add_argument("--extra-market-dir", type=Path, default=DEFAULT_EXTRA_MARKET)
    ap.add_argument("--keys-file", type=Path, default=None,
                    help="optional CSV with kit_key column to restrict eligible rows")
    args = ap.parse_args()
    i, n = (int(x) for x in args.shard.split("/"))
    args.out.mkdir(parents=True, exist_ok=True)

    eligible = build_eligible(args.extra_market_dir)
    if args.keys_file is not None:
        keys = set(pd.read_csv(args.keys_file, usecols=["kit_key"], dtype=str)["kit_key"])
        eligible = eligible[eligible["key"].isin(keys)].copy()
    eligible.to_csv(args.out / "kit_eligible_rows.csv", index=False)
    anchors = []
    for _, group in eligible.groupby("split"):
        anchors.extend(sorted(group["anchor_date"].unique())[:: args.stride])
    anchors = sorted(set(anchors))
    anchors = [a for k, a in enumerate(anchors) if k % n == i]
    print(json.dumps({"shard": args.shard, "eligible_anchors": len(anchors), "cases": int((eligible["anchor_date"].isin(anchors)).sum()), "paths": args.paths, "steps": args.steps}), flush=True)

    instruments = json.loads(Path(args.instruments).read_text(encoding="utf-8"))
    stats = load_stats(KIT / "data_stage0/stats.json")
    tdays = load_trading_days(KIT / "data_stage0/trade_dates.csv")
    devices = [torch.device("cuda:0")]
    model, cfg = load_model_and_config(str(KIT / "ckpt/step_market_284M/step_market_284M.pt"), "tiny", 0)
    model.to(devices[0]).eval()
    frames = {}
    for key in eligible["key"].unique():
        p = KIT / "data_stage0/ashare/30m" / f"{key}.parquet"
        if not p.exists():
            p = args.extra_market_dir / f"{key}.parquet"
        frames[key] = pd.read_parquet(p)
    out_path = args.out / f"kit_stats_shard_{i}_of_{n}.jsonl"
    t0 = time.time()
    written = 0
    with out_path.open("w", encoding="utf-8") as f:
        for ai, anchor in enumerate(anchors):
            anchor_ts = pd.Timestamp(anchor) + pd.Timedelta(hours=11, minutes=30)
            sub = eligible[eligible["anchor_date"] == anchor]
            wins = []
            for _, row in sub.iterrows():
                try:
                    win = prepare_inference_window(
                        frames[row["key"]], "ashare", "30m", Lc=640, Lh=40, stats=stats,
                        soft_clip_c=cfg.data.soft_clip_c,
                        half_life_days=cfg.data.vol_ema_half_life_days,
                        end_ts=anchor_ts,
                        sector_id=int(instruments[row["key"]].get("sector", 0)),
                        inst_id=int(instruments[row["key"]].get("vocab_index", 0)),
                        trading_days=tdays,
                    )
                except Exception as exc:
                    print(f"skip {row['key']} {anchor}: {exc}", flush=True)
                    continue
                if pd.Timestamp(win["ctx_timestamps"][-1]).normalize() != pd.Timestamp(anchor):
                    continue
                wins.append((row, win))
            if not wins:
                continue
            x = torch.cat([w["x_ctx"] for _, w in wins], dim=0).to(devices[0])
            cond = {k: torch.cat([w["cond"][k] for _, w in wins], dim=0).to(devices[0]) for k in wins[0][1]["cond"]}
            seed = 20261221 + ai
            paths = flow_sample(
                model, x, cond, Lh=40, steps=args.steps, solver="euler", n_paths=args.paths,
                generator=torch.Generator().manual_seed(seed), device=devices[0],
                chunk_size=args.chunk, precision="bf16",
            )
            feats = denormalize_paths(paths, "ashare", "30m", stats, c=cfg.data.soft_clip_c).astype(np.float64)
            r = feats[..., 0] + feats[..., 1]                    # [B,K,Lh]
            terminal = r.sum(axis=2)                             # [B,K]
            q05, q25, q50, q75, q95 = np.quantile(terminal, [0.05, 0.25, 0.5, 0.75, 0.95], axis=1)
            rv = r.std(axis=2, ddof=1).mean(axis=1) if r.shape[2] > 1 else np.zeros(len(terminal))
            for bi, (row, _) in enumerate(wins):
                f.write(json.dumps({
                    "stock_code": str(row["stock_code"]),
                    "anchor_date": str(row["anchor_date"]),
                    "split": str(row["split"]),
                    "kit_ret_mean": float(terminal[bi].mean()),
                    "kit_ret_std": float(terminal[bi].std(ddof=1)),
                    "kit_p_up": float((terminal[bi] > 0).mean()),
                    "kit_q05": float(q05[bi]),
                    "kit_q25": float(q25[bi]),
                    "kit_q50": float(q50[bi]),
                    "kit_q75": float(q75[bi]),
                    "kit_q95": float(q95[bi]),
                    "kit_realized_vol": float(rv[bi]),
                    "kit_n_paths": args.paths,
                    "kit_steps": args.steps,
                    "kit_history_end": str(pd.Timestamp(wins[bi][1]["ctx_timestamps"][-1])),
                    "seed": seed,
                }, ensure_ascii=False) + "\n")
                written += 1
            if (ai + 1) % 2 == 0:
                f.flush()
                print(json.dumps({"anchor": str(anchor), "progress": f"{ai+1}/{len(anchors)}", "written": written, "elapsed": round(time.time()-t0, 1)}), flush=True)
    print(json.dumps({"done": True, "written": written, "elapsed": round(time.time()-t0, 1), "out": str(out_path)}), flush=True)


if __name__ == "__main__":
    main()
