# -*- coding: utf-8 -*-
"""36-role swarm: role cards, votes, deterministic aggregation and signal metrics."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

ARCHETYPES = ["VALUE_EVENT", "QUANT", "EVENT", "RISK", "REVERSAL", "SENTIMENT"]
TIMESCALES = ["30M", "2H", "1D"]
RISKS = ["LOW", "HIGH"]

TIMESCALE_MAP = {
    "ret_short": {"30M": "m30_ret_5bar", "2H": "h2_ret_4", "1D": "d_ret_5d"},
    "ret_long": {"30M": "m30_ret_20bar", "2H": "h2_ret_20", "1D": "d_ret_20d"},
    "volatility": {"30M": "m30_vol_20bar", "2H": "h2_vol_20", "1D": "d_vol20_ann"},
    "ma_gap": {"30M": "m30_ma20_gap", "2H": "h2_ma20_gap", "1D": "d_ma20_gap"},
    "rsi": {"30M": "m30_rsi12", "2H": "h2_rsi12", "1D": "d_rsi12"},
    "boll": {"30M": "m30_boll_pos", "2H": "h2_boll_pos", "1D": "d_boll_pos"},
    "macd": {"30M": "m30_macd_norm", "2H": "h2_macd_norm", "1D": "d_macd_norm"},
    "volume": {"30M": "m30_volume_ratio", "2H": "h2_volume_ratio", "1D": "d_turnover_5d"},
    "abs_rsi_50": {"30M": "m30_abs_rsi50", "2H": "h2_abs_rsi50", "1D": "d_abs_rsi50"},
}

BASE_WEIGHTS = {
    "QUANT": {"kit_ret_mean": .30, "kit_p_up": .20, "kit_ret_std": -.15,
              "ret_short": .15, "ma_gap": .10, "macd": .10},
    "EVENT": {"S_ext_rule": .25, "I_ext_rule": .20, "D_ext_rule": -.15,
              "text_n_used": .15, "volume": .15, "kit_q75": .10},
    "SENTIMENT": {"S_ext_model": .30, "bull_ratio_model": .25, "text_n_model": .15,
                  "S_ext_rule": .15, "ret_short": .15},
    "REVERSAL": {"rsi": -.30, "boll": -.20, "ret_short": -.20,
                 "S_ext_rule": .15, "bull_ratio_rule": .15},
    "RISK": {"kit_realized_vol": -.35, "volatility": -.25, "d_max_dd_60d": .20,
             "abs_rsi_50": -.20},
    "VALUE_EVENT": {"rule_event_EARNINGS": .18, "rule_event_DIVIDEND_BUYBACK": .12,
                    "rule_event_SHAREHOLDER": -.12, "rule_event_FINANCING": -.08,
                    "rule_event_ORDER_CONTRACT": .08, "d_ret_60d": .12,
                    "d_vol20_ann": -.12, "ret_long": .10, "volume": .08},
}

RISK_PARAMS = {
    "LOW": {"theta_buy": .55, "theta_sell": -.55, "target_cap": .30, "stop_loss_pct": -.02},
    "HIGH": {"theta_buy": .30, "theta_sell": -.30, "target_cap": .60, "stop_loss_pct": -.04},
}


def _resolve_weights(archetype: str, timescale: str) -> dict[str, float]:
    source = BASE_WEIGHTS[archetype]
    out = {}
    for name, w in source.items():
        feat = TIMESCALE_MAP.get(name, {}).get(timescale, name)
        out[feat] = w
    return out


def build_role_cards() -> list[dict]:
    cards = []
    for archetype in ARCHETYPES:
        for ts in TIMESCALES:
            for risk in RISKS:
                w = _resolve_weights(archetype, ts)
                p = RISK_PARAMS[risk]
                cards.append({
                    "agent_id": f"SWARM_{archetype}_{ts}_{risk}",
                    "archetype": archetype,
                    "timescale": ts,
                    "risk": risk,
                    "feature_set": list(w.keys()),
                    "score_weights": w,
                    "theta_buy": p["theta_buy"],
                    "theta_sell": p["theta_sell"],
                    "target_cap": p["target_cap"],
                    "stop_loss_pct": p["stop_loss_pct"],
                    "horizon_bars": 40,
                    "description": f"{archetype} × {ts} × {risk}：按固定模板独立打分，随后交给统计层聚合。",
                })
    return cards


def needed_features(cards: list[dict] | None = None) -> list[str]:
    cards = cards or build_role_cards()
    return sorted({f for c in cards for f in c["score_weights"]})


def cross_sectional_z(panel: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    """Per anchor-date rank pct → 2*pct-1, missing→0, <20 names→0."""
    out = pd.DataFrame(index=panel.index, columns=features, dtype=float)
    dates = panel["anchor_date"].astype(str)
    for f in features:
        x = pd.to_numeric(panel[f], errors="coerce")
        pct = x.groupby(dates).rank(pct=True)
        count = x.groupby(dates).transform("count")
        z = 2.0 * pct - 1.0
        z = z.where(pct.notna() & (count >= 20), 0.0).fillna(0.0)
        out[f] = z.astype(float)
    return out


def build_votes(panel: pd.DataFrame, cards: list[dict]) -> pd.DataFrame:
    feats = needed_features(cards)
    from .data import assert_no_label_features
    assert_no_label_features(feats)
    zdf = cross_sectional_z(panel, feats)
    n = len(panel)
    frames = []
    for c in cards:
        names = list(c["score_weights"].keys())
        w = np.array([c["score_weights"][x] for x in names], dtype=float)
        z = zdf[names].to_numpy(dtype=float)
        contrib = z * w[None, :]
        s = np.clip(contrib.sum(axis=1), -1.0, 1.0)
        ab = np.abs(s)
        p = RISK_PARAMS[c["risk"]]
        action = np.where(s >= p["theta_buy"], 1, np.where(s <= p["theta_sell"], -1, 0))
        conf = np.clip(ab, 0, 1)
        target_pos = np.where(action == 1, p["target_cap"] * (0.5 + 0.5 * ab),
                              np.where(action == -1, 0.0, np.nan))
        pi = np.argmax(np.abs(contrib), axis=1)
        driver_z = z[np.arange(n), pi]
        active = np.ones(n, dtype=bool)
        if c["archetype"] == "EVENT":
            active = (pd.to_numeric(panel["text_n_used"], errors="coerce").fillna(0) > 0).to_numpy()
        elif c["archetype"] == "SENTIMENT":
            active = ((pd.to_numeric(panel["text_n_used"], errors="coerce").fillna(0) > 0) &
                      (pd.to_numeric(panel["text_n_model"], errors="coerce").fillna(0) > 0)).to_numpy()
        uses_kit = any(x.startswith("kit_") for x in names)
        fs = panel["kit_source"].to_numpy() if uses_kit else np.full(n, "none", dtype=object)
        frames.append(pd.DataFrame({
            "stock_code": panel["stock_code"].to_numpy(),
            "anchor_ts": panel["anchor_ts"].to_numpy(),
            "anchor_date": panel["anchor_date"].to_numpy(),
            "split": panel["split"].to_numpy(),
            "agent_id": c["agent_id"],
            "archetype": c["archetype"],
            "timescale": c["timescale"],
            "risk": c["risk"],
            "score": s,
            "action": action.astype("int8"),
            "confidence": conf,
            "target_pos": target_pos,
            "stop_loss_pct": np.full(n, c["stop_loss_pct"]),
            "horizon_bars": np.full(n, 40, dtype="int16"),
            "primary_driver": np.asarray(names, dtype=object)[pi],
            "driver_z": driver_z,
            "snapshot_id": (panel["stock_code"].astype(str) + "_" + panel["anchor_ts"].astype(str)).to_numpy(),
            "active": active,
            "feature_source": fs,
            "evidence_ids": [[] for _ in range(n)],
        }))
    votes = pd.concat(frames, ignore_index=True)
    return votes


def _weighted_trimmed_mean(values: np.ndarray, weights: np.ndarray, trim: float = 0.10) -> float:
    order = np.argsort(values, kind="mergesort")
    v = np.asarray(values, float)[order]
    w = np.asarray(weights, float)[order]
    n = len(v)
    k = int(math.floor(n * trim))
    if k > 0 and 2 * k < n:
        v = v[k:n - k]
        w = w[k:n - k]
    sw = w.sum()
    if sw <= 0:
        return float(v.mean()) if n else float("nan")
    return float((v * w).sum() / sw)


def _weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    if len(values) == 0:
        return float("nan")
    order = np.argsort(values)
    v = np.asarray(values, float)[order]
    w = np.asarray(weights, float)[order]
    cw = np.cumsum(w)
    if cw[-1] <= 0:
        return float(np.median(v))
    return float(v[np.searchsorted(cw, cw[-1] / 2.0)])


def aggregate_votes(votes: pd.DataFrame, panel: pd.DataFrame, role_weights: dict[str, float] | None,
                    cfg_agg: dict, seed: int = 20261225, min_active_roles: int = 5) -> pd.DataFrame:
    """Aggregate votes into one ticket per stock-anchor.

    All means/H/Polar arithmetic is deterministic; bootstrap is only for the
    BUY target-position CI and can be B=500.
    """
    # Aggregation uses active roles only.
    v = votes[votes["active"].astype(bool)].copy()
    rw = role_weights or {}
    v["role_w"] = v["agent_id"].map(rw).fillna(1.0).astype(float)
    v["wc"] = v["role_w"] * v["confidence"].astype(float)
    all_g = v.groupby("snapshot_id", sort=False)
    v["_wc_total"] = all_g["wc"].transform("sum")
    v["wc_eff"] = np.where(v["_wc_total"].to_numpy() > 0, v["wc"].to_numpy(), 1.0)
    v["_wc_eff_total"] = v.groupby("snapshot_id", sort=False)["wc_eff"].transform("sum")
    v["_w"] = v["wc_eff"] / v["_wc_eff_total"].replace(0, np.nan)
    for nm, act in (("buy", 1), ("hold", 0), ("sell", -1)):
        v[f"_w_{nm}"] = np.where(v["active"] & (v["action"] == act), v["_w"], 0.0)
    v["_active_i"] = v["active"].astype(int)
    g = v.groupby("snapshot_id", sort=False)
    a = g.agg(
        stock_code=("stock_code", "first"), anchor_ts=("anchor_ts", "first"),
        anchor_date=("anchor_date", "first"), split=("split", "first"),
        n_active=("_active_i", "sum"), n_buy=("action", lambda s: int((s == 1).sum())),
        n_hold=("action", lambda s: int((s == 0).sum())), n_sell=("action", lambda s: int((s == -1).sum())),
        p_buy=("_w_buy", "sum"), p_hold=("_w_hold", "sum"), p_sell=("_w_sell", "sum"),
    ).reset_index()
    a["n_active"] = a["n_active"].astype(int)
    a["active_rate"] = a["n_active"] / len(role_weights) if role_weights else a["n_active"] / 36.0
    pb = a["p_buy"].to_numpy(float); ph = a["p_hold"].to_numpy(float); ps = a["p_sell"].to_numpy(float)
    p = np.clip(np.vstack([pb, ph, ps]).T, 0, 1)
    a["mu_swarm"] = pb - ps
    with np.errstate(divide="ignore", invalid="ignore"):
        ent = np.where(p > 0, p * np.log(p), 0.0)
    a["h_norm"] = -ent.sum(axis=1) / math.log(3.0)
    a["polar"] = 4.0 * pb * ps
    # MAP to panel for vol_gate/baseline labels.
    vv = panel[["stock_code", "anchor_ts", "anchor_date", "split", "kit_realized_vol", "d_sigma_vol_20d", "kit_source"]].copy()
    vv["snapshot_id"] = vv["stock_code"].astype(str) + "_" + vv["anchor_ts"].astype(str)
    a = a.merge(vv.drop(columns=["split"]), on="snapshot_id", how="left", suffixes=("", "_p"))
    vol = pd.to_numeric(a["kit_realized_vol"], errors="coerce")
    dvol = pd.to_numeric(a["d_sigma_vol_20d"], errors="coerce")
    sig = vol.where(vol.notna() & (vol > 0), dvol)
    a["sigma_vol"] = sig
    a["vol_source"] = np.where(vol.notna() & (vol > 0), "kit_realized_vol", np.where(dvol.notna() & (dvol > 0), "d_sigma_vol_20d", "none"))
    train_sig = panel.loc[panel["split"] == "train", "kit_realized_vol"]
    if train_sig.dropna().empty:
        train_sig = panel.loc[panel["split"] == "train", "d_sigma_vol_20d"]
    sigma_target = float(pd.to_numeric(train_sig, errors="coerce").median())
    a["sigma_target"] = sigma_target
    ratio = (sigma_target / sig).replace([np.inf, -np.inf], np.nan)
    a["vol_ratio"] = ratio.where(sig.notna(), 1.0).fillna(1.0).clip(0, 10)
    a["alpha"] = float(cfg_agg["alpha"]); a["beta"] = float(cfg_agg["beta"])
    a["p_max"] = a["mu_swarm"].abs() * (1 - a["alpha"] * a["polar"]) * (1 - a["beta"] * a["h_norm"]) * np.minimum(1.0, a["vol_ratio"].to_numpy())
    a["p_max"] = a["p_max"].clip(lower=0.0)
    # Per-snapshot BUY target position, CI and stop median.
    idx = v.groupby("snapshot_id", sort=False).indices
    bvals = np.full(len(a), np.nan); stop = np.full(len(a), np.nan)
    pos = {sid: i for i, sid in enumerate(a["snapshot_id"].tolist())}
    vv_np = v[["active", "action", "target_pos", "stop_loss_pct", "_w"]].to_numpy()
    for sid, rows in idx.items():
        i = pos.get(sid)
        if i is None:
            continue
        rows = np.asarray(rows)
        sub = v.iloc[rows]
        buy = sub[(sub["active"]) & (sub["action"] == 1)]
        if len(buy) == 0:
            continue
        bw = buy["_w"].to_numpy(float)
        bt = buy["target_pos"].to_numpy(float)
        bvals[i] = _weighted_trimmed_mean(bt, bw)
        stop[i] = _weighted_median(buy["stop_loss_pct"].to_numpy(float), bw)
    a["target_pos_buy"] = bvals
    a["stop_loss_pct"] = stop
    a["take_profit_pct"] = float(cfg_agg.get("take_profit_pct", .06))
    a["horizon_bars"] = 40
    a["max_position"] = float(cfg_agg.get("max_position", 1.0))
    # Gate and action.
    te = float(cfg_agg["theta_entry"]); tc = float(cfg_agg["theta_conflict"]); th = float(cfg_agg["theta_entropy"])
    code = np.zeros(len(a), dtype=int); gate = np.full(len(a), "LOW_MU", dtype=object)
    ok = a["n_active"].to_numpy() >= int(min_active_roles)
    buy_ok = ok & (a["mu_swarm"].to_numpy() >= te) & (a["polar"].to_numpy() <= tc) & (a["h_norm"].to_numpy() <= th) & (a["target_pos_buy"].notna().to_numpy()) & (a["target_pos_buy"].to_numpy() > 0)
    sell_ok = ok & (a["mu_swarm"].to_numpy() <= -te)
    code[buy_ok] = 1
    code[sell_ok] = -1
    gate[:] = "LOW_MU"
    gate[~ok] = "NO_ACTIVE"
    gate[(ok) & (a["mu_swarm"].to_numpy() >= te) & (a["polar"].to_numpy() > tc)] = "HIGH_POLAR"
    gate[(ok) & (a["mu_swarm"].to_numpy() >= te) & (a["polar"].to_numpy() <= tc) & (a["h_norm"].to_numpy() > th)] = "HIGH_ENTROPY"
    gate[(ok) & (a["mu_swarm"].to_numpy() <= -te)] = "OK"
    gate[code == 1] = "OK"
    # Deterministic CIO veto for event risk on BUY.
    evt = panel[["stock_code", "anchor_ts", "rule_event_REGULATION_RISK", "rule_event_SHAREHOLDER"]].copy()
    evt["snapshot_id"] = evt["stock_code"].astype(str) + "_" + evt["anchor_ts"].astype(str)
    evt = evt.drop_duplicates("snapshot_id").set_index("snapshot_id")
    regv = a["snapshot_id"].map(evt["rule_event_REGULATION_RISK"]).fillna(0.0).to_numpy(float)
    shv = a["snapshot_id"].map(evt["rule_event_SHAREHOLDER"]).fillna(0.0).to_numpy(float)
    veto = (code == 1) & ((regv > float(cfg_agg.get("theta_regulation", .25))) | (shv > float(cfg_agg.get("theta_shareholder", .25))))
    code[veto] = 0
    gate[veto] = "RAG_VETO"
    a["action_code"] = code
    a["action"] = np.where(code == 1, "BUY", np.where(code == -1, "SELL", "HOLD"))
    a["gate_reason"] = gate
    a["target_weight"] = np.where(code == 1, np.minimum.reduce([a["target_pos_buy"].to_numpy(float), a["p_max"].to_numpy(float), np.full(len(a), a["max_position"].to_numpy(float))]), np.where(code == -1, 0.0, np.nan))
    a.loc[code == 1, "target_weight"] = np.maximum(0.0, a.loc[code == 1, "target_weight"].astype(float))
    # Bootstrap 95% CI of BUY target position (roles resampled with replacement).
    # Only final BUY tickets need a position CI; this keeps the run cheap.
    blo = np.full(len(a), np.nan); bhi = np.full(len(a), np.nan)
    rng = np.random.default_rng(seed)
    B = int(cfg_agg.get("bootstrap_B", 500))
    for i in np.flatnonzero(code == 1):
        rows = idx.get(a["snapshot_id"].iloc[i])
        if rows is None:
            continue
        buy = v.iloc[np.asarray(rows)]
        buy = buy[(buy["action"] == 1)]
        if len(buy) < 3:
            continue
        bt = buy["target_pos"].to_numpy(float); bw = buy["_w"].to_numpy(float)
        vals = []
        for _ in range(B):
            j = rng.integers(0, len(buy), len(buy))
            vals.append(_weighted_trimmed_mean(bt[j], bw[j]))
        blo[i] = np.percentile(vals, 2.5); bhi[i] = np.percentile(vals, 97.5)
    a["target_pos_ci_low"] = blo
    a["target_pos_ci_high"] = bhi
    # Top drivers: contributions of primary drivers among active votes.
    va = v[v["active"]].copy()
    va["abs_score"] = va["confidence"]
    dr = va.groupby(["snapshot_id", "primary_driver"], sort=False).agg(
        contribution=("abs_score", "sum"), signed=("score", "sum")).reset_index()
    dr["direction"] = np.where(dr["signed"] >= 0, "positive", "negative")
    dr = dr.sort_values(["snapshot_id", "contribution"], ascending=[True, False]).groupby("snapshot_id").head(3)
    td = dr.groupby("snapshot_id").apply(lambda x: json.dumps([{"feature": r.primary_driver, "contribution": round(float(r.contribution), 4), "direction": r.direction} for r in x.itertuples()], ensure_ascii=False))
    a["top_drivers"] = a["snapshot_id"].map(td).fillna("[]")
    a["role_weights_snapshot"] = a["snapshot_id"].map(lambda s: json.dumps(role_weights or {}, ensure_ascii=False, separators=(",", ":")))
    a["evidence_ids"] = "[]"
    a["snapshot_id"] = a["snapshot_id"].astype(str)
    a["vol_source"] = a["vol_source"].astype(object)
    return a


def rank_ic_series(df: pd.DataFrame, score_col: str, ret_col: str = "label_fwd_40bar_ret") -> pd.Series:
    vals = []
    for _, g in df.groupby("anchor_date", sort=True):
        if g[score_col].nunique() < 2 or g[ret_col].nunique() < 2:
            continue
        c = spearmanr(g[score_col], g[ret_col]).statistic
        if np.isfinite(c):
            vals.append(c)
    return pd.Series(vals, dtype=float)


def signal_metrics(df: pd.DataFrame, score_col: str, ret_col: str = "label_fwd_40bar_ret",
                   dir_col: str = "label_dir") -> dict:
    d = df[[score_col, ret_col, dir_col, "anchor_date"]].dropna()
    if len(d) == 0:
        return {"n": 0}
    ic = rank_ic_series(d, score_col, ret_col)
    pooled = spearmanr(d[score_col], d[ret_col]).statistic if len(d) > 2 else np.nan
    y = d[dir_col].astype(bool).to_numpy()
    score = d[score_col].to_numpy(float)
    auc = float(roc_auc_score(y, score)) if len(np.unique(y)) > 1 else None
    # For centred swarm scores, zero is the neutral direction boundary.
    dir_acc = float(((score > 0) == y).mean())
    return {
        "n": int(len(d)), "n_dates": int(d["anchor_date"].nunique()),
        "rank_ic_mean": round(float(ic.mean()), 4) if len(ic) else None,
        "rank_ic_ir": round(float(ic.mean() / ic.std(ddof=1)), 4) if len(ic) > 1 and ic.std(ddof=1) > 0 else None,
        "rank_ic_positive_ratio": round(float((ic > 0).mean()), 4) if len(ic) else None,
        "pooled_rank_ic": round(float(pooled), 4) if np.isfinite(pooled) else None,
        "auc": round(auc, 4) if auc is not None else None,
        "direction_accuracy": round(dir_acc, 4),
    }


def role_reputation(votes: pd.DataFrame, panel: pd.DataFrame, seed: int = 20261225) -> tuple[dict, dict]:
    """Role weights fitted on pre-test outcomes only.

    Uses train+valid rows except the last 5 valid trading dates. Test is never
    read for weight fitting. Returns (weights, diagnostics).
    """
    v = votes.merge(panel[["stock_code", "anchor_date", "label_fwd_40bar_ret", "split"]].drop_duplicates(),
                    on=["stock_code", "anchor_date", "split"], how="inner")
    valid_dates = sorted(panel.loc[panel["split"] == "valid", "anchor_date"].unique())
    cutoff = valid_dates[-6] if len(valid_dates) >= 6 else None  # keep dates strictly before last 5
    pre = v[(v["split"] == "train") | ((v["split"] == "valid") & (v["anchor_date"] < cutoff))].copy()
    pre = pre[pre["active"]].copy()
    strict = []
    for aid, g in pre.groupby("agent_id", sort=True):
        g = g[["score", "label_fwd_40bar_ret"]].dropna()
        if len(g) < 100:
            strict.append((aid, np.nan, 1.0)); continue
        c = spearmanr(g["score"], g["label_fwd_40bar_ret"]).statistic
        strict.append((aid, float(c) if np.isfinite(c) else np.nan, 1.0))
    s = pd.Series({a: m for a, m, _ in strict}, dtype=float)
    mu = s.mean(); sd = s.std(ddof=0)
    z = ((s - mu) / sd).clip(-2, 2) if sd and np.isfinite(sd) and sd > 0 else pd.Series(0.0, index=s.index)
    w = (1 + .25 * z).clip(.5, 1.5).fillna(1.0)
    w = w / w.mean()
    wmap = {a: float(x) for a, x in w.items()}
    diag = {"metric": {a: (None if pd.isna(m) else round(m, 4)) for a, m in s.items()},
            "weights": {a: round(x, 4) for a, x in wmap.items()},
            "valid_dates_used": [d for d in valid_dates if cutoff and d < cutoff], "cutoff": cutoff,
            "note": "reputation fitted on train + valid excluding last 5 valid dates; test unused"}
    return wmap, diag
