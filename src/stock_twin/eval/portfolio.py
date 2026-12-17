"""Cross-sectional ranking, Top-K portfolio metrics, and non-LLM quant baselines."""

from __future__ import annotations

import math
from typing import Any, Literal

import pandas as pd

from stock_twin.eval.verifier import verify_prediction
from stock_twin.pit.gateway import PointInTimeGateway


def compute_portfolio_metrics(
    records: list[dict[str, Any]],
    top_k: int = 3,
    periods_per_year: float = 25.0,
) -> dict[str, Any]:
    """Compute pooled & cross-sectional RankIC plus Top-K excess-return portfolio stats."""
    valid = [r for r in records if "prediction" in r]
    total = len(records)
    if not valid:
        return {
            "valid": 0,
            "total": total,
            "dates": 0,
            "excess_acc": 0.0,
            "mean_cs_rank_ic": 0.0,
            "pooled_rank_ic": 0.0,
            "topk_mean_ret": 0.0,
            "topk_cum_ret": 0.0,
            "topk_sharpe": 0.0,
            "topk_max_drawdown": 0.0,
            "zero_leak_rate": 0.0,
            "avg_proc_score": 0.0,
            "total_tokens": 0,
            "avg_tokens": 0.0,
        }

    df = pd.DataFrame(valid)
    excess_acc = float(df["correct"].mean())
    zero_leak = float(df["verification"].apply(lambda v: v["zero_leakage"]).mean())
    avg_proc = float(df["verification"].apply(lambda v: v["process_score"]).mean())

    pooled_rank_ic = (
        float(df["signed_score"].rank().corr(df["excess_ret"].rank(), method="pearson"))
        if df["signed_score"].nunique() > 1 and df["excess_ret"].nunique() > 1
        else 0.0
    )

    cs_ics: list[float] = []
    period_rets: list[float] = []
    for _, grp in df.groupby("as_of_date", sort=True):
        if len(grp) >= 3 and grp["signed_score"].nunique() > 1 and grp["excess_ret"].nunique() > 1:
            ic = float(grp["signed_score"].rank().corr(grp["excess_ret"].rank(), method="pearson"))
            if not math.isnan(ic):
                cs_ics.append(ic)
        top_grp = grp.sort_values("signed_score", ascending=False).head(top_k)
        period_rets.append(float(top_grp["excess_ret"].mean()))

    s_rets = pd.Series(period_rets, dtype=float)
    cum_curve = (1.0 + s_rets).cumprod()
    cum_ret = float(cum_curve.iloc[-1] - 1.0) if len(cum_curve) else 0.0
    drawdown = (cum_curve / cum_curve.cummax()) - 1.0
    max_dd = float(drawdown.min()) if len(drawdown) else 0.0
    std = float(s_rets.std(ddof=1)) if len(s_rets) > 1 else 0.0
    sharpe = (float(s_rets.mean()) / std) * math.sqrt(periods_per_year) if std > 1e-12 else 0.0

    tot_tok = sum((r.get("prompt_tokens") or 0) + (r.get("completion_tokens") or 0) for r in valid)
    return {
        "valid": len(valid),
        "total": total,
        "dates": int(df["as_of_date"].nunique()),
        "excess_acc": round(excess_acc, 4),
        "mean_cs_rank_ic": round(sum(cs_ics) / len(cs_ics), 4) if cs_ics else 0.0,
        "pooled_rank_ic": round(pooled_rank_ic, 4),
        "topk_mean_ret": round(float(s_rets.mean()), 4),
        "topk_cum_ret": round(cum_ret, 4),
        "topk_sharpe": round(sharpe, 3),
        "topk_max_drawdown": round(max_dd, 4),
        "zero_leak_rate": round(zero_leak, 4),
        "avg_proc_score": round(avg_proc, 4),
        "total_tokens": tot_tok,
        "avg_tokens": round(tot_tok / len(valid), 1),
    }


def run_quant_baseline(
    samples: list[dict[str, Any]],
    kind: Literal["momentum", "reversal"] = "momentum",
) -> list[dict[str, Any]]:
    """Non-LLM quantitative baseline evaluated behind the exact same PointInTimeGateway."""
    records: list[dict[str, Any]] = []
    for s in samples:
        sym = s["symbol"]
        gw = PointInTimeGateway(as_of_date=s["as_of_date"])
        px = gw.get_price_summary(sym)
        idx = gw.get_sector_benchmark(sym)
        past_excess = (px["ret_20d_pct"] or 0.0) - (idx["ret_20d_pct"] or 0.0)
        signal = past_excess if kind == "momentum" else -past_excess
        direction = "UP" if signal >= 0 else "DOWN"
        conf = min(0.95, max(0.51, 0.5 + abs(signal) / 40.0))
        pred = {
            "direction": direction,
            "confidence": round(conf, 3),
            "thesis": f"{kind}: past 20d excess={past_excess:+.2f}%",
            "evidence": [
                {"doc_id": px["doc_id"], "available_at": px["available_at"], "claim": f"ret_20d={px['ret_20d_pct']}%"},
                {"doc_id": idx["doc_id"], "available_at": idx["available_at"], "claim": f"idx_20d={idx['ret_20d_pct']}%"},
            ],
        }
        ver = verify_prediction(pred, gw).to_dict()
        signed = conf if direction == "UP" else -conf
        records.append({
            **s,
            "prediction": pred,
            "signed_score": signed,
            "correct": direction == s["excess_label"],
            "verification": ver,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "latency_s": 0.0,
        })
    return records
