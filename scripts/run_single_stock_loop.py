"""End-to-end single-stock baseline loop (300750) over the safe post-cutoff window.

Evaluates biweekly (every 10 trading days) from 2026-04-01 onward where 20-day
forward ground truth is available, enforcing PointInTimeGateway at each step.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from stock_twin.agent.baseline_agent import run_baseline_agent
from stock_twin.eval.verifier import verify_prediction
from stock_twin.pit.gateway import PointInTimeGateway, _lookup_meta, _pit_total_return
from stock_twin.pit.ingest import PIT_ROOT

OUT_PATH = Path("runs/single_stock_loop/300750_baseline.json")


def _build_ground_truth(symbol: str, start_date: str, horizon: int = 20, step: int = 10) -> list[dict]:
    meta = _lookup_meta(symbol)
    prices = pd.read_parquet(PIT_ROOT / "prices" / f"{symbol}.parquet").sort_values("date").reset_index(drop=True)
    divs = pd.read_parquet(PIT_ROOT / "dividends" / f"{symbol}.parquet")
    idx = pd.read_parquet(PIT_ROOT / "sector_index" / f"{meta.sw_index}.parquet").sort_values("date").reset_index(drop=True)

    # Align on common trading dates
    common = sorted(set(prices["date"]).intersection(set(idx["date"])))
    p_sub = prices[prices["date"].isin(common)].sort_values("date").reset_index(drop=True)
    i_sub = idx[idx["date"].isin(common)].sort_values("date").reset_index(drop=True)
    empty_divs = pd.DataFrame(columns=["ex_date", "cash_per_10", "bonus_per_10", "reserve_per_10"])

    start_idx = p_sub.index[p_sub["date"] >= start_date]
    if len(start_idx) == 0:
        return []
    first_i = int(start_idx[0])

    samples: list[dict] = []
    for i in range(first_i, len(p_sub) - horizon, step):
        t0 = str(p_sub.loc[i, "date"])
        t1 = str(p_sub.loc[i + horizon, "date"])
        # Ground-truth forward 20d return evaluated as of t1
        s_ret = _pit_total_return(p_sub.iloc[: i + horizon + 1], divs, t1, horizon)
        i_ret = _pit_total_return(i_sub.iloc[: i + horizon + 1], empty_divs, t1, horizon)
        if s_ret is None or i_ret is None:
            continue
        excess = s_ret - i_ret
        samples.append({
            "as_of_date": t0,
            "target_date": t1,
            "stock_ret": round(s_ret, 4),
            "sector_ret": round(i_ret, 4),
            "excess_ret": round(excess, 4),
            "excess_label": "UP" if excess > 0 else "DOWN",
        })
    return samples


def main() -> None:
    symbol = "300750"
    samples = _build_ground_truth(symbol, start_date="2026-04-01", horizon=20, step=10)
    print(f"Running baseline end-to-end loop for {symbol}: {len(samples)} decision points...")

    results: list[dict] = []
    for s in samples:
        gw = PointInTimeGateway(as_of_date=s["as_of_date"])
        try:
            out = run_baseline_agent(symbol, gw)
            pred = out["prediction"]
            ver = verify_prediction(pred, gw).to_dict()
            signed_score = pred["confidence"] if pred["direction"] == "UP" else -pred["confidence"]
            correct = pred["direction"] == s["excess_label"]
            rec = {
                **s,
                "prediction": pred,
                "signed_score": signed_score,
                "correct": correct,
                "verification": ver,
                "prompt_tokens": out["prompt_tokens"],
                "completion_tokens": out["completion_tokens"],
                "latency_s": out["latency_s"],
            }
            print(
                f"  {s['as_of_date']} -> {s['target_date']} | pred={pred['direction']:<4}({pred['confidence']:.2f}) "
                f"actual={s['excess_label']:<4}({s['excess_ret']:+.2%}) | "
                f"leak_ok={ver['zero_leakage']} proc={ver['process_score']:.2f}"
            )
        except Exception as e:
            rec = {**s, "error": f"{type(e).__name__}: {e}"[:200]}
            print(f"  {s['as_of_date']} ERR: {rec['error']}")
        results.append(rec)

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(results, ensure_ascii=False, indent=2))

    valid = [r for r in results if "prediction" in r]
    if valid:
        acc = sum(r["correct"] for r in valid) / len(valid)
        zero_leak_rate = sum(r["verification"]["zero_leakage"] for r in valid) / len(valid)
        avg_proc = sum(r["verification"]["process_score"] for r in valid) / len(valid)
        df = pd.DataFrame(valid)
        ic = float(df["signed_score"].corr(df["excess_ret"], method="pearson")) if df["signed_score"].nunique() > 1 else 0.0
        rank_ic = (
            float(df["signed_score"].rank().corr(df["excess_ret"].rank(), method="pearson"))
            if df["signed_score"].nunique() > 1
            else 0.0
        )
        tot_tok = sum((r.get("prompt_tokens") or 0) + (r.get("completion_tokens") or 0) for r in valid)
        print("\n=== Single-Stock Baseline Summary (300750) ===")
        print(
            f"Valid={len(valid)}/{len(results)} | ExcessAcc={acc:.1%} | IC={ic:+.3f} | "
            f"RankIC={rank_ic:+.3f} | ZeroLeak={zero_leak_rate:.1%} | AvgProcScore={avg_proc:.3f} | "
            f"TotalTokens={tot_tok}"
        )
    print(f"Saved -> {OUT_PATH}")


if __name__ == "__main__":
    main()
