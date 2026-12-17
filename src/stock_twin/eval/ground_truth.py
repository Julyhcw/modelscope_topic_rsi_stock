"""Forward excess-return ground-truth builder using look-ahead-free dividends."""

from __future__ import annotations

import pandas as pd

from stock_twin.pit.gateway import _lookup_meta, _pit_total_return
from stock_twin.pit.ingest import PIT_ROOT


def build_ground_truth(symbol: str, start_date: str, horizon: int = 20, step: int = 10) -> list[dict]:
    meta = _lookup_meta(symbol)
    prices = pd.read_parquet(PIT_ROOT / "prices" / f"{symbol}.parquet").sort_values("date").reset_index(drop=True)
    divs = pd.read_parquet(PIT_ROOT / "dividends" / f"{symbol}.parquet")
    idx = pd.read_parquet(PIT_ROOT / "sector_index" / f"{meta.sw_index}.parquet").sort_values("date").reset_index(drop=True)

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
