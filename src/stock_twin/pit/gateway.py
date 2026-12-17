"""Point-in-Time (PIT) Information Boundary Gateway.

Every Agent data access MUST go through `PointInTimeGateway(as_of_date, cutoff_hhmmss)`.
The gateway enforces `available_at <= cutoff_ts` at the data layer, computes
look-ahead-free dividend-adjusted returns using only ex-dates <= as_of_date,
and records an immutable audit trail of every returned doc_id & timestamp.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import pandas as pd

from stock_twin.pit.ingest import PIT_ROOT
from stock_twin.universe import DEFAULT_UNIVERSE, StockMeta


def _lookup_meta(symbol: str) -> StockMeta:
    for m in DEFAULT_UNIVERSE:
        if m.symbol == symbol:
            return m
    raise KeyError(f"Unknown symbol in universe: {symbol}")


def _pit_total_return(
    prices: pd.DataFrame,
    divs: pd.DataFrame,
    as_of_date: str,
    lookback_days: int,
) -> float | None:
    """Compute look-ahead-free total return over `lookback_days` trading days.

    Uses only ex_date <= as_of_date and > start_date. For each ex-dividend date
    in (start_date, as_of_date], multiplies by standard A-share factor:
      (close_prev) / ((close_prev - cash_per_10/10) / (1 + (bonus+reserve)/10))
    """
    sub = prices[prices["date"] <= as_of_date].sort_values("date").reset_index(drop=True)
    if len(sub) <= lookback_days:
        return None
    i_end = len(sub) - 1
    i_start = i_end - lookback_days
    start_date = str(sub.loc[i_start, "date"])
    end_date = str(sub.loc[i_end, "date"])

    factor = 1.0
    if not divs.empty:
        window_divs = divs[(divs["ex_date"] > start_date) & (divs["ex_date"] <= end_date)]
        for _, d in window_divs.iterrows():
            ex_d = str(d["ex_date"])
            prev_rows = sub[sub["date"] < ex_d]
            if prev_rows.empty:
                continue
            p_prev = float(prev_rows.iloc[-1]["close"])
            if p_prev <= 0:
                continue
            cash = float(d["cash_per_10"]) / 10.0
            split = 1.0 + (float(d["bonus_per_10"]) + float(d["reserve_per_10"])) / 10.0
            ex_ref = (p_prev - cash) / split
            if ex_ref > 0:
                factor *= p_prev / ex_ref

    c_start = float(sub.loc[i_start, "close"])
    c_end = float(sub.loc[i_end, "close"])
    if c_start <= 0:
        return None
    return (c_end * factor / c_start) - 1.0


@dataclass
class PointInTimeGateway:
    as_of_date: str
    cutoff_hhmmss: str = "15:00:00"
    root: Path = PIT_ROOT
    access_log: list[dict[str, Any]] = field(default_factory=list)
    returned_docs: dict[str, dict[str, Any]] = field(default_factory=dict)

    @property
    def cutoff_ts(self) -> str:
        return f"{self.as_of_date}T{self.cutoff_hhmmss}+08:00"

    def _record(self, tool: str, args: dict[str, Any], docs: list[dict[str, Any]]) -> None:
        for d in docs:
            self.returned_docs[d["doc_id"]] = d
        self.access_log.append({
            "tool": tool,
            "args": args,
            "cutoff_ts": self.cutoff_ts,
            "returned_count": len(docs),
            "returned_doc_ids": [d["doc_id"] for d in docs],
            "max_available_at": max((d["available_at"] for d in docs), default=""),
        })

    def get_price_summary(self, symbol: str) -> dict[str, Any]:
        prices = pd.read_parquet(self.root / "prices" / f"{symbol}.parquet")
        divs = pd.read_parquet(self.root / "dividends" / f"{symbol}.parquet")

        sub = prices[prices["date"] <= self.as_of_date].sort_values("date").reset_index(drop=True)
        if sub.empty:
            raise ValueError(f"No price data <= {self.as_of_date} for {symbol}")

        last = sub.iloc[-1]
        last_date = str(last["date"])
        doc_id = f"px_{symbol}_{last_date}"
        avail = f"{last_date}T15:00:00+08:00"

        r5 = _pit_total_return(sub, divs, last_date, 5)
        r20 = _pit_total_return(sub, divs, last_date, 20)
        r60 = _pit_total_return(sub, divs, last_date, 60)
        vol20 = None
        if len(sub) >= 21:
            rets = sub["close"].pct_change().tail(20).dropna()
            vol20 = float(rets.std() * (252 ** 0.5))

        doc = {
            "doc_id": doc_id,
            "doc_type": "price_summary",
            "symbol": symbol,
            "available_at": avail,
            "last_trade_date": last_date,
            "close": round(float(last["close"]), 2),
            "ret_5d_pct": round(r5 * 100, 2) if r5 is not None else None,
            "ret_20d_pct": round(r20 * 100, 2) if r20 is not None else None,
            "ret_60d_pct": round(r60 * 100, 2) if r60 is not None else None,
            "ann_vol_20d_pct": round(vol20 * 100, 2) if vol20 is not None else None,
        }
        self._record("get_price_summary", {"symbol": symbol}, [doc])
        return doc

    def get_sector_benchmark(self, symbol: str) -> dict[str, Any]:
        meta = _lookup_meta(symbol)
        idx = pd.read_parquet(self.root / "sector_index" / f"{meta.sw_index}.parquet")
        sub = idx[idx["date"] <= self.as_of_date].sort_values("date").reset_index(drop=True)
        if sub.empty:
            raise ValueError(f"No sector index data <= {self.as_of_date} for {meta.sw_index}")

        last_date = str(sub.iloc[-1]["date"])
        empty_divs = pd.DataFrame(columns=["ex_date", "cash_per_10", "bonus_per_10", "reserve_per_10"])
        r5 = _pit_total_return(sub, empty_divs, last_date, 5)
        r20 = _pit_total_return(sub, empty_divs, last_date, 20)
        r60 = _pit_total_return(sub, empty_divs, last_date, 60)

        doc = {
            "doc_id": f"idx_{meta.sw_index}_{last_date}",
            "doc_type": "sector_index",
            "symbol": meta.sw_index,
            "sector": meta.sector,
            "available_at": f"{last_date}T15:00:00+08:00",
            "last_trade_date": last_date,
            "close": round(float(sub.iloc[-1]["close"]), 2),
            "ret_5d_pct": round(r5 * 100, 2) if r5 is not None else None,
            "ret_20d_pct": round(r20 * 100, 2) if r20 is not None else None,
            "ret_60d_pct": round(r60 * 100, 2) if r60 is not None else None,
        }
        self._record("get_sector_benchmark", {"symbol": symbol, "sw_index": meta.sw_index}, [doc])
        return doc

    def get_market_regime(self, symbol: str) -> dict[str, Any]:
        """Deterministically classify current PIT market regime using only data <= as_of_date.

        Regime tags:
          - TREND_UP: sector 20d return > +3% or (sector > 0% and 5d > 0% and 60d > 5%)
          - TREND_DOWN: sector 20d return < -3% or (sector < 0% and 5d < 0% and 60d < -5%)
          - MEAN_REVERT_OR_CHOP: otherwise (sideways / style rotation / high-low switching)
        """
        idx = self.get_sector_benchmark(symbol)
        r5 = idx.get("ret_5d_pct") or 0.0
        r20 = idx.get("ret_20d_pct") or 0.0
        r60 = idx.get("ret_60d_pct") or 0.0
        if r20 > 3.0 or (r20 > 0.0 and r5 > 0.0 and r60 > 5.0):
            regime = "TREND_UP"
        elif r20 < -3.0 or (r20 < 0.0 and r5 < 0.0 and r60 < -5.0):
            regime = "TREND_DOWN"
        else:
            regime = "MEAN_REVERT_OR_CHOP"

        doc = {
            "doc_id": f"reg_{idx['symbol']}_{idx['last_trade_date']}",
            "doc_type": "market_regime",
            "symbol": symbol,
            "sector_index": idx["symbol"],
            "available_at": idx["available_at"],
            "regime": regime,
            "sector_ret_5d_pct": r5,
            "sector_ret_20d_pct": r20,
            "sector_ret_60d_pct": r60,
        }
        self._record("get_market_regime", {"symbol": symbol}, [doc])
        return doc

    def get_latest_financials(self, symbol: str, limit: int = 4) -> list[dict[str, Any]]:
        df = pd.read_parquet(self.root / "financials" / f"{symbol}.parquet")
        sub = df[df["available_at"] <= self.cutoff_ts].sort_values("available_at", ascending=False).head(limit)
        docs = []
        for _, row in sub.iterrows():
            docs.append({
                "doc_id": str(row["doc_id"]),
                "doc_type": "financials",
                "symbol": symbol,
                "report_name": str(row["report_name"]),
                "report_date": str(row["report_date"]),
                "notice_date": str(row["notice_date"]),
                "available_at": str(row["available_at"]),
                "revenue_billion": round(float(row["revenue"]) / 1e8, 2) if pd.notna(row["revenue"]) else None,
                "revenue_yoy_pct": round(float(row["revenue_yoy_pct"]), 2) if pd.notna(row["revenue_yoy_pct"]) else None,
                "net_profit_parent_billion": (
                    round(float(row["net_profit_parent"]) / 1e8, 2) if pd.notna(row["net_profit_parent"]) else None
                ),
                "net_profit_parent_yoy_pct": (
                    round(float(row["net_profit_parent_yoy_pct"]), 2)
                    if pd.notna(row["net_profit_parent_yoy_pct"])
                    else None
                ),
                "basic_eps": round(float(row["basic_eps"]), 3) if pd.notna(row["basic_eps"]) else None,
            })
        self._record("get_latest_financials", {"symbol": symbol, "limit": limit}, docs)
        return docs

    def query_documents(
        self,
        symbol: str,
        doc_types: list[str] | None = None,
        lookback_days: int = 30,
        limit: int = 20,
    ) -> list[dict[str, Any]]:
        df = pd.read_parquet(self.root / "docs" / f"{symbol}.parquet")
        if df.empty:
            self._record("query_documents", {"symbol": symbol}, [])
            return []
        start_dt = datetime.strptime(self.as_of_date, "%Y-%m-%d") - timedelta(days=lookback_days)
        start_iso = start_dt.strftime("%Y-%m-%dT00:00:00+08:00")

        mask = (df["available_at"] <= self.cutoff_ts) & (df["available_at"] >= start_iso)
        if doc_types:
            mask &= df["doc_type"].isin(doc_types)
        sub = df[mask].sort_values("available_at", ascending=False).head(limit)

        docs = []
        for _, row in sub.iterrows():
            docs.append({
                "doc_id": str(row["doc_id"]),
                "doc_type": str(row["doc_type"]),
                "symbol": str(row["symbol"]),
                "title": str(row["title"]),
                "content": str(row["content"])[:400],
                "origin": str(row["origin"]),
                "available_at": str(row["available_at"]),
            })
        self._record(
            "query_documents",
            {"symbol": symbol, "doc_types": doc_types, "lookback_days": lookback_days, "limit": limit},
            docs,
        )
        return docs
