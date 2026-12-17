"""Point-in-Time (PIT) data ingestion for A-share stocks.

Writes normalized Parquet tables under data/pit/:
  - prices/<symbol>.parquet: unadjusted daily OHLCV (Tencent)
  - dividends/<symbol>.parquet: split/dividend events with ex_date & notice_date (Sina)
  - sector_index/<sw_index>.parquet: Shenwan Level-1 daily index
  - financials/<symbol>.parquet: quarterly income statement aligned by NOTICE_DATE
  - docs/<symbol>.parquet: Fuyao historical news + notices with exact available_at

Conservative PIT alignment rules:
  - Financial reports without exact time of day are stamped at 18:00:00+08:00 on
    NOTICE_DATE so they are NEVER visible at 15:00 on the same calendar day if
    published after market close.
  - Fuyao news & notices carry exact publish timestamps (ms / s).
"""

from __future__ import annotations

import hashlib
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import akshare as ak
import pandas as pd

from stock_twin.pit.fuyao_client import FuyaoClient
from stock_twin.universe import StockMeta

TZ_CN = timezone(timedelta(hours=8))
PIT_ROOT = Path("data/pit")


def _thscode(meta: StockMeta) -> str:
    suffix = "SH" if meta.tx_symbol.startswith("sh") else "SZ"
    return f"{meta.symbol}.{suffix}"


def _ms_to_iso(ms: int | float | None) -> str:
    if ms is None:
        return ""
    return datetime.fromtimestamp(float(ms) / 1000.0, tz=TZ_CN).isoformat(timespec="seconds")


def _sec_to_iso(sec: str | float | int | None) -> str:
    if sec is None or sec == "":
        return ""
    return datetime.fromtimestamp(float(sec), tz=TZ_CN).isoformat(timespec="seconds")


def _doc_id(prefix: str, symbol: str, key: str) -> str:
    h = hashlib.sha256(f"{prefix}|{symbol}|{key}".encode("utf-8")).hexdigest()[:12]
    return f"{prefix}_{h}"


def ingest_prices(meta: StockMeta, start_date: str = "20240101", root: Path = PIT_ROOT) -> int:
    df = ak.stock_zh_a_hist_tx(symbol=meta.tx_symbol, start_date=start_date, end_date="20261231", adjust="")
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
    for col in ("open", "close", "high", "low", "volume", "amount"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.sort_values("date").drop_duplicates("date").reset_index(drop=True)
    out = root / "prices" / f"{meta.symbol}.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    return len(df)


def ingest_dividends(meta: StockMeta, root: Path = PIT_ROOT) -> int:
    df = ak.stock_history_dividend_detail(symbol=meta.symbol, indicator="分红")
    if df is None or df.empty:
        df = pd.DataFrame(columns=["公告日期", "送股", "转增", "派息", "进度", "除权除息日"])
    else:
        df = df.copy()
        df["ex_date"] = pd.to_datetime(df["除权除息日"], errors="coerce").dt.strftime("%Y-%m-%d")
        df["notice_date"] = pd.to_datetime(df["公告日期"], errors="coerce").dt.strftime("%Y-%m-%d")
        for col, target in (("派息", "cash_per_10"), ("送股", "bonus_per_10"), ("转增", "reserve_per_10")):
            df[target] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)
        df = df[df["进度"].astype(str).str.contains("实施", na=False) & df["ex_date"].notna()].copy()
        df = df[["ex_date", "notice_date", "cash_per_10", "bonus_per_10", "reserve_per_10"]].sort_values("ex_date")
    out = root / "dividends" / f"{meta.symbol}.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    return len(df)


def ingest_sector_index(sw_index: str, root: Path = PIT_ROOT) -> int:
    df = ak.index_hist_sw(symbol=sw_index, period="day")
    df = df.copy()
    df["date"] = pd.to_datetime(df["日期"]).dt.strftime("%Y-%m-%d")
    df["close"] = pd.to_numeric(df["收盘"], errors="coerce")
    df["open"] = pd.to_numeric(df["开盘"], errors="coerce")
    df["high"] = pd.to_numeric(df["最高"], errors="coerce")
    df["low"] = pd.to_numeric(df["最低"], errors="coerce")
    df = df[["date", "open", "high", "low", "close"]].sort_values("date").drop_duplicates("date").reset_index(drop=True)
    out = root / "sector_index" / f"{sw_index}.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    return len(df)


def ingest_financials(meta: StockMeta, root: Path = PIT_ROOT) -> int:
    em_sym = f"{'SH' if meta.tx_symbol.startswith('sh') else 'SZ'}{meta.symbol}"
    df = ak.stock_profit_sheet_by_report_em(symbol=em_sym)
    df = df.copy()
    df["report_date"] = pd.to_datetime(df["REPORT_DATE"], errors="coerce").dt.strftime("%Y-%m-%d")
    df["notice_date"] = pd.to_datetime(df["NOTICE_DATE"], errors="coerce").dt.strftime("%Y-%m-%d")
    df = df[df["notice_date"].notna()].copy()
    # Conservative 18:00:00+08:00 on NOTICE_DATE to prevent intraday/after-close leakage
    df["available_at"] = df["notice_date"] + "T18:00:00+08:00"
    keep = {
        "report_date": df["report_date"],
        "report_name": df["REPORT_DATE_NAME"].astype(str),
        "notice_date": df["notice_date"],
        "available_at": df["available_at"],
        "revenue": pd.to_numeric(df.get("TOTAL_OPERATE_INCOME"), errors="coerce"),
        "revenue_yoy_pct": pd.to_numeric(df.get("TOTAL_OPERATE_INCOME_YOY"), errors="coerce"),
        "net_profit_parent": pd.to_numeric(df.get("PARENT_NETPROFIT"), errors="coerce"),
        "net_profit_parent_yoy_pct": pd.to_numeric(df.get("PARENT_NETPROFIT_YOY"), errors="coerce"),
        "basic_eps": pd.to_numeric(df.get("BASIC_EPS"), errors="coerce"),
    }
    out_df = pd.DataFrame(keep)
    out_df["doc_id"] = [
        _doc_id("fin", meta.symbol, f"{r}|{n}") for r, n in zip(out_df["report_date"], out_df["notice_date"])
    ]
    out_df = out_df.sort_values("available_at").drop_duplicates("doc_id").reset_index(drop=True)
    out = root / "financials" / f"{meta.symbol}.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_parquet(out, index=False)
    return len(out_df)


def ingest_fuyao_docs(
    meta: StockMeta,
    since_date: str = "2025-10-01",
    max_news_pages: int = 40,
    max_notice_pages: int = 10,
    client: FuyaoClient | None = None,
    root: Path = PIT_ROOT,
) -> dict[str, int]:
    """Pull Fuyao historical stock news and notices back to `since_date`."""
    client = client or FuyaoClient()
    thscode = _thscode(meta)
    since_iso = f"{since_date}T00:00:00+08:00"
    rows: list[dict] = []

    # 1. News timeline-list
    offset = "first"
    news_count = 0
    for _ in range(max_news_pages):
        res = client.get("/api/news/stock/timeline-list", {"thscode": thscode, "offset": offset, "size": 100})
        data = res.get("data") or {}
        items = data.get("items") or []
        if not items:
            break
        reached_since = False
        for it in items:
            pub_iso = _ms_to_iso(it.get("publish_time_ms"))
            if not pub_iso:
                continue
            if pub_iso < since_iso:
                reached_since = True
                continue
            rows.append({
                "doc_id": _doc_id("news", meta.symbol, str(it.get("id", ""))),
                "symbol": meta.symbol,
                "doc_type": "news",
                "title": str(it.get("title", "")).strip(),
                "content": str(it.get("summary", "")).strip(),
                "origin": str(it.get("source", "")).strip(),
                "published_at": pub_iso,
                "available_at": pub_iso,
            })
            news_count += 1
        if reached_since or not data.get("has_more") or not data.get("offset"):
            break
        offset = str(data["offset"])
        time.sleep(0.15)

    # 2. Notices
    ctime = "0"
    notice_count = 0
    for _ in range(max_notice_pages):
        res = client.get(
            "/api/news/notice/list",
            {"thscode": thscode, "ctime": ctime, "limit": 100, "classify": "all"},
        )
        data = res.get("data") or {}
        items = data.get("items") or []
        if not items:
            break
        reached_since = False
        for it in items:
            pub_iso = _sec_to_iso(it.get("time"))
            if not pub_iso and it.get("date"):
                pub_iso = f"{it['date']}T18:00:00+08:00"
            if not pub_iso:
                continue
            if pub_iso < since_iso:
                reached_since = True
                continue
            rows.append({
                "doc_id": _doc_id("notice", meta.symbol, str(it.get("seq", ""))),
                "symbol": meta.symbol,
                "doc_type": "notice",
                "title": str(it.get("title", "")).strip(),
                "content": str(it.get("title", "")).strip(),
                "origin": "公告",
                "published_at": pub_iso,
                "available_at": pub_iso,
            })
            notice_count += 1
        next_ctime = data.get("next_ctime")
        if reached_since or not next_ctime:
            break
        ctime = str(next_ctime)
        time.sleep(0.15)

    cols = ["doc_id", "symbol", "doc_type", "title", "content", "origin", "published_at", "available_at"]
    df = pd.DataFrame(rows, columns=cols)
    if not df.empty:
        df = df.sort_values("available_at").drop_duplicates("doc_id").reset_index(drop=True)
    out = root / "docs" / f"{meta.symbol}.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    return {"news": news_count, "notices": notice_count, "total_saved": len(df)}


def ingest_stock(meta: StockMeta, since_date: str = "2025-10-01", root: Path = PIT_ROOT) -> dict:
    n_prices = ingest_prices(meta, root=root)
    n_div = ingest_dividends(meta, root=root)
    n_idx = ingest_sector_index(meta.sw_index, root=root)
    n_fin = ingest_financials(meta, root=root)
    docs_stats = ingest_fuyao_docs(meta, since_date=since_date, root=root)
    return {
        "symbol": meta.symbol,
        "name": meta.name,
        "prices": n_prices,
        "dividends": n_div,
        "sector_index_rows": n_idx,
        "financials": n_fin,
        **docs_stats,
    }
