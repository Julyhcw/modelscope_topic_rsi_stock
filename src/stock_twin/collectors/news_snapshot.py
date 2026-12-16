"""Point-in-time news snapshot collector for forward evaluation.

Captures CLS global telegraph and Eastmoney per-stock news with exact
`fetched_at` timestamps (+08:00). Daily parquet files deduplicate by `doc_id`
and keep the *earliest* `fetched_at` so repeated runs on the same day never
overwrite when a document first entered the system.
"""

from __future__ import annotations

import hashlib
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import akshare as ak
import pandas as pd

from stock_twin.universe import DEFAULT_UNIVERSE, StockMeta

TZ_CN = timezone(timedelta(hours=8))
SNAPSHOT_ROOT = Path("data/snapshots/news")

SCHEMA_COLS = [
    "doc_id",
    "source",
    "symbol",
    "title",
    "content",
    "url",
    "origin",
    "published_at",
    "fetched_at",
    "available_at",
]


def _make_doc_id(source: str, symbol: str, title: str, published_at: str) -> str:
    raw = f"{source}|{symbol}|{title.strip()}|{published_at.strip()}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def _now_iso() -> str:
    return datetime.now(TZ_CN).isoformat(timespec="seconds")


def _to_cn_iso(val: object) -> str:
    ts = pd.to_datetime(val, errors="coerce")
    if pd.isna(ts):
        return ""
    if ts.tzinfo is None:
        ts = ts.tz_localize(TZ_CN)
    else:
        ts = ts.tz_convert(TZ_CN)
    return ts.isoformat(timespec="seconds")


def fetch_cls_telegraph(fetched_at: str | None = None) -> pd.DataFrame:
    fetched_at = fetched_at or _now_iso()
    df = ak.stock_news_global_cls(symbol="全部")
    if df is None or df.empty:
        return pd.DataFrame(columns=SCHEMA_COLS)

    rows = []
    for _, row in df.iterrows():
        title = str(row.get("标题", "")).strip()
        content = str(row.get("内容", "")).strip()
        pub_dt = f"{row.get('发布日期', '')} {row.get('发布时间', '')}".strip()
        published_at = _to_cn_iso(pub_dt)
        available_at = max(published_at, fetched_at) if published_at else fetched_at
        rows.append({
            "doc_id": _make_doc_id("cls_telegraph", "ALL", title, published_at),
            "source": "cls_telegraph",
            "symbol": "ALL",
            "title": title,
            "content": content,
            "url": "",
            "origin": "财联社",
            "published_at": published_at,
            "fetched_at": fetched_at,
            "available_at": available_at,
        })
    return pd.DataFrame(rows, columns=SCHEMA_COLS)


def fetch_stock_news_em(
    universe: tuple[StockMeta, ...] = DEFAULT_UNIVERSE,
    sleep_s: float = 0.6,
) -> tuple[pd.DataFrame, list[str]]:
    """Fetch recent per-stock news from Eastmoney with gentle rate limiting."""
    rows: list[dict] = []
    errors: list[str] = []
    for i, meta in enumerate(universe):
        if i > 0 and sleep_s > 0:
            time.sleep(sleep_s)
        fetched_at = _now_iso()
        try:
            df = ak.stock_news_em(symbol=meta.symbol)
        except Exception as e:
            errors.append(f"{meta.symbol}({meta.name}): {type(e).__name__}: {e}")
            continue
        if df is None or df.empty:
            continue
        for _, row in df.iterrows():
            title = str(row.get("新闻标题", "")).strip()
            content = str(row.get("新闻内容", "")).strip()
            url = str(row.get("新闻链接", "")).strip()
            origin = str(row.get("文章来源", "")).strip()
            published_at = _to_cn_iso(row.get("发布时间", ""))
            available_at = max(published_at, fetched_at) if published_at else fetched_at
            rows.append({
                "doc_id": _make_doc_id("eastmoney_stock", meta.symbol, title, published_at),
                "source": "eastmoney_stock",
                "symbol": meta.symbol,
                "title": title,
                "content": content,
                "url": url,
                "origin": origin,
                "published_at": published_at,
                "fetched_at": fetched_at,
                "available_at": available_at,
            })
    return pd.DataFrame(rows, columns=SCHEMA_COLS), errors


def _merge_and_save(df_new: pd.DataFrame, path: Path) -> tuple[int, int]:
    """Merge new rows into daily parquet, keeping earliest fetched_at per doc_id."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        df_old = pd.read_parquet(path)
        combined = pd.concat([df_old, df_new], ignore_index=True)
    else:
        df_old = pd.DataFrame(columns=SCHEMA_COLS)
        combined = df_new.copy()

    if combined.empty:
        combined.to_parquet(path, index=False)
        return 0, 0

    combined = combined.sort_values("fetched_at", ascending=True)
    combined = combined.drop_duplicates(subset=["doc_id"], keep="first").reset_index(drop=True)
    combined.to_parquet(path, index=False)
    added = len(combined) - len(df_old)
    return max(added, 0), len(combined)


def collect_daily_snapshot(
    root: Path = SNAPSHOT_ROOT,
    universe: tuple[StockMeta, ...] = DEFAULT_UNIVERSE,
) -> dict:
    today = datetime.now(TZ_CN).strftime("%Y-%m-%d")
    day_dir = root / today

    cls_df = fetch_cls_telegraph()
    cls_added, cls_total = _merge_and_save(cls_df, day_dir / "cls_telegraph.parquet")

    em_df, em_errors = fetch_stock_news_em(universe=universe)
    em_added, em_total = _merge_and_save(em_df, day_dir / "eastmoney_stock.parquet")

    return {
        "date": today,
        "cls_fetched": len(cls_df),
        "cls_added": cls_added,
        "cls_total": cls_total,
        "em_fetched": len(em_df),
        "em_added": em_added,
        "em_total": em_total,
        "em_errors": em_errors,
        "output_dir": str(day_dir),
    }
