"""Feasibility probe for Hithink (Tonghuashun) Financial-API (fuyao.aicubes.cn).

Checks:
  1. Auth & basic stock prices endpoint
  2. News timeline-list historical depth (paginating up to 10 pages for 300750.SZ)
  3. Notice list historical depth & timestamp fields
  4. Income statement date fields (verify whether report_date_ms is period-end or filing date!)
  5. Market Dumps availability (presigned URL endpoint check without printing the URL)

Credentials are read from HITHINK_FINANCE_API_KEY in .env; never printed or saved.
"""

from __future__ import annotations

import json
import os
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import requests
from dotenv import load_dotenv

load_dotenv()

BASE_URL = "https://fuyao.aicubes.cn"
TZ_CN = timezone(timedelta(hours=8))
THSCODE = "300750.SZ"
OUT_PATH = Path("runs/data_probe/fuyao_results.json")


def _ms_to_iso(ms: int | float | None) -> str:
    if ms is None:
        return ""
    return datetime.fromtimestamp(float(ms) / 1000.0, tz=TZ_CN).isoformat(timespec="seconds")


_SESSION = requests.Session()
_SESSION.trust_env = False  # domestic endpoint; bypass system proxy


def _get(path: str, params: dict | None = None) -> dict:
    key = os.environ.get("HITHINK_FINANCE_API_KEY")
    if not key:
        raise RuntimeError("HITHINK_FINANCE_API_KEY is not set in .env")
    resp = _SESSION.get(
        f"{BASE_URL}{path}",
        params=params or {},
        headers={"X-api-key": key},
        timeout=20,
    )
    resp.raise_for_status()
    return resp.json()


def probe_timeline_news(max_pages: int = 10) -> dict:
    offset = "first"
    total_items = 0
    min_ms: int | None = None
    max_ms: int | None = None
    sample_titles: list[str] = []
    pages_fetched = 0
    has_more = True

    for _ in range(max_pages):
        res = _get("/api/news/stock/timeline-list", {"thscode": THSCODE, "offset": offset, "size": 100})
        if res.get("code") != 0:
            return {"ok": False, "code": res.get("code"), "message": res.get("message")}
        data = res.get("data") or {}
        items = data.get("items") or []
        pages_fetched += 1
        total_items += len(items)
        for it in items:
            ms = it.get("publish_time_ms")
            if isinstance(ms, (int, float)):
                min_ms = int(ms) if min_ms is None else min(min_ms, int(ms))
                max_ms = int(ms) if max_ms is None else max(max_ms, int(ms))
            if len(sample_titles) < 3:
                sample_titles.append(f"{_ms_to_iso(ms)} | {it.get('title', '')[:45]}")
        has_more = bool(data.get("has_more"))
        next_offset = data.get("offset")
        if not has_more or not next_offset or not items:
            break
        offset = str(next_offset)
        time.sleep(0.2)

    return {
        "ok": True,
        "pages_fetched": pages_fetched,
        "total_items": total_items,
        "has_more_after_limit": has_more,
        "min_publish_at": _ms_to_iso(min_ms),
        "max_publish_at": _ms_to_iso(max_ms),
        "sample_titles": sample_titles,
    }


def probe_notices() -> dict:
    res = _get("/api/news/notice/list", {"thscode": THSCODE, "ctime": "0", "limit": 20, "classify": "all"})
    if res.get("code") != 0:
        return {"ok": False, "code": res.get("code"), "message": res.get("message")}
    data = res.get("data") or {}
    items = data.get("items") or []
    dates = [it.get("date") for it in items if it.get("date")]
    return {
        "ok": True,
        "total_reported": data.get("total"),
        "first_page_count": len(items),
        "first_page_date_range": [min(dates), max(dates)] if dates else [],
        "first_item": {k: items[0].get(k) for k in ("seq", "title", "date", "time")} if items else {},
    }


def probe_financials() -> dict:
    res = _get("/api/a-share/financials/income-statements", {"thscode": THSCODE, "period": "quarterly"})
    if res.get("code") != 0:
        return {"ok": False, "code": res.get("code"), "message": res.get("message")}
    data = res.get("data")
    items = (data.get("item") or data.get("items")) if isinstance(data, dict) else data
    if isinstance(items, dict):
        items = [items]
    if not isinstance(items, list) or not items:
        return {"ok": True, "raw_keys": list(data.keys()) if isinstance(data, dict) else type(data).__name__}
    sample = items[0]
    date_fields = {
        k: (v, _ms_to_iso(v) if k.endswith("_ms") and isinstance(v, (int, float)) else v)
        for k, v in sample.items()
        if any(tok in k.lower() for tok in ("date", "time", "period", "notice", "publish"))
    }
    return {
        "ok": True,
        "rows": len(items),
        "all_keys_sample": list(sample.keys())[:25],
        "date_like_fields_row0": date_fields,
    }


def probe_market_dump_auth() -> dict:
    res = _get("/api/dump/market-dumps/daily-k-10d/download-url")
    if res.get("code") != 0:
        return {"ok": False, "code": res.get("code"), "message": res.get("message")}
    data = res.get("data") or {}
    # Never log or persist the presigned URL itself (short-lived auth credential)
    return {
        "ok": True,
        "has_presigned_url": bool(data.get("presigned_url")),
        "expires_at": data.get("presigned_url_expires_at"),
    }


def main() -> None:
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "thscode": THSCODE,
        "timeline_news_10pages": probe_timeline_news(max_pages=10),
        "notices_page1": probe_notices(),
        "financials_income": probe_financials(),
        "market_dump_10d_auth": probe_market_dump_auth(),
    }
    OUT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
