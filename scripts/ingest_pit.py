"""CLI to ingest Point-in-Time data for one stock (default 300750) or all."""

from __future__ import annotations

import argparse
import json
import os

# Domestic market data sources (Tencent/Sina/Eastmoney/SW/Fuyao) are faster and
# more reliable over direct connections than through a local proxy.
for _k in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY", "all_proxy", "ALL_PROXY"):
    os.environ.pop(_k, None)

from stock_twin.pit.ingest import PIT_ROOT, ingest_stock
from stock_twin.universe import DEFAULT_UNIVERSE


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--symbol", default="300750", help="6-digit symbol or 'all'")
    p.add_argument("--since", default="2025-10-01", help="Earliest date for news/notices")
    p.add_argument("--skip-existing", action="store_true", help="Skip symbols whose docs parquet already exists")
    args = p.parse_args()

    targets = DEFAULT_UNIVERSE if args.symbol == "all" else [m for m in DEFAULT_UNIVERSE if m.symbol == args.symbol]
    if not targets:
        raise SystemExit(f"Unknown symbol: {args.symbol}")

    results = []
    for m in targets:
        if args.skip_existing and (PIT_ROOT / "docs" / f"{m.symbol}.parquet").exists():
            print(f"[skip] {m.symbol} {m.name} already ingested", flush=True)
            continue
        print(f"[ingest] {m.symbol} {m.name} ...", flush=True)
        res = ingest_stock(m, since_date=args.since)
        print(f"  -> {res}", flush=True)
        results.append(res)
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
