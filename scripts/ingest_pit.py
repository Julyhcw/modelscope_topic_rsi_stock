"""CLI to ingest Point-in-Time data for one stock (default 300750) or all."""

from __future__ import annotations

import argparse
import json

from stock_twin.pit.ingest import ingest_stock
from stock_twin.universe import DEFAULT_UNIVERSE


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--symbol", default="300750", help="6-digit symbol or 'all'")
    p.add_argument("--since", default="2025-10-01", help="Earliest date for news/notices")
    args = p.parse_args()

    targets = DEFAULT_UNIVERSE if args.symbol == "all" else [m for m in DEFAULT_UNIVERSE if m.symbol == args.symbol]
    if not targets:
        raise SystemExit(f"Unknown symbol: {args.symbol}")

    results = [ingest_stock(m, since_date=args.since) for m in targets]
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
