"""CLI entrypoint to collect today's point-in-time news snapshot."""

from __future__ import annotations

import json

from stock_twin.collectors.news_snapshot import collect_daily_snapshot


def main() -> None:
    summary = collect_daily_snapshot()
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if summary["em_errors"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
