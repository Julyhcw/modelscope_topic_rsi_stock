"""Unit tests for point-in-time news snapshot deduplication."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import pandas as pd

from stock_twin.collectors.news_snapshot import SCHEMA_COLS, _merge_and_save


class TestNewsSnapshot(unittest.TestCase):
    def test_merge_keeps_earliest_fetched_at(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "cls.parquet"
            df1 = pd.DataFrame(
                [
                    {
                        "doc_id": "abc123",
                        "source": "cls_telegraph",
                        "symbol": "ALL",
                        "title": "标题1",
                        "content": "内容1",
                        "url": "",
                        "origin": "财联社",
                        "published_at": "2026-12-16T10:00:00+08:00",
                        "fetched_at": "2026-12-16T10:05:00+08:00",
                        "available_at": "2026-12-16T10:05:00+08:00",
                    }
                ],
                columns=SCHEMA_COLS,
            )
            added1, total1 = _merge_and_save(df1, path)
            self.assertEqual((added1, total1), (1, 1))

            # Second run later in the day with duplicate + 1 new item
            df2 = pd.DataFrame(
                [
                    {
                        "doc_id": "abc123",
                        "source": "cls_telegraph",
                        "symbol": "ALL",
                        "title": "标题1",
                        "content": "内容1",
                        "url": "",
                        "origin": "财联社",
                        "published_at": "2026-12-16T10:00:00+08:00",
                        "fetched_at": "2026-12-16T18:00:00+08:00",
                        "available_at": "2026-12-16T18:00:00+08:00",
                    },
                    {
                        "doc_id": "def456",
                        "source": "cls_telegraph",
                        "symbol": "ALL",
                        "title": "标题2",
                        "content": "内容2",
                        "url": "",
                        "origin": "财联社",
                        "published_at": "2026-12-16T17:50:00+08:00",
                        "fetched_at": "2026-12-16T18:00:00+08:00",
                        "available_at": "2026-12-16T18:00:00+08:00",
                    },
                ],
                columns=SCHEMA_COLS,
            )
            added2, total2 = _merge_and_save(df2, path)
            self.assertEqual((added2, total2), (1, 2))

            saved = pd.read_parquet(path).set_index("doc_id")
            self.assertEqual(
                saved.loc["abc123", "fetched_at"],
                "2026-12-16T10:05:00+08:00",
            )


if __name__ == "__main__":
    unittest.main()
