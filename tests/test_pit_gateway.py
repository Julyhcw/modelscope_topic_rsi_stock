"""Unit tests for PointInTimeGateway and deterministic verifier."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import pandas as pd

from stock_twin.eval.verifier import verify_prediction
from stock_twin.pit.gateway import PointInTimeGateway


def _make_fixture(root: Path) -> None:
    (root / "prices").mkdir(parents=True)
    (root / "dividends").mkdir(parents=True)
    (root / "sector_index").mkdir(parents=True)
    (root / "financials").mkdir(parents=True)
    (root / "docs").mkdir(parents=True)

    pd.DataFrame(
        [
            {"date": "2026-06-01", "open": 100.0, "close": 100.0, "high": 101.0, "low": 99.0, "volume": 1000, "amount": 1e5},
            {"date": "2026-06-02", "open": 100.0, "close": 105.0, "high": 106.0, "low": 100.0, "volume": 1000, "amount": 1e5},
            {"date": "2026-06-03", "open": 105.0, "close": 120.0, "high": 121.0, "low": 105.0, "volume": 1000, "amount": 1e5},
        ]
    ).to_parquet(root / "prices" / "300750.parquet", index=False)

    pd.DataFrame(columns=["ex_date", "notice_date", "cash_per_10", "bonus_per_10", "reserve_per_10"]).to_parquet(
        root / "dividends" / "300750.parquet", index=False
    )

    pd.DataFrame(
        [
            {"date": "2026-06-01", "open": 1000.0, "high": 1010.0, "low": 990.0, "close": 1000.0},
            {"date": "2026-06-02", "open": 1000.0, "high": 1010.0, "low": 990.0, "close": 1010.0},
            {"date": "2026-06-03", "open": 1010.0, "high": 1050.0, "low": 1000.0, "close": 1050.0},
        ]
    ).to_parquet(root / "sector_index" / "801730.parquet", index=False)

    pd.DataFrame(
        [
            {
                "doc_id": "fin_old",
                "report_date": "2026-03-31",
                "report_name": "2026一季报",
                "notice_date": "2026-04-20",
                "available_at": "2026-04-20T18:00:00+08:00",
                "revenue": 1e10,
                "revenue_yoy_pct": 10.0,
                "net_profit_parent": 1e9,
                "net_profit_parent_yoy_pct": 12.0,
                "basic_eps": 1.0,
            },
            {
                "doc_id": "fin_after_close",
                "report_date": "2026-06-30",
                "report_name": "2026中报",
                "notice_date": "2026-06-02",
                "available_at": "2026-06-02T18:00:00+08:00",  # after 15:00 cutoff!
                "revenue": 2e10,
                "revenue_yoy_pct": 20.0,
                "net_profit_parent": 2e9,
                "net_profit_parent_yoy_pct": 25.0,
                "basic_eps": 2.0,
            },
        ]
    ).to_parquet(root / "financials" / "300750.parquet", index=False)

    pd.DataFrame(
        [
            {
                "doc_id": "news_before",
                "symbol": "300750",
                "doc_type": "news",
                "title": "盘中可见新闻",
                "content": "内容",
                "origin": "财联社",
                "published_at": "2026-06-02T14:30:00+08:00",
                "available_at": "2026-06-02T14:30:00+08:00",
            },
            {
                "doc_id": "news_after",
                "symbol": "300750",
                "doc_type": "news",
                "title": "盘后新闻不可见",
                "content": "内容",
                "origin": "财联社",
                "published_at": "2026-06-02T15:05:00+08:00",
                "available_at": "2026-06-02T15:05:00+08:00",
            },
        ]
    ).to_parquet(root / "docs" / "300750.parquet", index=False)


class TestPITGatewayAndVerifier(unittest.TestCase):
    def test_cutoff_blocks_after_close_and_future(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _make_fixture(root)
            gw = PointInTimeGateway(as_of_date="2026-06-02", cutoff_hhmmss="15:00:00", root=root)

            px = gw.get_price_summary("300750")
            self.assertEqual(px["last_trade_date"], "2026-06-02")
            self.assertEqual(px["close"], 105.0)  # must NOT see 2026-06-03's 120.0

            reg = gw.get_market_regime("300750")
            self.assertEqual(reg["regime"], "MEAN_REVERT_OR_CHOP")
            self.assertLessEqual(reg["available_at"], gw.cutoff_ts)

            fins = gw.get_latest_financials("300750")
            self.assertEqual([f["doc_id"] for f in fins], ["fin_old"])

            docs = gw.query_documents("300750")
            self.assertEqual([d["doc_id"] for d in docs], ["news_before"])

            # Valid prediction passes verifier cleanly
            pred_ok = {
                "direction": "UP",
                "confidence": 0.7,
                "thesis": "test",
                "evidence": [
                    {"doc_id": px["doc_id"], "available_at": px["available_at"], "claim": "price"},
                    {"doc_id": "news_before", "available_at": "2026-06-02T14:30:00+08:00", "claim": "news"},
                ],
            }
            v_ok = verify_prediction(pred_ok, gw)
            self.assertTrue(v_ok.zero_leakage)
            self.assertEqual(v_ok.valid_citations, 2)
            self.assertEqual(v_ok.invalid_citations, 0)
            self.assertAlmostEqual(v_ok.process_score, 1.0)

            # Hallucinated doc_id is caught
            pred_bad = {
                "direction": "UP",
                "confidence": 0.7,
                "thesis": "test",
                "evidence": [{"doc_id": "fake_id", "available_at": "2026-06-02T10:00:00+08:00", "claim": "fake"}],
            }
            v_bad = verify_prediction(pred_bad, gw)
            self.assertEqual(v_bad.invalid_citations, 1)
            self.assertLess(v_bad.process_score, 1.0)


if __name__ == "__main__":
    unittest.main()
