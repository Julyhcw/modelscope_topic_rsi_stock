"""Unit tests for cross-sectional RankIC and Top-K portfolio metrics."""

from __future__ import annotations

import unittest

from stock_twin.eval.portfolio import compute_portfolio_metrics


def _rec(date: str, sym: str, score: float, ret: float) -> dict:
    direction = "UP" if score >= 0 else "DOWN"
    actual = "UP" if ret > 0 else "DOWN"
    return {
        "as_of_date": date,
        "symbol": sym,
        "signed_score": score,
        "excess_ret": ret,
        "correct": direction == actual,
        "prediction": {"direction": direction},
        "verification": {"zero_leakage": True, "process_score": 1.0},
        "prompt_tokens": 100,
        "completion_tokens": 50,
    }


class TestPortfolioMetrics(unittest.TestCase):
    def test_perfect_cross_sectional_ranking(self) -> None:
        recs = [
            _rec("2026-08-01", "A", 0.9, 0.05),
            _rec("2026-08-01", "B", 0.6, 0.02),
            _rec("2026-08-01", "C", -0.8, -0.04),
            _rec("2026-08-15", "A", -0.7, -0.03),
            _rec("2026-08-15", "B", 0.8, 0.04),
            _rec("2026-08-15", "C", 0.5, 0.01),
        ]
        m = compute_portfolio_metrics(recs, top_k=1)
        self.assertEqual(m["dates"], 2)
        self.assertAlmostEqual(m["mean_cs_rank_ic"], 1.0)
        self.assertAlmostEqual(m["topk_mean_ret"], 0.045)
        self.assertAlmostEqual(m["topk_max_drawdown"], 0.0)
        self.assertGreater(m["topk_sharpe"], 0.0)


if __name__ == "__main__":
    unittest.main()
