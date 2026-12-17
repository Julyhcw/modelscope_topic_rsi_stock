"""Unit tests for RSI versioned store and deterministic validation gate."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from stock_twin.rsi.engine import accepts_candidate
from stock_twin.rsi.store import MemoryRule, RSIStore, SkillItem


class TestRSIStoreAndGate(unittest.TestCase):
    def test_store_accept_and_rollback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = RSIStore(Path(tmp))
            v0 = store.init_base()
            self.assertEqual(v0.version, "v0")
            self.assertEqual(store.get_active().version, "v0")

            # Round 1: accepted
            c1 = store.save_candidate(
                parent=v0,
                round_id=1,
                new_memories=[MemoryRule(rule_id="m1", condition="c1", guidance="g1")],
                new_skills=[SkillItem(skill_id="s1", title="t1", checklist=["k1"])],
                diff_summary="add m1, s1",
            )
            store.commit_decision(c1, "ACCEPTED", {"excess_acc": 0.6})
            self.assertEqual(store.get_active().version, "v1")

            # Round 2: rolled back -> get_active still returns v1
            c2 = store.save_candidate(
                parent=store.get_active(),
                round_id=2,
                new_memories=[MemoryRule(rule_id="m2", condition="c2", guidance="g2")],
                new_skills=[],
                retire_rule_ids=["m1"],
                diff_summary="bad patch",
            )
            store.commit_decision(c2, "ROLLED_BACK", {"excess_acc": 0.4})
            active = store.get_active()
            self.assertEqual(active.version, "v1")
            self.assertEqual([m.rule_id for m in active.memories if m.active], ["m1"])

    def test_validation_gate_rules(self) -> None:
        base = {"valid": 5, "total": 5, "excess_acc": 0.5, "rank_ic": 0.0, "zero_leak_rate": 1.0, "avg_tokens": 5000.0}

        ok, _ = accepts_candidate(base, {**base, "excess_acc": 0.67})
        self.assertTrue(ok)

        low_cov, _ = accepts_candidate(base, {**base, "valid": 2, "excess_acc": 1.0})
        self.assertFalse(low_cov)

        leak_bad, _ = accepts_candidate(base, {**base, "excess_acc": 0.9, "zero_leak_rate": 0.8})
        self.assertFalse(leak_bad)

        tok_bad, _ = accepts_candidate(base, {**base, "excess_acc": 0.9, "avg_tokens": 8000.0})
        self.assertFalse(tok_bad)

        no_gain, _ = accepts_candidate(base, {**base, "excess_acc": 0.5, "rank_ic": 0.01})
        self.assertFalse(no_gain)


if __name__ == "__main__":
    unittest.main()
