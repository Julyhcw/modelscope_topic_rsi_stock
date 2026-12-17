"""Deterministic process verifier & look-ahead leakage auditor."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from stock_twin.pit.gateway import PointInTimeGateway


@dataclass
class VerificationResult:
    zero_leakage: bool
    valid_citations: int
    invalid_citations: int
    distinct_doc_types: int
    process_score: float
    issues: list[str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "zero_leakage": self.zero_leakage,
            "valid_citations": self.valid_citations,
            "invalid_citations": self.invalid_citations,
            "distinct_doc_types": self.distinct_doc_types,
            "process_score": round(self.process_score, 3),
            "issues": self.issues,
        }


def verify_prediction(prediction: dict[str, Any], gw: PointInTimeGateway) -> VerificationResult:
    """Audit gateway access logs + agent evidence citations deterministically."""
    issues: list[str] = []
    cutoff = gw.cutoff_ts

    # 1. Gateway-level zero-leakage check
    zero_leakage = True
    for entry in gw.access_log:
        max_ts = entry.get("max_available_at", "")
        if max_ts and max_ts > cutoff:
            zero_leakage = False
            issues.append(f"Gateway leakage in {entry['tool']}: {max_ts} > {cutoff}")

    # 2. Evidence existence & timestamp check
    valid = 0
    invalid = 0
    cited_types: set[str] = set()
    for ev in prediction.get("evidence", []):
        doc_id = ev.get("doc_id", "")
        ref = gw.returned_docs.get(doc_id)
        if ref is None:
            invalid += 1
            issues.append(f"Hallucinated doc_id: {doc_id}")
            continue
        if ref["available_at"] > cutoff:
            zero_leakage = False
            invalid += 1
            issues.append(f"Cited future doc {doc_id}: {ref['available_at']} > {cutoff}")
            continue
        valid += 1
        cited_types.add(ref.get("doc_type", "unknown"))

    if valid < 2:
        issues.append(f"Fewer than 2 valid citations ({valid})")

    # Deterministic process score in [0, 1]:
    # - 0.4 for zero leakage
    # - 0.3 for citation validity ratio (>=2 valid, 0 invalid)
    # - 0.3 for multi-source evidence diversity (>=2 distinct doc_types, e.g., price + news/fin)
    leak_pts = 0.4 if zero_leakage else 0.0
    cite_pts = 0.3 * min(valid / 2.0, 1.0) * (1.0 if invalid == 0 else max(0.0, 1.0 - invalid / max(valid + invalid, 1)))
    div_pts = 0.3 * min(len(cited_types) / 2.0, 1.0)
    score = leak_pts + cite_pts + div_pts

    return VerificationResult(
        zero_leakage=zero_leakage,
        valid_citations=valid,
        invalid_citations=invalid,
        distinct_doc_types=len(cited_types),
        process_score=score,
        issues=issues,
    )
