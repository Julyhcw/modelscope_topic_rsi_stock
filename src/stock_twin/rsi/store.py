"""Versioned Memory & Skill repository for controlled RSI.

Every candidate update is saved as an immutable snapshot (`v0`, `v1`, ...),
linked to its `parent_version`, and recorded in `ledger.jsonl` with validation
metrics and an explicit ACCEPTED or ROLLED_BACK decision.
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

TZ_CN = timezone(timedelta(hours=8))


class MemoryRule(BaseModel):
    rule_id: str
    condition: str
    guidance: str
    regime_tag: str = "general"
    source_dates: list[str] = Field(default_factory=list)
    active: bool = True


class SkillItem(BaseModel):
    skill_id: str
    title: str
    checklist: list[str]
    active: bool = True


class RSISnapshot(BaseModel):
    version: str
    parent_version: str | None = None
    round_id: int = 0
    decision: Literal["BASE", "CANDIDATE", "ACCEPTED", "ROLLED_BACK"] = "BASE"
    memories: list[MemoryRule] = Field(default_factory=list)
    skills: list[SkillItem] = Field(default_factory=list)
    val_metrics: dict[str, Any] = Field(default_factory=dict)
    diff_summary: str = ""
    created_at: str = Field(default_factory=lambda: datetime.now(TZ_CN).isoformat(timespec="seconds"))


class RSIStore:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.snap_dir = root / "snapshots"
        self.snap_dir.mkdir(parents=True, exist_ok=True)
        self.ledger_path = root / "ledger.jsonl"

    def init_base(self) -> RSISnapshot:
        v0_path = self.snap_dir / "v0.json"
        if v0_path.exists():
            return RSISnapshot.model_validate_json(v0_path.read_text())
        snap = RSISnapshot(version="v0", decision="BASE", diff_summary="empty baseline")
        self._write_snap(snap)
        self._append_ledger(snap)
        return snap

    def _write_snap(self, snap: RSISnapshot) -> None:
        (self.snap_dir / f"{snap.version}.json").write_text(
            snap.model_dump_json(indent=2)
        )

    def _append_ledger(self, snap: RSISnapshot) -> None:
        entry = {
            "version": snap.version,
            "parent_version": snap.parent_version,
            "round_id": snap.round_id,
            "decision": snap.decision,
            "num_memories": sum(1 for m in snap.memories if m.active),
            "num_skills": sum(1 for s in snap.skills if s.active),
            "val_metrics": snap.val_metrics,
            "diff_summary": snap.diff_summary,
            "created_at": snap.created_at,
        }
        with self.ledger_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    def load(self, version: str) -> RSISnapshot:
        return RSISnapshot.model_validate_json((self.snap_dir / f"{version}.json").read_text())

    def get_active(self) -> RSISnapshot:
        """Return the latest ACCEPTED snapshot, or v0 if none accepted yet."""
        if not self.ledger_path.exists():
            return self.init_base()
        latest_accepted = "v0"
        for line in self.ledger_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("decision") == "ACCEPTED":
                latest_accepted = row["version"]
        return self.load(latest_accepted)

    def save_candidate(
        self,
        parent: RSISnapshot,
        round_id: int,
        new_memories: list[MemoryRule],
        new_skills: list[SkillItem],
        retire_rule_ids: list[str] | None = None,
        diff_summary: str = "",
        max_active_memories: int = 4,
        max_active_skills: int = 1,
    ) -> RSISnapshot:
        retire_set = set(retire_rule_ids or [])
        merged_mem = [
            m.model_copy(update={"active": False}) if m.rule_id in retire_set else m
            for m in parent.memories
        ]
        existing_mem_ids = {m.rule_id for m in merged_mem}
        for nm in new_memories:
            if nm.rule_id not in existing_mem_ids:
                merged_mem.append(nm)

        # Enforce capacity cap on active memories (retire oldest active ones first)
        active_mem_indices = [i for i, m in enumerate(merged_mem) if m.active]
        if len(active_mem_indices) > max_active_memories:
            to_retire = active_mem_indices[: len(active_mem_indices) - max_active_memories]
            for idx in to_retire:
                merged_mem[idx] = merged_mem[idx].model_copy(update={"active": False})

        merged_skills = list(parent.skills)
        existing_skill_ids = {s.skill_id for s in merged_skills}
        for ns in new_skills:
            if ns.skill_id not in existing_skill_ids:
                merged_skills.append(ns)

        # Enforce capacity cap on active skills (keep most recent)
        active_skill_indices = [i for i, s in enumerate(merged_skills) if s.active]
        if len(active_skill_indices) > max_active_skills:
            to_retire = active_skill_indices[: len(active_skill_indices) - max_active_skills]
            for idx in to_retire:
                merged_skills[idx] = merged_skills[idx].model_copy(update={"active": False})

        cand = RSISnapshot(
            version=f"v{round_id}",
            parent_version=parent.version,
            round_id=round_id,
            decision="CANDIDATE",
            memories=merged_mem,
            skills=merged_skills,
            diff_summary=diff_summary,
        )
        self._write_snap(cand)
        return cand

    def commit_decision(
        self,
        cand: RSISnapshot,
        decision: Literal["ACCEPTED", "ROLLED_BACK"],
        val_metrics: dict[str, Any],
    ) -> RSISnapshot:
        updated = cand.model_copy(update={"decision": decision, "val_metrics": val_metrics})
        self._write_snap(updated)
        self._append_ledger(updated)
        return updated
