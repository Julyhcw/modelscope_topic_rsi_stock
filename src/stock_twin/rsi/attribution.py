"""Noise-aware error attribution and bounded patch proposal for RSI."""

from __future__ import annotations

import json
import re
from typing import Any, Literal

from pydantic import BaseModel, Field

from stock_twin.llm import chat
from stock_twin.rsi.store import MemoryRule, RSISnapshot, SkillItem

MAX_NEW_MEMORIES_PER_ROUND = 2
MAX_NEW_SKILLS_PER_ROUND = 1


class AttributionRecord(BaseModel):
    as_of_date: str
    category: Literal["REASONING_BIAS", "INFO_WEIGHTING", "REGIME_SHIFT", "MARKET_NOISE"]
    learnable: bool
    root_cause: str


class ProposalBundle(BaseModel):
    attributions: list[AttributionRecord] = Field(default_factory=list)
    new_memories: list[MemoryRule] = Field(default_factory=list)
    new_skills: list[SkillItem] = Field(default_factory=list)
    retire_rule_ids: list[str] = Field(default_factory=list)
    summary: str = ""


ATTRIBUTION_PROMPT = """你是一名严谨的金融量化研究总监，负责对股票预测 Agent 在历史窗口上的表现进行**噪声感知归因**并提出受控改进补丁。

你的任务：
1. 逐条审查预测失误案例（以及必要的成功对照案例），将每个失误严格归类为以下 4 种之一：
   - `REASONING_BIAS`: 推理偏置（例如忽视前期已大幅上涨/高估、只看利好忽略估值消化或风险、无脑看多龙头等）
   - `INFO_WEIGHTING`: 信息权重错误（过度关注短期噪音新闻、忽视关键公告或行业对比）
   - `REGIME_SHIFT`: 市场风格/周期切换未识别（例如行业整体跑输或高切低阶段未调整判断）
   - `MARKET_NOISE`: 市场随机波动或幅度极小（如超额幅度 < 2% 且无明显结构性失误）
2. **硬性规则：凡是归类为 `MARKET_NOISE` 的样本，`learnable` 必须为 `false`，且严禁为其生成任何经验记忆或技能！**
3. 仅针对可学习的错误（`learnable: true`），提出**通用、可跨周期复用且绑定适用市场风格**的改进补丁（绝不能记忆具体未来日期或特定样本答案）：
   - 最多新增 {max_mem} 条 `MemoryRule`，其中 `regime_tag` **必须**从以下四个标准标签中严格任选其一：
     - `"TREND_UP"`（板块处于强趋势上行期，切勿把震荡期防追涨规则套用到此阶段）
     - `"TREND_DOWN"`（板块处于趋势下行期）
     - `"MEAN_REVERT_OR_CHOP"`（板块处于震荡、高切低或风格轮动期）
     - `"ALL"`（仅限真正跨风格通用的基本面/证据核查规则）
   - 最多新增 {max_skill} 条 `SkillItem`（精炼的检查清单 `checklist`，不超过 4 步，避免冗长推理）。
   - 系统活跃记忆上限为 4 条；如已有过多旧规则，请在 `retire_rule_ids` 中主动退役低效或冲突的旧规则。

严格只输出一个合法 JSON 对象（不要 markdown 代码块）：
{{
  "attributions": [
    {{"as_of_date": "YYYY-MM-DD", "category": "...", "learnable": true/false, "root_cause": "不超过60字"}}
  ],
  "new_memories": [
    {{"rule_id": "mem_r{round_id}_1", "condition": "触发条件", "guidance": "具体修正规则", "regime_tag": "风格标签", "source_dates": ["YYYY-MM-DD"]}}
  ],
  "new_skills": [
    {{"skill_id": "skill_r{round_id}_1", "title": "技能名称", "checklist": ["检查步骤1", "检查步骤2"]}}
  ],
  "retire_rule_ids": [],
  "summary": "不超过80字总结本轮修改动机"
}}"""


def _extract_json(text: str) -> dict:
    m = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not m:
        raise ValueError(f"No JSON found in proposer reply: {text[:120]}")
    return json.loads(m.group(0))


def propose_rsi_update(
    round_id: int,
    parent: RSISnapshot,
    train_records: list[dict[str, Any]],
    max_cases: int = 24,
) -> ProposalBundle:
    """Analyze representative errors on historical window W and propose bounded patches."""
    errors = [r for r in train_records if "prediction" in r and not r["correct"]]
    # Keep largest directional errors + a few small-magnitude errors (to test noise filtering)
    errors_sorted = sorted(errors, key=lambda r: abs(r["excess_ret"]), reverse=True)
    if len(errors_sorted) > max_cases:
        head_n = max_cases - 6
        selected = errors_sorted[:head_n] + errors_sorted[-6:]
    else:
        selected = errors_sorted

    compact_cases = []
    for r in selected:
        p = r["prediction"]
        compact_cases.append({
            "symbol": r.get("symbol", ""),
            "name": r.get("name", ""),
            "as_of_date": r["as_of_date"],
            "pred": p["direction"],
            "conf": p["confidence"],
            "actual": r["excess_label"],
            "excess_ret_pct": round(r["excess_ret"] * 100, 2),
            "correct": r["correct"],
            "thesis": p["thesis"][:80],
        })

    existing = {
        "active_memories": [m.model_dump() for m in parent.memories if m.active],
        "active_skills": [s.model_dump() for s in parent.skills if s.active],
    }

    sys_msg = ATTRIBUTION_PROMPT.format(
        max_mem=MAX_NEW_MEMORIES_PER_ROUND,
        max_skill=MAX_NEW_SKILLS_PER_ROUND,
        round_id=round_id,
    )
    user_msg = (
        f"当前已激活的记忆与技能：\n{json.dumps(existing, ensure_ascii=False, indent=2)}\n\n"
        f"历史演化窗口预测与真实揭晓记录：\n{json.dumps(compact_cases, ensure_ascii=False, indent=2)}"
    )

    last_err: Exception | None = None
    for attempt in range(2):
        res = chat(
            [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}],
            max_tokens=16384,
            temperature=0.0 if attempt == 0 else 0.2,
        )
        try:
            bundle = ProposalBundle.model_validate(_extract_json(res.content))
            break
        except Exception as e:
            last_err = e
    else:
        assert last_err is not None
        raise last_err

    # Deterministic code-level guardrails:
    # 1. Force learnable=False for MARKET_NOISE
    cleaned_attrs = [
        a.model_copy(update={"learnable": False}) if a.category == "MARKET_NOISE" else a
        for a in bundle.attributions
    ]
    has_learnable_error = any(a.learnable for a in cleaned_attrs)

    if not has_learnable_error:
        return ProposalBundle(
            attributions=cleaned_attrs,
            new_memories=[],
            new_skills=[],
            retire_rule_ids=[],
            summary="Only market noise detected; no patch proposed.",
        )

    # 2. Enforce per-round budget caps
    return ProposalBundle(
        attributions=cleaned_attrs,
        new_memories=bundle.new_memories[:MAX_NEW_MEMORIES_PER_ROUND],
        new_skills=bundle.new_skills[:MAX_NEW_SKILLS_PER_ROUND],
        retire_rule_ids=bundle.retire_rule_ids,
        summary=bundle.summary,
    )
