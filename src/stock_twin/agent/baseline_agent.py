"""Single-stock baseline expert agent operating strictly behind PointInTimeGateway."""

from __future__ import annotations

import json
import re
from typing import Literal

from pydantic import BaseModel, Field

from stock_twin.llm import chat
from stock_twin.pit.gateway import PointInTimeGateway
from stock_twin.universe import DEFAULT_UNIVERSE


class EvidenceItem(BaseModel):
    doc_id: str
    available_at: str
    claim: str


class PredictionOutput(BaseModel):
    direction: Literal["UP", "DOWN"]
    confidence: float = Field(ge=0.5, le=1.0)
    thesis: str
    evidence: list[EvidenceItem] = Field(min_length=1)


SYSTEM_PROMPT = """你是一名严谨的 A 股资深行业投研专家。
你将仅依据系统提供的、严格截至当前决策时点（cutoff）的历史行情、行业基准、已披露财报与新闻公告，判断标的未来 20 个交易日**相对其申万一级行业指数**的超额收益方向（跑赢为 UP，跑输为 DOWN）。

要求：
1. 严禁假设或使用任何截止时点之后的市场信息。
2. 必须在 `evidence` 中引用至少 2 条输入中真实存在的 `doc_id` 及其 `available_at`。
3. 严格只输出一个合法 JSON 对象，不要包含 markdown 代码块或其他文字，格式如下：
{
  "direction": "UP" 或 "DOWN",
  "confidence": 0.50 到 1.00 之间的小数,
  "thesis": "不超过 120 字的综合投研逻辑（结合量价、基本面与事件催化/风险）",
  "evidence": [
    {"doc_id": "...", "available_at": "...", "claim": "简述该证据如何支持你的判断"}
  ]
}"""


def _stock_name(symbol: str) -> str:
    for m in DEFAULT_UNIVERSE:
        if m.symbol == symbol:
            return m.name
    return symbol


def _extract_json(text: str) -> dict:
    m = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not m:
        raise ValueError(f"No JSON object found in reply: {text[:120]}")
    return json.loads(m.group(0))


def run_baseline_agent(symbol: str, gw: PointInTimeGateway) -> dict:
    px = gw.get_price_summary(symbol)
    idx = gw.get_sector_benchmark(symbol)
    fins = gw.get_latest_financials(symbol, limit=3)
    notices = gw.query_documents(symbol, doc_types=["notice"], lookback_days=45, limit=8)
    news = gw.query_documents(symbol, doc_types=["news"], lookback_days=21, limit=12)

    context = {
        "as_of_date": gw.as_of_date,
        "cutoff_ts": gw.cutoff_ts,
        "symbol": symbol,
        "name": _stock_name(symbol),
        "horizon_trading_days": 20,
        "price_summary": px,
        "sector_benchmark": idx,
        "latest_financials": fins,
        "recent_notices": [{"doc_id": d["doc_id"], "available_at": d["available_at"], "title": d["title"]} for d in notices],
        "recent_news": [
            {"doc_id": d["doc_id"], "available_at": d["available_at"], "title": d["title"], "summary": d["content"][:160]}
            for d in news
        ],
    }

    user_msg = (
        "请基于以下严格时点快照数据，预测未来 20 个交易日该股相对申万行业指数的超额收益方向：\n"
        + json.dumps(context, ensure_ascii=False, indent=2)
    )

    last_err: Exception | None = None
    for attempt in range(2):
        res = chat(
            [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user_msg}],
            max_tokens=3072,
            temperature=0.0 if attempt == 0 else 0.2,
        )
        try:
            parsed = PredictionOutput.model_validate(_extract_json(res.content))
            return {
                "prediction": parsed.model_dump(),
                "prompt_tokens": res.prompt_tokens,
                "completion_tokens": res.completion_tokens,
                "latency_s": round(res.latency_s, 2),
            }
        except Exception as e:
            last_err = e
    assert last_err is not None
    raise last_err
