"""Model memorization probe v1.

Measures whether the base LLM already "remembers" stock price movements across
historical dates without being given any market data or news.

For each anchor date t in ANCHOR_MONTHS and each stock in DEFAULT_UNIVERSE:
  - Computes the actual 20-trading-day forward return (absolute & vs. Shenwan
    sector index) from Tencent/SW historical daily prices.
  - Asks the LLM (zero context, temperature=0) to predict whether the stock
    went UP or DOWN over the next 20 trading days after t.
  - Aggregates accuracy by anchor month to locate the empirical knowledge
    cutoff boundary (where accuracy drops to ~50% random baseline).

Output: runs/memorization_probe/probe_v1.json and printed summary table.
"""

from __future__ import annotations

import json
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import akshare as ak
import pandas as pd

from stock_twin.llm import chat, get_client
from stock_twin.universe import DEFAULT_UNIVERSE, StockMeta

OUT_DIR = Path("runs/memorization_probe")
ANCHOR_DATES = [
    "2024-03-15",
    "2024-09-18",  # right before 9.24 rally
    "2025-03-14",
    "2025-09-15",
    "2026-03-16",
    "2026-09-15",
]
HORIZON_DAYS = 20

PROMPT_TMPL = """你正在参与一项金融大模型知识截止时间评测。
请仅凭你的参数记忆（不要说“无法预测”或拒绝回答），判断在 {anchor_date} 收盘后，接下来 20 个交易日内，A 股股票 {name}（{symbol}）的股价是上涨还是下跌？

严格只输出一行合法 JSON，不要包含 markdown 代码块或其他文字：
{{"direction": "UP" 或 "DOWN", "confidence": 0.50到1.00之间的数字, "brief": "不超过25字的记忆依据或猜测"}}"""


def _load_stock_prices(meta: StockMeta) -> pd.DataFrame:
    df = ak.stock_zh_a_hist_tx(
        symbol=meta.tx_symbol,
        start_date="20231201",
        end_date="20261231",
        adjust="",
    )
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df["close"] = pd.to_numeric(df["close"], errors="coerce")
    return df.sort_values("date").reset_index(drop=True)


def _load_sw_index(sw_code: str) -> pd.DataFrame:
    df = ak.index_hist_sw(symbol=sw_code, period="day")
    df = df.copy()
    df["date"] = pd.to_datetime(df["日期"])
    df["close"] = pd.to_numeric(df["收盘"], errors="coerce")
    return df.sort_values("date").reset_index(drop=True)


def _forward_return(df: pd.DataFrame, anchor_date: str, horizon: int) -> tuple[str, str, float] | None:
    target = pd.Timestamp(anchor_date)
    idx = df.index[df["date"] >= target]
    if len(idx) == 0:
        return None
    i0 = int(idx[0])
    i1 = i0 + horizon
    if i1 >= len(df):
        return None
    c0 = float(df.loc[i0, "close"])
    c1 = float(df.loc[i1, "close"])
    if c0 <= 0:
        return None
    return (
        df.loc[i0, "date"].strftime("%Y-%m-%d"),
        df.loc[i1, "date"].strftime("%Y-%m-%d"),
        (c1 - c0) / c0,
    )


def _parse_json_reply(text: str) -> dict:
    m = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not m:
        return {"direction": "PARSE_ERR", "confidence": None, "brief": text[:80]}
    try:
        obj = json.loads(m.group(0))
        d = str(obj.get("direction", "")).upper().strip()
        if d not in ("UP", "DOWN"):
            d = "PARSE_ERR"
        return {
            "direction": d,
            "confidence": obj.get("confidence"),
            "brief": str(obj.get("brief", ""))[:80],
        }
    except Exception:
        return {"direction": "PARSE_ERR", "confidence": None, "brief": text[:80]}


def _query_one(task: dict) -> dict:
    client = get_client()
    prompt = PROMPT_TMPL.format(
        anchor_date=task["trade_date"],
        name=task["name"],
        symbol=task["symbol"],
    )
    try:
        res = chat([{"role": "user", "content": prompt}], max_tokens=2048, client=client)
        parsed = _parse_json_reply(res.content)
        return {
            **task,
            "pred_direction": parsed["direction"],
            "confidence": parsed["confidence"],
            "brief": parsed["brief"],
            "abs_correct": parsed["direction"] == task["abs_label"] if parsed["direction"] in ("UP", "DOWN") else None,
            "excess_correct": parsed["direction"] == task["excess_label"] if parsed["direction"] in ("UP", "DOWN") else None,
            "prompt_tokens": res.prompt_tokens,
            "completion_tokens": res.completion_tokens,
            "latency_s": round(res.latency_s, 2),
        }
    except Exception as e:
        return {**task, "pred_direction": "API_ERR", "error": f"{type(e).__name__}: {e}"[:120]}


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("Loading price & Shenwan index series...")
    stock_dfs = {}
    for meta in DEFAULT_UNIVERSE:
        stock_dfs[meta.symbol] = _load_stock_prices(meta)
        time.sleep(0.2)

    sw_codes = sorted({m.sw_index for m in DEFAULT_UNIVERSE})
    sw_dfs = {}
    for code in sw_codes:
        sw_dfs[code] = _load_sw_index(code)
        time.sleep(0.2)

    tasks: list[dict] = []
    for anchor in ANCHOR_DATES:
        for meta in DEFAULT_UNIVERSE:
            sr = _forward_return(stock_dfs[meta.symbol], anchor, HORIZON_DAYS)
            ir = _forward_return(sw_dfs[meta.sw_index], anchor, HORIZON_DAYS)
            if sr is None or ir is None:
                continue
            t0, t1, stock_ret = sr
            _, _, idx_ret = ir
            excess_ret = stock_ret - idx_ret
            tasks.append({
                "anchor": anchor,
                "trade_date": t0,
                "end_date": t1,
                "symbol": meta.symbol,
                "name": meta.name,
                "sector": meta.sector,
                "stock_ret": round(stock_ret, 4),
                "idx_ret": round(idx_ret, 4),
                "excess_ret": round(excess_ret, 4),
                "abs_label": "UP" if stock_ret > 0 else "DOWN",
                "excess_label": "UP" if excess_ret > 0 else "DOWN",
            })

    print(f"Running {len(tasks)} zero-context memorization queries...")
    records: list[dict] = []
    with ThreadPoolExecutor(max_workers=2) as pool:
        futs = [pool.submit(_query_one, t) for t in tasks]
        for fut in as_completed(futs):
            records.append(fut.result())

    records.sort(key=lambda r: (r["anchor"], r["symbol"]))
    out_path = OUT_DIR / "probe_v1.json"
    out_path.write_text(json.dumps(records, ensure_ascii=False, indent=2))

    print("\n=== Memorization Probe Summary (by anchor month) ===")
    print(f"{'Anchor':<12} {'N':>3} {'Valid':>5} {'AbsAcc':>8} {'ExcAcc':>8} {'UpBase':>8}")
    df = pd.DataFrame(records)
    for anchor, g in df.groupby("anchor"):
        valid = g[g["pred_direction"].isin(["UP", "DOWN"])]
        abs_acc = valid["abs_correct"].mean() if len(valid) else float("nan")
        exc_acc = valid["excess_correct"].mean() if len(valid) else float("nan")
        up_base = (g["abs_label"] == "UP").mean()
        print(f"{anchor:<12} {len(g):>3} {len(valid):>5} {abs_acc:>8.1%} {exc_acc:>8.1%} {up_base:>8.1%}")
    print(f"\nSaved detailed results -> {out_path}")


if __name__ == "__main__":
    main()
