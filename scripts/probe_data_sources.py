"""Data-source feasibility probe.

For each candidate AkShare interface, record: whether it works, row count,
columns, the date/time columns found and their min/max. The key questions:
  1. How far back does each source go? (historical depth)
  2. Does it carry a *publication / availability* timestamp (needed for
     point-in-time alignment), or only a report-period date?
  3. Can we query a historical window, or only "latest N"?

Output: runs/data_probe/results.json and a printed summary.
"""

from __future__ import annotations

import json
import signal
import time
import traceback
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

import akshare as ak
import pandas as pd

OUT_DIR = Path("runs/data_probe")
TIMEOUT_S = 90

SYM = "300750"  # 宁德时代 (new energy) as the test stock


@dataclass
class ProbeResult:
    name: str
    purpose: str
    call: str
    ok: bool = False
    rows: int = 0
    columns: list[str] = field(default_factory=list)
    date_ranges: dict[str, list[str]] = field(default_factory=dict)
    sample: list[dict[str, Any]] = field(default_factory=list)
    error: str = ""
    seconds: float = 0.0


class _Timeout(Exception):
    pass


def _alarm(signum, frame):  # noqa: ARG001
    raise _Timeout(f"timed out after {TIMEOUT_S}s")


DATE_HINTS = ("日期", "时间", "date", "DATE", "time", "TIME", "公告", "发布")


def _date_ranges(df: pd.DataFrame) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for col in df.columns:
        if not any(h in str(col) for h in DATE_HINTS):
            continue
        s = pd.to_datetime(df[col], errors="coerce")
        s = s.dropna()
        if len(s) == 0:
            continue
        out[str(col)] = [str(s.min()), str(s.max())]
    return out


def run_probe(name: str, purpose: str, call: str, fn: Callable[[], pd.DataFrame]) -> ProbeResult:
    r = ProbeResult(name=name, purpose=purpose, call=call)
    t0 = time.perf_counter()
    signal.signal(signal.SIGALRM, _alarm)
    signal.alarm(TIMEOUT_S)
    try:
        df = fn()
        signal.alarm(0)
        if df is None or not isinstance(df, pd.DataFrame):
            raise TypeError(f"unexpected return type: {type(df)}")
        r.ok = len(df) > 0
        r.rows = len(df)
        r.columns = [str(c) for c in df.columns]
        r.date_ranges = _date_ranges(df)
        r.sample = json.loads(df.head(2).to_json(orient="records", force_ascii=False, date_format="iso"))
        if not r.ok:
            r.error = "empty dataframe"
    except Exception as e:  # keep probing other sources; record the reason
        signal.alarm(0)
        r.error = f"{type(e).__name__}: {e}"[:500]
        r.error += "\n" + traceback.format_exc(limit=2)[-500:]
    r.seconds = round(time.perf_counter() - t0, 1)
    status = "OK " if r.ok else "ERR"
    print(f"[{status}] {name:<28} rows={r.rows:<6} {r.seconds:>5}s  {r.date_ranges or r.error[:120]}")
    return r


PROBES: list[tuple[str, str, str, Callable[[], pd.DataFrame]]] = [
    # --- prices ---
    ("price_em_raw", "日线行情(不复权)", f"stock_zh_a_hist_em({SYM}, adjust='')",
     lambda: ak.stock_zh_a_hist_em(symbol=SYM, start_date="20180101", end_date="20261231", adjust="")),
    ("price_em_hfq", "日线行情(后复权, 无前视)", f"stock_zh_a_hist_em({SYM}, adjust='hfq')",
     lambda: ak.stock_zh_a_hist_em(symbol=SYM, start_date="20180101", end_date="20261231", adjust="hfq")),
    ("price_tx_raw", "日线行情备用源(腾讯)", f"stock_zh_a_hist_tx(sz{SYM})",
     lambda: ak.stock_zh_a_hist_tx(symbol=f"sz{SYM}", start_date="20180101", end_date="20261231", adjust="")),
    ("dividend_detail", "分红送转(自行计算复权因子)", f"stock_history_dividend_detail({SYM})",
     lambda: ak.stock_history_dividend_detail(symbol=SYM, indicator="分红")),
    # --- benchmarks / universe ---
    ("index_csi300", "基准指数 沪深300", "index_zh_hist_em(000300)",
     lambda: ak.index_zh_hist_em(symbol="000300", start_date="20180101", end_date="20261231")),
    ("index_sw_power_equip", "申万一级 电力设备 指数", "index_hist_sw(801730)",
     lambda: ak.index_hist_sw(symbol="801730", period="day")),
    ("sw_industry_history", "申万行业分类变动历史(时点行业)", "stock_industry_clf_hist_sw()",
     lambda: ak.stock_industry_clf_hist_sw()),
    # --- fundamentals ---
    ("profit_sheet_em", "利润表(看是否带公告日)", f"stock_profit_sheet_by_report_em(SZ{SYM})",
     lambda: ak.stock_profit_sheet_by_report_em(symbol=f"SZ{SYM}")),
    ("fin_abstract_sina", "财务关键指标(新浪)", f"stock_financial_abstract({SYM})",
     lambda: ak.stock_financial_abstract(symbol=SYM)),
    ("yjyg_2023Q4", "业绩预告(全市场, 带公告日)", "stock_yjyg_em(20231231)",
     lambda: ak.stock_yjyg_em(date="20231231")),
    ("yjkb_2023Q4", "业绩快报(全市场, 带公告日)", "stock_yjkb_em(20231231)",
     lambda: ak.stock_yjkb_em(date="20231231")),
    # --- announcements ---
    ("cninfo_2022Q1", "巨潮公告 历史窗口(2022Q1)", f"stock_zh_a_disclosure_report_cninfo({SYM}, 2022Q1)",
     lambda: ak.stock_zh_a_disclosure_report_cninfo(symbol=SYM, market="沪深京", start_date="20220101", end_date="20220331")),
    ("cninfo_2025H2", "巨潮公告 近期窗口(2025H2)", f"stock_zh_a_disclosure_report_cninfo({SYM}, 2025H2)",
     lambda: ak.stock_zh_a_disclosure_report_cninfo(symbol=SYM, market="沪深京", start_date="20250701", end_date="20251231")),
    ("notice_em_2024", "东财个股公告 历史窗口(2024)", f"stock_individual_notice_report({SYM}, 2024)",
     lambda: ak.stock_individual_notice_report(symbol=SYM, indicator="全部", start_date="20240101", end_date="20241231")),
    # --- news ---
    ("news_em_stock", "东财个股新闻(最近100条?)", f"stock_news_em({SYM})",
     lambda: ak.stock_news_em(symbol=SYM)),
    ("news_cls_telegraph", "财联社电报(近期?)", "stock_news_global_cls('全部')",
     lambda: ak.stock_news_global_cls(symbol="全部")),
    ("news_cctv_2022", "新闻联播文字稿(历史宏观政策)", "alternative_news_cctv(20220315)",
     lambda: ak.alternative_news_cctv(date="20220315")),
    ("news_cx_main", "财新数据通要闻", "stock_news_main_cx()",
     lambda: ak.stock_news_main_cx()),
]


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    results = [run_probe(*p) for p in PROBES]
    path = OUT_DIR / "results.json"
    path.write_text(json.dumps([asdict(r) for r in results], ensure_ascii=False, indent=2, default=str))
    ok = sum(r.ok for r in results)
    print(f"\n{ok}/{len(results)} probes OK -> {path}")


if __name__ == "__main__":
    main()
