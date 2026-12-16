"""Initial stock universe configuration (3 sectors, 9 representative A-share stocks).

Each entry includes:
- symbol: 6-digit A-share code
- tx_symbol: Tencent/Sina prefixed code (sh/sz)
- name: stock short name
- sector: broad sector label
- sw_index: Shenwan Level-1 industry index code for excess return benchmark
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class StockMeta:
    symbol: str
    tx_symbol: str
    name: str
    sector: str
    sw_index: str


DEFAULT_UNIVERSE: tuple[StockMeta, ...] = (
    # 新能源 / 电力设备 (申万 801730)
    StockMeta("300750", "sz300750", "宁德时代", "新能源", "801730"),
    StockMeta("002594", "sz002594", "比亚迪", "新能源", "801730"),
    StockMeta("601012", "sh601012", "隆基绿能", "新能源", "801730"),
    # 科技 / 电子与计算机 (申万电子 801080 / 计算机 801750)
    StockMeta("688981", "sh688981", "中芯国际", "科技", "801080"),
    StockMeta("002415", "sz002415", "海康威视", "科技", "801750"),
    StockMeta("300308", "sz300308", "中际旭创", "科技", "801080"),
    # 消费与医药 (申万食品饮料 801120 / 医药生物 801150)
    StockMeta("600519", "sh600519", "贵州茅台", "消费", "801120"),
    StockMeta("000858", "sz000858", "五粮液", "消费", "801120"),
    StockMeta("600276", "sh600276", "恒瑞医药", "医药", "801150"),
)
