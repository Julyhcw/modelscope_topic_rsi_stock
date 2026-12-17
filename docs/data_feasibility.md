# 数据源可行性报告（Day 1）

> 测试标的：宁德时代 300750｜AkShare 1.20.81｜探测脚本 `scripts/probe_data_sources.py`，原始结果 `runs/data_probe/results.json`

## 结论速览

| 数据类别 | 可用源 | 历史深度 | 时点时间戳 | 判定 |
|---|---|---|---|---|
| 日线行情 | 腾讯 `stock_zh_a_hist_tx` ✅ / 东财 `stock_zh_a_hist_em` ⚠️限流 | 上市至今（2018-06 起） | 交易日 | ✅ 可用 |
| 复权 | 新浪 `stock_history_dividend_detail` | 2019 起全部分红 | **公告日 + 除权日** | ✅ 可自算无前视复权 |
| 行业指数 | 申万 `index_hist_sw` | 2014 起 | 交易日 | ✅ 可作板块基准 |
| 时点行业分类 | 申万 `stock_industry_clf_hist_sw` | 含变动历史 | start_date | ✅ 可做时点股票池 |
| 财报 | 东财 `stock_profit_sheet_by_report_em` | 2014 起 | **NOTICE_DATE** | ✅ 可按公告日对齐 |
| 财务指标 | 新浪 `stock_financial_abstract` | 多年 | ❌ 仅报告期 | ⚠️ 需与公告日 join |
| 业绩预告/快报 | `stock_yjyg_em` / `stock_yjkb_em` | 2008 / 2010 起 | **公告日** | ✅ 事件驱动核心 |
| 公告 | 巨潮 `stock_zh_a_disclosure_report_cninfo` | 历史窗口可查 | **精确到秒** + PDF 链接 | ✅ **信息主干** |
| 公告（备用） | 东财 `stock_individual_notice_report` | 历史窗口可查 | 日期 + 公告类型 | ✅ 自带分类 |
| 宏观政策 | `alternative_news_cctv` | 2016-02 起逐日 | 日期 | ✅ |
| 个股新闻 | `stock_news_em` | ❌ 仅最近 10 条 | 精确到秒 | ❌ 历史不可回溯 |
| 财联社电报 | `stock_news_global_cls` | ❌ 仅当日 20 条 | 是 | ❌ 历史不可回溯 |
| 财新要闻 | `stock_news_main_cx` | ❌ 当前 | ❌ 无时间列 | ❌ |

> [!WARNING]
> **历史新闻无法通过 AkShare 回溯**，和之前的判断一致。历史回测只能以 **公告 + 财报 + 业绩预告 + 新闻联播** 为信息来源。

## 模型记忆泄露：初步证据

用 `Qwen/Qwen4-35B-A3B` 做了一次纯记忆问答：模型自称知识“截至 2025 年前后”，并且**准确复述了 2024-09-24 至 10-08 的行情细节**（9/30 单日涨约 8%、收盘约 3336 点；10/8 盘中最高约 3674 点）。

→ **2025 年及以前的区间不能作为留出测试期。** 记忆探针需要系统化，用来定量确定安全区间。

## 由此带来的设计决策（建议）

1. **时间切分**：演化窗口和验证窗口放在模型知识截止后的 2025H2–2026H1，留出测试放在 2026H2；更早的数据只用于开发调试。具体边界由记忆探针结果确定。
2. **实时前向测试**：从现在开始每天定时抓取个股新闻和财联社电报，存成带抓取时间的快照。到 3 月就有约 3 个月真正“当时可见”的新闻，可以做零泄露的前向评测，这也补上了历史新闻的缺口。
3. **行情主源用腾讯**：东财 push2 接口容易限流，只作备用；后复权由分红数据自行计算。
4. **公告正文**：巨潮 PDF 链接可下载并抽取文本，作为 Agent 的主要“新闻”。

## 下一步

- [ ] 记忆探针 v1：对 N 只股票 × 多个月份，不给信息直接问未来 20 日涨跌，按月统计准确率，定出安全区间
- [ ] 新闻快照采集器（每日定时运行）
- [ ] 时点数据层 + 信息边界网关（`available_at ≤ t`）
- [ ] 单只股票端到端闭环

---

## 补充实测：同花顺 Financial-API（Fuyao）

已通过 `scripts/probe_fuyao.py` 实测（直连 `https://fuyao.aicubes.cn`，需配置 `HITHINK_FINANCE_API_KEY`，不走系统代理）：

| 接口 | 实测结果（300750.SZ） | 时点防泄露关键发现 |
|---|---|---|
| `GET /api/news/stock/timeline-list` | 10 页即拿 **1000 条**个股新闻（`2026-10-23` 至 `2026-12-17`），且 `has_more=true` 可继续向更早翻页 | 自带精确到毫秒的 `publish_time_ms`，**直接补齐了 AkShare 缺失历史个股新闻的短板** |
| `GET /api/news/notice/list` | 总计 **1934 条**全历史公告，支持游标分页 | 带 Unix 秒级时间戳与日期 |
| `GET /api/a-share/financials/income-statements` | 返回季度/年度利润表 | **严格区分** `period_end_ms`（报告期 `2026-09-30`）与 `report_date_ms`（真实披露日 `2026-10-21`，与东财 `NOTICE_DATE` 一致） |
| `GET /api/dump/market-dumps/daily-k-10d/download-url` | 成功签出 Parquet 预签名下载链接 | 全市场 10 年未复权日 K + 复权事件 Parquet 可直接接入本地 DuckDB |

**数据架构定案（双源互补）**：
- **默认免费源（AkShare + 腾讯 + 巨潮）**：零 Key 门槛，保证任何复现者都能运行基准；
- **增强源（同花顺 Fuyao）**：提供历史个股新闻游标翻页 + 全市场日 K/复权 Parquet；原始快照仅留本地，不上传仓库。
