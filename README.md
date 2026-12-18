# StockTwin-RSI · 开放世界股票预测专家 Agent 数字分身

> **魔搭 AI 公开赛 2027（AIHT2027）方向四 · 课题 4.2**  
> 聚焦：**严格防前视泄露（Point-in-Time）+ 确定性过程校验 + 受控跨周期递归自我改进（RSI）**  
> *仅用于学术科研与开源技术评测，不构成任何投资建议。*

## 核心模块

- `src/stock_twin/pit/`：双源时点数据入库（AkShare/腾讯/巨潮 + 同花顺 Fuyao）与信息边界网关 `PointInTimeGateway`（`available_at <= cutoff_ts`、无前视复权、客观 `market_regime` 判定）
- `src/stock_twin/eval/`：确定性引用与零泄露校验器（`verifier.py`）、横截面 RankIC 与 Top-K 组合回测（`portfolio.py`）
- `src/stock_twin/rsi/`：版本化记忆/技能仓库（`store.py`）、噪声感知归因（`attribution.py`）、联合验证门控与回滚引擎（`engine.py`）
- `src/stock_twin/collectors/`：每日实时新闻快照采集器（`news_snapshot.py`），用于零泄露前向评测
- `scripts/`：记忆泄露探针、入库脚本、单标的闭环与 9 标的池消融实验入口

## 快速开始

```bash
uv sync
cp .env.example .env  # 或配置 LLM_API_KEY / LLM_BASE_URL / LLM_MODEL / HITHINK_FINANCE_API_KEY
uv run --no-sync python -m unittest discover -s tests -v
```

## 文档索引

- [报名与开题技术方案](docs/proposal_aiht2027_topic4_2.md)
- [数据源可行性报告](docs/data_feasibility.md)
- [模型记忆泄露探针报告](docs/memorization_probe.md)
- [9 只标的 RSI v1 消融报告](docs/universe_rsi_report_v1.md)
- [9 只标的 RSI v2 消融报告](docs/universe_rsi_report_v2.md)
