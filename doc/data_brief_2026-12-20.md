# 数据简报 — 阶段 0 全量 + 银标

> 日期：2026-12-20｜服务器：`10.122.239.20`（`gaolinfei`）｜工作根目录：`/cold_disk/gaolinfei/pulse-stock`

## 1. 规模总览

| 数据层 | 规模 | 说明 |
|---|---:|---|
| 人群 / 股票池 | **300 只** | 沪深 300 成分股（2026-12-18 CSIndex 名单） |
| 阶段 0 样本表 | **65,115 行 × 73 列** | 30m / 11:30 锚点；标签为未来 40 根 30m bar 收益、方向、实现波动 |
| 时间跨度 | **2026-01-05 → 2026-12-11** | 有效锚点 218 个/股票；228 个交易日中 10 天为切分禁运间隔 |
| 原始文本 | **84,289 条** | 东方财富新闻 70,170 + 巨潮公告 14,119；日期 2026-01-01 → 12-18 |
| 银标输入 | **3,000 条** | 300 只股票各最多 10 条；新闻 2,421 + 公告 579 |
| 银标标签 | **3,000 条** | Qwen2.5-14B-Instruct 4-bit，teacher-v3；其中 2 条 `half_life_hours` 用规则字段补齐 |

## 2. 阶段 0 样本表

| split | 日期范围 | 交易日 | 行数 |
|---|---|---:|---:|
| train | 2026-01-05 → 2026-07-16 | 128 | 38,123 |
| valid | 2026-07-24 → 2026-09-17 | 40 | 11,993 |
| test | 2026-09-28 → 2026-12-11 | 50 | **14,999** |

- 300 只股票均在样本中；少数新上市股票可用交易日不足（如 1248/1399 只有 100/104 行），故总行数 65,115 略低于 300×218=65,400。
- 标签：未来 40 根已收盘 30m bar 收益 / 方向 / 实现波动；test 标签平均收益 −0.662%，上涨占比 45.3%。
- 文本规则特征覆盖：**29,744 / 65,115 = 45.68%** 锚点；其余保留为 market-only 样本。
- 数据质量检查通过：锚点均为 11:30；`daily_as_of < anchor_date`；文本窗口结束时间 = 锚点；标签完整。
- 文本覆盖受东方财富历史检索深度上限（每只股票约 600 条）和公告覆盖差异影响，报告中不掩盖该限制。

## 3. 银标数据

- 来源：300 只股票各最多 10 条，最多 2 条巨潮公告；排除既有 107 条评估样本的 `content_hash`。
- 输入：3,000 条（新闻 2,421 + 公告 579），无重复。
- 标签：3,000 条全部有标签；2 条教师输出缺 `half_life_hours`，已用 `rule-v1` 字段补齐，`repaired=true`；其余 2,998 条为教师直接输出。教师原始错误记录仍保留在 `out/model_quant_errors.jsonl`。
- 时间切分：**train 2,400 / valid 300 / test 300**（按 `published_at` 排序，80/10/10）。
- 教师：Qwen2.5-14B-Instruct 4-bit，`prompt_version=teacher-v3`；**LLM 银标，不是人工金标**。
- 银标与规则版对比（3,000 条）：证据合法率 85.50%、事件一致率 68.00%、极性符号一致率 64.97%、Pearson 0.6062、Spearman 0.5830、MAE 0.3795。
- 事件分布：OTHER 1,516、EARNINGS 409、SHAREHOLDER 314、RESEARCH_RATING 189、DIVIDEND_BUYBACK 187、FINANCING 183、CAPEX_CAPACITY 74、POLICY_INDUSTRY 63、ORDER_CONTRACT 35、REGULATION_RISK 30。

## 4. 存储空间

服务器工作根目录总占用：**55GB**：

| 目录 | 占用 | 内容 |
|---|---:|---|
| `models/` | 42GB | Qwen2.5-14B-Instruct 28GB + Qwen2.5-7B-Instruct 15GB |
| `envs/` | 7.4GB | Python 3.12 venv、torch/transformers/bitsandbytes 等 |
| `cache/` | 3.9GB | HuggingFace/PyTorch/pip 等缓存 |
| `data/` | **1.7GB** | 阶段 0 数据、原始行情、文本与银标（见下） |
| `code/` | 35MB | 仓库源码快照 |
| `logs/` | 13MB | 运行日志 |

`data/` 的主要构成：

| 路径 | 大小 | 内容 |
|---|---:|---|
| `stage0_full/dataset/stage0_samples.csv` | 63MB | 65,115 × 73 主样本表 |
| `stage0_full/dataset/stage0_summary.json` + `baseline_*` + `qa_summary.json` | <1MB | 摘要、基线、QA |
| `stage0_full/intel_history/` | 634MB | 300 个 JSONL，84,289 条文本 |
| `stage0_full/intel_history_chunks/` | 624MB | 回补分块副本（可清理） |
| `stage0_full/raw_market/` | 147MB | 300 只股票的 30m/日线原始数据 |
| `stage0_full/dataset_chunks/` | 63MB | 并行构建分块结果（可清理） |
| `stage0_full/market_cache_chunk_*` | 约 111MB | 并行构建行情缓存（可清理） |
| `stage1/qwen14b/silver/` | 26MB | 3,000 条银标输入、3,000 条标签、带 split 数据集与评估文件 |

- 存储余量：`/cold_disk` 可用约 **2.3TB**（19TB 中 87% 已用）；`/home` 还有约 12GB 可用，本任务未向 `/home` 写入数据（当前 `/home/gaolinfei` 66GB）。
- 本机 F 盘仅保留汇总、报告与银标等产物：`output/` 共 **37.5MB**；65,115 行完整样本表（63MB）仍在服务器，未复制回本机。
- 注：`intel_history_chunks/`、`dataset_chunks/` 和 `market_cache_chunk_*` 是本次并行构建的中间产物；如需缩减数据占用，可在确认后清理，主数据不受影响。

## 5. 路径与版本

- 阶段 0 数据：`/cold_disk/gaolinfei/pulse-stock/data/stage0_full/`
- 银标：`/cold_disk/gaolinfei/pulse-stock/data/stage1/qwen14b/silver/`
- 本机副本：`output/stage0_full/`、`output/stage1_qwen14b/`、`output/stage1_silver/`
- 本机完整报告：`output/stage0-full-teacher-silver-report.md`
- 代码：GitHub `Mumufei/pulse-stock`，`origin/main` = `b5f47cd`；本机仓库 `work/deepseek/amis`
- 标签性质：阶段 0 是真实行情与真实新闻/公告；银标是 LLM 教师生成，非人工金标。**当前尚未开始 LoRA。**
