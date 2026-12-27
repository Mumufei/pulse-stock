# Stage 5 — Swarm 决策层与离线回测

> 2026-12-25。离线研究；不改线上 K16 / rule-v1，不部署、不外传。

## 一键入口

代码可通过 `stage5/run.py` 或 `scripts/stage5_run.py` 运行；在服务器数据根目录 `/cold_disk/gaolinfei/pulse-stock` 下执行：

```bash
source /cold_disk/gaolinfei/pulse-stock/env.sh
cd /cold_disk/gaolinfei/pulse-stock

# Gate 0 覆盖审计（输出 data/stage5/coverage_report.json）
/cold_disk/gaolinfei/pulse-stock/envs/py312/bin/python code/amis/stage5/run.py --mode coverage

# 全流程：panel/2h → 36角色投票 → 聚合 → 信誉 → 消融 → 回测
/cold_disk/gaolinfei/pulse-stock/envs/py312/bin/python code/amis/stage5/run.py --mode full

# 已生成 aggregate 时，只重跑消融 + 回测
/cold_disk/gaolinfei/pulse-stock/envs/py312/bin/python code/amis/stage5/run.py --mode post

# 单测
/cold_disk/gaolinfei/pulse-stock/envs/py312/bin/python -m pytest code/amis/stage5/tests -q
```

也可通过薄入口：

```bash
/cold_disk/gaolinfei/pulse-stock/envs/py312/bin/python code/amis/scripts/stage5_run.py --mode full
```

## 文件

| 文件 | 作用 |
|---|---|
| `config.yaml` | 数据路径、KiT模式、聚合阈值、风险、费用、回测参数 |
| `data.py` | 读取 65,115 行 panel，截面上 z、KiT actual/proxy、2小时特征、时间断言 |
| `swarm.py` | 36 张 Role Card、投票、聚合、信号指标、角色信誉 |
| `backtest.py` | 13:30 open 执行、5日调仓、top30、费用、基准、指标 |
| `diagnose.py` | 从单张 ticket 生成简短诊断判断报告（结论/证据/驱动/边界） |
| `run.py` | CLI：coverage / swarm / backtest / post / full |
| `tests/test_stage5.py` | 7 个核心单测：泄漏列、横截面标准化、T+1、涨跌停、费用方向、HOLD、聚合 |
| `../../scripts/stage5_run.py` | 薄入口 |

服务器数据：`/cold_disk/gaolinfei/pulse-stock/data/stage5/`；本地交付副本：`output/stage5/`。

## 关键口径

- 样本：65,115 行 × 300 只 × 218 个11:30锚点日；train/valid/test = 38,123/11,993/14,999。
- 标签：未来40根30分钟bar收益；**不进特征**。
- KiT：真实 K16 只有 33 个锚点/9,252 行，其余使用显式日线代理；逐行 `kit_source=actual/proxy`。
- 回测：test 2026-09-28→2026-12-11；10次调仓，top30等权；13:30 next-bar open；费用和滑点均计入；最后一段为部分窗口。
- 诊断报告：`run.py` 在回测后为 600519 最新 test ticket 写入 `diagnostic_report_600519.md/.json`；`diagnose.diagnostic_report(row)` 可对任意 ticket 复算。
- 费用：佣金 2.5bp/边、过户费 0.1bp/边、印花税 5bp 仅卖出、滑点 10bp/边。
- 基准：300只等权 buy&hold（本地无 CSI300 价格指数日线，未伪称指数基准）。

## 已实现 / 未实现

已实现：36角色投票、等权/信誉权重、统计聚合、target_pos/CI、gate、事件风险 veto、T+1/涨跌停辅助、费用敏感回测、双基准（300等权B&H）、signal metrics、消融、图表。

未实现：LLM角色、RAG证据检索、完整Walk-Forward、止盈止损/逐bar止损、沪深300价格指数基准。

结果、限制与复盘：`output/stage5/swarm_report.md`、`phase5_review.md`、`protocol.md`、`demo_script.md`。

## 最终交付（2026-12-27）

- **交付清单：** `FINAL_DELIVERY.md`
- **最终报告：** `phase5_final_report.pdf`（3页，含方法、实验、限制、结论）
- **项目复盘：** `project_retrospective.pdf`（Vibe Coding + 策略反思）
- **5分钟展示：** `showcase/phase5_showcase_5min.pptx` / `.pdf`；讲稿 `showcase/phase5_showcase_5min_speaker_notes.md`
- **2分钟视频：** `showcase/demo_2min.mp4`（120秒）；脚本 `showcase/demo_2min_script.md`
- **最终主模型：** M1 36角色等权Swarm（`output/model-cards-20261225/cards/M1_pulse-stage5-swarm.md`）；M6-continuous仅作候选
- **完整交付包：** `../stage5_final_delivery.zip`
- **结论：** 离线闭环完成；未改线上；最大瓶颈是数据质量、真实KiT覆盖和时间跨度，而非模型复杂度。
