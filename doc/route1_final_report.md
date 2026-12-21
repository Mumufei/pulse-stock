# 方案一后融合最终报告（含 KiT 统计）

> 日期：2026-12-21｜范围：187 只匹配股票 × 30m × 5 日非重叠锚点
> 目的：补齐方案一后融合的 KiT 统计、最终模型与评估，不再把“无 KiT 基线”当方案一完成。

## 1. 最终口径

- 数据：阶段 0 全量 65,115 行，筛出 KiT 可用的 **187/300 只**股票
- 锚点：11:30；按 KiT 30m 模型的 40 根未来 bar（=5 个交易日）做 **5 日非重叠窗口**
  - train 2,433 / valid 1,496 / test 1,869
  - test 共 10 个非重叠窗口
  - 实际覆盖：train 2,433、valid 1,496、test 1,869；总 KiT 统计 5,798 行
- KiT：`step_market_284M`（2025-12-31 截止，2026 样本外）；K=8、Euler steps=4
- 特征：市场特征 + 规则文本 + LoRA 模型文本 + KiT 路径统计（均值/标准差/P_up/q05/q50/q95/实现波动）
- 模型：Ridge / HistGradientBoosting；按 valid RankIC 选，test 不参与选择

## 2. 主要结果（RankIC 均值）

| 特征组 | 模型 | valid | test |
|---|---|---:|---:|
| 市场 + 模型文本（无 KiT，valid 最优） | Ridge | 0.0599 | **−0.1446** |
| 模型文本单独 | Ridge | 0.0178 | **0.0759** |
| KiT 统计单独 | Ridge | −0.0198 | **0.0547** |
| 模型文本 + KiT | Ridge | 0.0140 | 0.0458 |
| 市场 + 规则 + 模型文本 + KiT | Ridge | 0.0442 | −0.1404 |
| 市场 + 模型文本 + KiT | Ridge | 0.0430 | −0.1418 |
| 市场 + 规则 + 模型文本 + KiT | HGB | 0.0063 | −0.1358 |
| 市场 + 模型文本 + KiT | HGB | 0.0116 | −0.1363 |

- 按 valid 选出的最佳是 **Ridge + 市场 + 模型文本（不含 KiT）**；test RankIC −0.1446，不能当正向策略。
- **KiT 统计单独** test +0.0547、**模型文本单独** test +0.0759，但两者在 valid 上都不强；把它们叠加也没有形成稳定增益。
- **市场特征在这段 test 上是负向的**；把市场与文本/KiT 合并反而拖累。
- HGB 没有改善，整体弱于 Ridge。
- 结论：方案一后融合（含 KiT 统计）已跑完，但**目前没有稳定可用的正向信号**；最终只能作为对照/研究基线，不能包装成有效策略。

## 3. 最终模型

- `route1_kit_fusion.json`：完整 8 个特征组 × 2 个模型的 valid/test 指标
- `route1_final_model.joblib`：按 valid 选出的最终 Ridge 模型（市场 + 模型文本；49 个特征；alpha=1.0）
- `route1_kit_best_test_predictions.csv`：最终模型 test 预测
- 最终模型 test RankIC：**−0.1446**
- 线上未使用该模型；阶段 4 线上仍是 `rule-v1`

## 4. 限制

1. **187/300 股票**：KiT 官方 A 股 instrument 只覆盖 187 只；113 只未纳入。
2. **测试样本 1,869 行 / 10 个窗口**：按 5 日非重叠窗口（KiT 40 根未来 bar）；不是 14,999 行逐日锚点。
3. **KiT 采样**：K=8、steps=4；低于官方默认 K=16/steps=32，统计更粗，结果需视为快速基线。
4. **市场特征负向**：test 期间市场信号与文本相反；模型无法稳定融合。
5. **未接入阶段 4 系统**：本轮完成的是方案一研究闭环；阶段 4 仍只有保底规则基线，未改线上、未动阶段 5。

## 5. 文件

- 报告：`docs/route1-final-report.md`（本文件）
- 指标：`output/stage0_full_model/route1_kit_fusion.json`
- KiT 统计汇总：`output/stage0_full_model/kit_stats_summary.json`
- 最终模型：`output/stage0_full_model/route1_final_model.joblib`
- 最终预测：`output/stage0_full_model/route1_kit_best_test_predictions.csv`
- 脚本：`work/deepseek/amis/scripts/stage0_route1_baseline.py`、`remote_kit_stats_runner.py`、`remote_route1_kit_fusion.py`
