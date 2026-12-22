# Step 4 完整思路一：300 只 K16/q25 结果报告

> 日期：2026-12-21  
> 范围：300 只覆盖、K=16、q25/q75、完整 f_in/f_ext、公式版与后融合模型、滚动验证、校准。  
> 上线更新（2026-12-22）：线上主判断已切换为 K16 最新快照（2026-12-07 11:30）；实时 rule-v1 退为页面下方“保底参照”。阶段 5 未开始。

## 1. 数据

- 300 只股票，9,252 行，33 个锚点窗口
- 划分：
  - train 3,876
  - valid 2,384
  - test 2,992
- KiT：**K=16、steps=4、stride=5**
- q25/q75：已落盘
- 187 只为原生 KiT instrument
- 113 只为扩展覆盖：从 raw 30m JSON 生成 parquet，fallback 到 `vocab_index=0`、`sector=0`

## 2. 完整思路一公式版

```text
Z_in = 1.5×μ_ret/(σ_vol×√40) + 2.0×(P_up−0.5)
Z_ext = 0.8×S_ext×I_ext/(1+D_ext)
vol_gate = 1/(1+max(0, σ_vol/训练中位数−1))
P_fusion = sigmoid(vol_gate×(Z_in+Z_ext))
```

| 指标 | valid | test | 滚动 |
|---|---:|---:|---:|
| RankIC | 0.0887 | 0.0411 | **0.0358** |
| RankIC IR | 0.3043 | 0.2180 | 0.1551 |
| 正窗口比例 | 50% | 50% | 47.6% |
| AUC | 0.5751 | 0.5784 | 0.5535 |

和之前 187 只 K=8 的公式版相比（test −0.0140、滚动 −0.0013），**300 只 K16 后公式版转为正，且滚动为正**。

## 3. 完整 f_in/f_ext 后融合

f_in 包含：

- KiT 均值、标准差、P_up、q05/q25/q50/q75/q95、实现波动
- q_spread、q_skew_proxy
- 最近跳空、成交量比、5-bar 收益

f_ext 包含：

- S_ext、I_ext、D_ext、文本条数、覆盖率

| 模型 | test RankIC | 滚动 RankIC | 滚动 AUC |
|---|---:|---:|---:|
| f_in + f_ext Ridge | 0.0538 | −0.0098 | 0.4931 |
| f_in + f_ext HGB | −0.0997 | −0.0879 | 0.4615 |

结果：**后融合 Ridge/HGB 都不如公式版的滚动表现。**

## 4. 概率校准

公式版在 valid 上做 Platt 校准：

| 指标 | 原始 | 校准后 |
|---|---:|---:|
| test Brier | 0.2746 | **0.2426** |
| test AUC | — | 0.5784 |

校准改善了 Brier，但 AUC/排序仍一般。

## 5. 113 只 fallback 检查

公式版在 test 上按子集拆开：

| 子集 | n | test RankIC | AUC |
|---|---:|---:|---:|
| 原生 187 | 2,142 | 0.0152 | 0.5588 |
| fallback 113 | 850 | 0.0510 | 0.6235 |

注意：113 只是 unknown fallback，结果不能和原生 187 完全等价；但至少在 test 上没有拖垮整体。

## 6. 当前判断

- K=16、q25/q75、300 只覆盖已经补齐；
- 完整 f_in/f_ext、公式版、Ridge、HGB、滚动验证、校准已经完成；
- **当前完整思路一里表现最好的是公式版**：
  - valid 0.0887
  - test 0.0411
  - 滚动 0.0358
- 仍然低于上线候选门槛（此前建议 valid ≥0.05、test ≥0.08、滚动稳定）；
- 因此：**完整思路一已跑通，但离线指标仍低于既定上线门槛**；
- 2026-12-22 已按要求将 **K16 最新快照（2026-12-07 11:30）**接入线上主判断，实时 rule-v1 降为保底参照；阶段 5 不开始。

## 7. 文件

- 完整结果：`output/stage0_full_model/step4_full_route1_300.json`
- 300 只 K16 统计：`data/stage0_full/dataset_model/kit_stats_k16q25_300.csv`
- 本报告：`docs/step4-full-route1-300-report.md`
