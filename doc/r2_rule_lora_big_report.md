# R2-Rule-LoRA 加大剂量版（2400 train / 3 epochs）结果

> 2026-12-22  
> 目标：看把 R2-Rule-LoRA 从 1200 条、1 epoch 加大到 2400 条、3 epochs 后，valid 能不能回来。

## 训练

- 数据：rule-v1 标签的 3,000 条 silver；train 2,400 / valid 300 / test 300。
- 模型：Qwen2.5-7B QLoRA；r=16、alpha=32、dropout=0.05。
- 1 epoch = 150 steps；3 epochs = 450 steps；max_length=768；batch=1；grad_accum=16；lr=2e-4；seed=42。
- 训练约 3,036 秒（50.6 分钟）；valid loss 最好 0.07563（epoch 2），比小模型的 0.10493 更低。
- 合并 best adapter 后，84,289 条文本重新全量推理完成，0 条错误。

## 文档级验证（300 条 held-out，比较对象 = rule-v1 标签）

| 模型 | 事件一致率 | 情绪 Pearson | 情绪 Spearman | 情绪 MAE | 影响 MAE |
|---|---:|---:|---:|---:|---:|
| R1 规则版 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 0.0000 |
| R2-Rule-LoRA 小 | 0.7500 | 0.5778 | 0.5925 | 0.2796 | 0.1393 |
| **R2-Rule-LoRA 大** | **0.7767** | **0.7419** | **0.7461** | **0.1679** | **0.1018** |
| T-Silver-LoRA | 0.6500 | 0.5234 | 0.5142 | 0.3861 | 0.1629 |

大 R2 不只 event 一致率略高，情绪相关性也从 0.578 提到 **0.742**；说明加大训练量确实让规则蒸馏更稳定。

## 锚点级 / 300 只 K16 融合权重

R2 用 6 维聚合特征：S/I/D、bull_ratio、文本条数、覆盖率；Ridge（alpha 0.01）。T+K 仍是课件公式 P_fusion。按日内 rank 加权：

```text
score = w_R2 * rank(R2) + (1-w_R2) * rank(T+K formula)
```

| w_R2 | valid RankIC | test RankIC | 滚动 RankIC |
|---:|---:|---:|---:|
| 0.00（纯 T+K） | 0.0887 | 0.0411 | 0.0358 |
| 0.05 | 0.0886 | 0.0437 | 0.0374 |
| **0.10（valid 选中）** | **0.0889** | **0.0464** | **0.0379** |
| 0.15 | 0.0880 | 0.0492 | 0.0389 |
| 0.20 | 0.0870 | 0.0515 | 0.0397 |
| 0.30 | 0.0846 | 0.0575 | 0.0417 |
| 0.40 | 0.0861 | 0.0613 | 0.0446 |
| 0.50 | 0.0796 | 0.0660 | 0.0474 |

R2 单独 test RankIC 0.0629（Ridge alpha 0.01）。

## 关于“按滚动来选权重”（重要修正）

上表的“滚动”使用了 21 个窗口，其中包含 official valid 的窗口和 official test 的 10 个窗口；因此它**不是独立的选择集**。如果按这个滚动选权重，等于间接用了 test。

补查：只用 test 之前的时间做滚动（3 折、9 个窗口，training/valid-only），所有小权重都是负的：

- 纯 T+K：滚动 −0.0409
- w_R2=0.10：滚动 −0.0434
- w_R2=0.50：滚动 −0.0400

因此当前证据还不能说明“滚动更稳”或“R2 0.10 在滚动上站得住”。正确做法是先把 test 锁死，再用 test 之前的滚动来选权重，最后只在 test 上评估一次。

## 结论

- 加大剂量的收益是真实的：文档级情绪 Pearson 从 0.578 → 0.742；
- 按 valid 选出的权重是 **w_R2=0.10**；
- 它同时小胜纯 T+K：valid 0.0887→0.0889、test 0.0411→0.0464、滚动 0.0358→0.0379；
- 但提升幅度仍小（valid +0.0002、test +0.0053、滚动 +0.0021），而且滚动包含 test；用 test 前的滚动时全部为负，因此还不是“稳赢”；
- 线上主判断不改；这版留作候选，下一步可复验 / 扩样本；
- 不改线上、不做阶段 5。

## 文件

- `output/stage0_full_model/r2_big_tk_weighted_ext.json`
- `output/stage0_full_model/text_r2_big_features_300.csv`
- `output/r2_rule_lora_pilot/eval_rule_test_big.json`
- `output/r2_rule_lora_pilot/training_summary_big.json`
