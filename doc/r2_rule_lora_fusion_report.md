# R2-Rule-LoRA 小规模验证：全量特征 + 小权重融合

> 2026-12-22  
> 小规模训练：1,200 train / 200 valid / 1 epoch；Qwen2.5-7B QLoRA，教师是 rule-v1 标签。  
> 全量推理：84,289 条完成（0 errors? 以实际输出为准），300 只 / K16 的 9,252 个锚点特征已汇总。

## 小权重测试

把 R2 的 6 维文本特征（S/I/D、bull_ratio、条数、覆盖率）用 Ridge 训练；`w=0` 就是当前 T+K 公式；权重是 R2 的日内 rank 权重：

```text
score = w_R2 * rank(R2) + (1-w_R2) * rank(T+K formula P_fusion)
```

| w_R2 | valid RankIC | test RankIC | 滚动 RankIC |
|---:|---:|---:|---:|
| 0.00 | 0.0887 | 0.0411 | 0.0358 |
| 0.05 | 0.0885 | 0.0456 | 0.0370 |
| 0.10 | 0.0882 | 0.0497 | 0.0376 |
| 0.15 | 0.0871 | 0.0549 | 0.0388 |
| 0.20 | 0.0870 | 0.0602 | 0.0395 |

R2 单独（6维 Ridge）的 test RankIC 约 **0.10**（仅作记录，不参与选权重）。

## 结果

- 在“小权重”范围 0.05–0.20 内，R2 每增加一点权重，**test/滚动上升，但 valid 下降**；
- 按 valid 选权重，最佳仍是 **w_R2=0**（纯 T+K 公式）；
- 因此小规模验证的结论是：R2-Rule-LoRA 有信号（test 单独 0.10；文档级也更接近 rule 标签），但当前这版 **还不能证明 0.05–0.20 权重能改善 valid**；不改线上。

## 小规模训练的文档级结果（300 条 held-out）

| 模型 | 事件一致率 | 情绪 Pearson | 情绪 MAE |
|---|---:|---:|---:|
| R2-Rule-LoRA | 0.7500 | 0.5778 | 0.2796 |
| T-Silver-LoRA | 0.6500 | 0.5234 | 0.3861 |

## 文件

- `output/stage0_full_model/r2_tk_weighted_small.json`
- `output/stage0_full_model/text_r2_features_300.csv`
- `output/r2_rule_lora_pilot/eval_rule_test.json`
