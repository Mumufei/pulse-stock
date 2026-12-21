# 只给 R 加事件构成：结果

> 日期：2026-12-21｜样本：187 只 × 5 日非重叠，train 2,433 / valid 1,496 / test 1,869
> 口径：base 模型 train-only，valid 选 alpha，test 不参与；R+T+K 等权 rank 融合。

## 1. 特征变化

| 版本 | R | T | K |
|---|---:|---:|---:|
| base | 7 | 6 | 7 |
| A_full | 18 | 17 | 11 |
| **A_R_only** | **18** | **6** | **7** |

A_R_only 只给 R 增加：
- 10 类规则事件占比
- 事件熵

T 和 K 完全保持原样。

## 2. 单模态结果

| 模态 | base test | A_R_only test | 变化 |
|---|---:|---:|---:|
| R | 0.1105 | **0.1258** | +0.0153 |
| T | 0.0812 | 0.0812 | 不变 |
| K | 0.1043 | 0.1043 | 不变 |

只有 R 变化，且 R 的 test 确实提高。

## 3. 等权融合结果

| 版本 | valid | test |
|---|---:|---:|
| base R+T+K | 0.0138 | 0.1329 |
| A_full R+T+K | 0.0095 | 0.1463 |
| **A_R_only R+T+K** | **0.0160** | **0.1435** |

解释：

- A_R_only **valid 和 test 都高于 base**；
- A_full test 更高一点，但 valid 更低；A_R_only 更均衡；
- A_R_only 的 test 0.1435 也高于 A_full 的 valid-only 取舍。

## 4. 当前建议

- 目前最均衡的版本是 **A_R_only + R+T+K 等权**；
- 不再给 T/K 加特征，避免无效维度和过拟合；
- B gate 和 C OOF 权重在这轮没有稳定增益，暂不加入；
- 仍需滚动验证 + 更多 test 窗口；不能上线。

## 5. 文件

- 指标：`output/stage0_full_model/r_only_a.json`
- 脚本：`work/deepseek/amis/scripts/stage0_r_only_a.py`
