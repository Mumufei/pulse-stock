# 三阶段特征提取 / 融合实验

> 日期：2026-12-21｜样本：187 只股票 × 5 日非重叠，train 2,433 / valid 1,496 / test 1,869
> 目标：按“模态内压缩 → 模态融合 → 融合后特征提取”的顺序试一版，并做消融。

## 1. 三阶段结构（我选的最佳结构）

```text
Stage 1  模态内压缩
  市场 43 维 ──PCA──> 6 维
  规则文本 7 维 ──PCA──> 3 维
  模型文本 6 维 ──PCA──> 3 维
  KiT 统计 7 维 ──PCA──> 3 维

Stage 2  模态融合
  每个模态 3–6 维 ──线性投影──> 8 维
  市场 6 维 ──gate/softmax──> 4 个模态权重
  融合向量 = Σ(权重 × 模态向量)，8 维

Stage 3  融合后特征提取
  8 维 ──MLP 16 维隐层──> 8 维融合特征 ──线性头──> 预测
```

- 所有 PCA / 标准化只在 train 上拟合；
- 训练 5 个 seed；每个 seed 用 valid MSE 早停；
- 预测为 5 个 seed 的平均；
- 完全不用 test 选模型。

## 2. 消融结果

| 变体 | 模态压缩 | 融合 | 融合后提取 | valid RankIC | test RankIC |
|---|---|---:|---:|---:|---:|
| **full_pca_gate_post** | PCA | gate | MLP | **0.0382** | **0.0701** |
| pca_gate_linear | PCA | gate | 无 | −0.0287 | 0.0059 |
| pca_concat_post | PCA | concat | MLP | −0.0798 | 0.0074 |
| pca_concat_linear | PCA | concat | 无 | −0.0384 | 0.0096 |
| raw_gate_post | 无 | gate | MLP | −0.1187 | 0.0427 |
| raw_gate_linear | 无 | gate | 无 | −0.0540 | 0.0165 |

结论：

1. **完整三阶段最好**：valid 0.0382、test 0.0701。
2. **去掉模态内压缩**（raw_gate_post）：test 降到 0.0427；
3. **去掉模态融合门控**（pca_concat_post）：test 降到 0.0074；
4. **去掉融合后提取**（pca_gate_linear）：test 降到 0.0059；
5. 三个环节都有贡献，尤其 gate 和 post extraction 很明显。

## 3. 和之前方案的对比

| 方案 | valid RankIC | test RankIC |
|---|---:|---:|
| 当前方案一最终：Ridge + 市场/模型文本拼接 | 0.0599 | −0.1446 |
| 四模态直接拼接 | 0.0442 | −0.1404 |
| 决策层 rank 融合 R+T+K | 0.0138 | 0.1121 |
| **三阶段 full** | **0.0382** | **0.0701** |

三阶段 full 的 test 比当前拼接版好很多，但：

- 5 个 seed 的 test RankIC 分别约 −0.003、+0.046、+0.102、−0.027、+0.058，均值约 **+0.0353**，不算稳定；
- 方向准确率 44.9%、AUC 约 0.501，说明它主要改善的是截面排序，不是一个校准过的涨跌判断；
- test 仍是 10 个窗口，不能据此直接上线。

## 4. 结论

- **三阶段架构比“直接拼接”更合理，当前完整版是这组消融里最好的候选。**
- 但改动后 test 的绝对值仍然不高，且 seed 间有波动；不能把它当稳定策略。
- 目前更适合作为**下一版方案一的候选架构**，还需要：
  - 滚动外层验证；
  - 检查市场 gate 在 test 上是否稳定；
  - 给 full 版本补偏差/MAE/区间覆盖快照；
  - 再决定是否替换当前最终模型。

## 5. 文件

- 指标：`output/stage0_full_model/three_stage_ablation.json`
- 脚本：`work/deepseek/amis/scripts/stage0_three_stage_fusion.py`
- 当前方案一最终报告：`docs/route1-final-report.md`
