# Pulse 阶段五 M7：条件门控（Regime-Gated M1 36角色）

| 项目 | 内容 |
|---|---|
| 模型编号 | **M7** |
| 模型 / 版本 | M7-gating：36个固定M1角色 + 小门控网络；MSE / ListNet 两版 |
| 状态 | **已运行；MSE版test强但valid负；按valid选ListNet后test回落；未冻结、不采纳** |
| 日期 / 记录者 | 2026-12-25 / DeepSeek |

## 1. 任务

M7 只训练一个**条件门控网络**，不改M1角色、不换角色特征，也不改角色内部权重：

```text
36个固定M1角色分数 s_i
        +
20个市场/状态特征 x
        ↓
GateNet(x) → softmax → 36个门控权重
        ↓
pred = Σ softmax(g_i) × s_i
```

- **专家：** M1 的36个固定角色（6 archetype ×3 timescale ×2 risk）；角色分数不训练。
- **门控输入：** 波动、趋势、RSI、新闻覆盖、KiT统计、同时点市场横截面中位数、`kit actual/proxy` 标识，共20个状态特征。
- **训练：** 只训练GateNet；两版：M7-gating-MSE（逐点MSE）和M7-gating-ListNet（按锚点日ListNet）。
- **输出：** 条件加权后的角色分数；用valid RankIC选方案，test只评估一次。
- **任务类型：** 条件门控/混合专家（Mixture-of-Experts）在固定角色分数上的轻量学习。

## 2. 数据

沿用全量65,115行/300只/218锚点；train 38,123 / valid 11,993 / test 14,999；真实K16 test 2,992行/10日。

| 数据流 | 采集方法 | 数据处理 |
|---|---|---|
| **专家分数** | M1 `votes.parquet`：36角色×65,115行；score/active | 只取active角色的score，缺失填0；不做角色训练 |
| **门控状态特征** | Stage 0/Stage 5 panel：kit_vol、d_vol、m30/h2 vol、ret20、RSI、新闻覆盖、KiT统计 | 锚点前可得；同时点市场横截面中位数；train均值/标准差标准化；clip[−8,8] |
| **标签** | `label_fwd_40bar_ret` / `label_dir` | 只用于GateNet训练/评价；不进入角色；test只最终评估 |
| **M1基线** | `aggregate.parquet` 的 `mu_swarm` | 同一test对照 |

- **数据划分：** 与M1相同时间切分；valid选择MSE/ListNet方案；test只评估；不按test选方案。
- **门控特征：** 20维状态特征，不包含标签；`kit_actual` 只表示KiT来源，不表示未来。
- **原始数据：** 不使用原始新闻/原始K线文本；专家仍是M1的36角色。

## 3. 模型结构

![Pulse 阶段五 M7 条件门控](../figures/pulse-stage5-m7-gating-architecture.png)

| 模块 | 输入 | 运算 | 输出 |
|---|---|---|---|
| **Experts** | M1 36角色 | 固定角色分数；不训练 | s ∈ R^36 |
| **GateNet** | 20维市场/状态特征 | `Linear(20→16)+LayerNorm+GELU+Linear(16→36)`；softmax | 36个门控权重 |
| **M7输出** | s与权重 | `Σ softmax(g_i) × s_i` | 条件门控分数 |
| **MSE版** | 同上 | 逐点MSE；12 epoch | M7-gating-MSE |
| **ListNet版** | 同上 | 锚点日内ListNet；rank目标；12 epoch | M7-gating-ListNet |

- **可训练参数：** 只有GateNet（输入20、隐藏16、输出36）；36角色不训练。
- **模型选择：** 两版都用同样GateNet结构、同样特征；valid RankIC选；本版选 **ListNet**。
- **输出：** 连续分数；无交易动作/仓位；不替代M1/M0线上状态。

## 4. 损失函数

- **M7-gating-MSE：** `L = MSE(pred, label_fwd_40bar_ret)`，随机mini-batch（512）。
- **M7-gating-ListNet：** 每个锚点日为一个group；以收益排名构造目标分布，最小化ListNet交叉熵。
- 无新增角色损失，无辅助重建，无标签泄漏。

## 5. 优化与训练配置

- **门控网络：** GateNet d_gate=20, hidden=16, output=36；softmax；近均匀初始化。
- **优化器：** AdamW；lr=1e-3；weight_decay=1e-3；12 epoch。
- **batch：** MSE用随机mini-batch 512；ListNet每个锚点日一步。
- **数据划分：** train 38,123拟合；valid 11,993选方案；test 14,999只读一次；actual K16子集2,992。
- **随机种子：** 20261225；CPU运行；不使用原始数据。
- **模型选择：** valid RankIC选MSE/ListNet；本版选中ListNet（valid RankIC −0.0292 vs MSE −0.0561；两者都为负）。

## 6. 评价

| 模型 | full test RankIC | full test AUC | 真实K16 RankIC | 真实K16 AUC |
|---|---:|---:|---:|---:|
| **M1 `mu_swarm`** | 0.1112 | 0.5517 | 0.1811 | 0.5814 |
| M6-continuous（参考） | 0.1170 | 0.5536 | 0.1882 | 0.5845 |
| **M7-gating-MSE（未按valid选中）** | **0.1491** | **0.5613** | **0.2239** | **0.5927** |
| **M7-gating-ListNet（valid选中）** | **0.0579** | 0.5356 | 0.0313 | 0.5239 |

- **MSE版：** test表现高于M1（full 0.1491、真实K16 0.2239），但valid RankIC为 **−0.0561**，跨期方向为负；它**没有被valid选中**。
- **ListNet版：** valid −0.0292（比MSE高），按valid规则被选中；test为0.0579/0.0313，低于M1。
- **裁判/选择：** 不能因为MSE版test高就改成选MSE；那是用test选模型。当前规则下M7最终是ListNet，不采纳。
- **AUC：** M7-MSE test AUC 0.5613/0.5927高于M1；但valid负，说明可能是测试期偶然。
- **结论：** 条件门控MSE版有test信号，但跨期不稳定；ListNet版被valid选中后test回落。M7当前不证明有效，也不建议替换M1/M6-continuous。

## 7. 限制与下一步

- **valid全负：** 两种门控方案的valid RankIC都为负；test选型不可用。
- **MSE版高test是“看过后”的结果：** 不能据此反过来选择MSE；需要滚动验证。
- **门控特征可能过拟合：** 20维状态特征+36个专家；只有train拟合；MSE test强但valid负。
- **下一步：**
  1. 对M7-MSE做walk-forward滚动验证；
  2. 门控特征降维/正则化，只保留波动、趋势、新闻覆盖等少量；
  3. 用OOF gate权重；
  4. 只有valid/滚动同时正向才继续，不按test回选。

## 附件

- **代码：** `work/deepseek/amis/stage5/m7_gating.py`。
- **结果：** `output/stage5/m7_gating/m7_results.json`；服务器 `m7_predictions.csv`。
- **架构图：** `output/model-cards-20261225/figures/pulse-stage5-m7-gating-architecture.png`。
- **对照：** M1模型卡、M6模型卡、M1 `votes.parquet` / `aggregate.parquet`。
