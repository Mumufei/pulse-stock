# N0-v0：N0-1 特征提取器 + N0-2 K线还原器

> 2026-12-25 · 服务器 CPU 运行 · 离线研究 · 不改线上 · 代码：`stage5/n0_v0.py`

## 目标

按用户定义把 N0 拆成两块：

- **N0-1**：特征提取器（Encoder），多模态早期融合，输出 64 维潜在特征 `z`；
- **N0-2**：还原器（Decoder），**只接收 z**，还原被遮住的 K 线；
- 训练结束后**只保留 N0-1**，N0-2 丢弃。

本版先回答两个问题：

1. N0-1 有没有提取到信息？（masked Kline reconstruction）
2. 冻结 N0-1 的 64 维特征有没有未来收益信号？（linear probe）

## 设计

- **样本：** 300只股票 × 218个11:30锚点；能用 40 根 K 线的样本 65,107/65,115。
- **时间划分：** train 38,115 / valid 11,993 / test 14,999；N0 只用 train/valid；test 不参与训练与选模型。
- **K 线序列：** 每个锚点前 40 根 30 分钟 K 线，每根3维（收益率、振幅、log成交量）。
- **mask：** 遮住最近 8 根（11:30 锚点前最后4小时），N0-1 只能看到前32根 + 87维结构化特征，N0-2 还原这8根。
- **87维特征：** R18 + T6 + K9 + 行情/2H/30M/日线53 + M0 P_fusion1；锚点前提取，标签不进入 N0。
- **N0-1：** 87维特征投影到16维后，在40个时间步上与 K线/mask 通道做早期融合，接 GRU(64)，输出 z=64。
- **N0-2：** 只输入 z，MLP 输出 8×3 的还原值；不接收原始 K 线。
- **训练：** masked MSE；train 拟合，valid 选 epoch，10 epochs，CPU，seed=20261225。
- **验收 probe：** 冻结 N0-1；真实 K16 的 train/valid/test 上训练 Ridge 线性探针预测未来40根30分钟bar收益；Ridge alpha 只用 valid RankIC 选。

## 还原结果（masked 8 bars，标准化 MSE / R²）

R² 以训练集均值预测为 0 基线。

| 模型 | train R² | valid R² | test actual R² |
|---|---:|---:|---:|
| **N0-v0 all（K线+87维）** | 0.8127 | **0.8312** | **0.7553** |
| N0-v0 Kline-only（只给K线） | 0.5183 | 0.6141 | 0.3920 |

**还原测试说明：** 全信息 N0-1 比只用 K 线明显更能还原被遮住的 K 线（test actual R² 0.7553 vs 0.3920）。这说明文本/T/R/K/行情等特征确实提供了额外信息，N0-1 不是空提取器；但这是“历史信息保留”，不是“未来收益预测”。

## 冻结线性 probe（同一真实 K16 test：2,992行/10日）

Ridge 线性探针；标签只用于 probe，不用于 N0 训练。

| 特征 | valid RankIC | test RankIC | test AUC |
|---|---:|---:|---:|
| **N0-1 all z（64维）** | −0.0826 | **0.0178** | **0.5016** |
| N0-1 Kline-only z | −0.0419 | −0.0392 | 0.4906 |
| 原始87维特征 Ridge | 0.0059 | 0.0084 | 0.4986 |
| M0 公式 P_fusion | 0.0887 | 0.0411 | 0.5784 |
| M1 等权 Swarm | — | 0.1811 | 0.5814 |

## 结论

- **信息保留：通过。** N0-1 提取的 z 能高保真还原被遮住的 K 线；全模态明显好于 K线-only。
- **未来收益：未通过。** 冻结 N0-1 后，test RankIC 0.0178、AUC 0.5016，基本等于随机；valid RankIC −0.0826。没有超过原始特征、M0 或 M1。
- **解释：** N0-v0 学到的是“还原历史 K 线”的表示，不是“预测未来 40bar 收益”的表示。masked reconstruction 只保证信息保留，不保证预测有效性；这正好验证了之前提出的风险。
- **限制：** 单次训练、小 GRU、64维 z、10 epochs、只遮最近8根、只使用 65,107 条样本；N0-1 的 predictive validity 还需要在下一步通过更强的 N0 或带未来约束的预训练来检验。

## 文件

- 代码：`work/deepseek/amis/stage5/n0_v0.py`
- 指标：`output/stage5/n0_v0/results.json`（10 epoch 主结果）、`results_epochs3.json`（3 epoch 对照）
- 权重：`output/stage5/n0_v0/all.pt`、`kline_only.pt`
- z 特征：`output/stage5/n0_v0/z_all.npz`、`z_kline_only.npz`
- 元数据/序列：`meta.csv`、`sequences.npz`
