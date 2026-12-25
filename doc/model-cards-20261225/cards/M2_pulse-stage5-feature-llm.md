# Pulse 阶段五 M2：特征前置的 Qwen LoRA 预测模型卡

| 项目 | 内容 |
|---|---|
| 模型编号 | **M2** |
| 模型 / 版本 | M2 feature-first QLoRA；Qwen2.5-7B，读15个结构化特征，输出0/1方向 |
| 日期 / 记录者 | 2026-12-25 / DeepSeek |

## 1. 任务

- **输入：** 一个股票-锚点的结构化特征卡：M0 的 `P_fusion`（0–1）和14个锚点日截面 z 特征（KiT K16/代理统计、LoRA文本的 S/I/D 与覆盖、30分钟和日线行情）。**不输入原始新闻正文、M1角色票或标签。**
- **输出：** 未来40根30分钟bar收益是否为正的二元预测 `0/1`，以及模型输出的 `p_up`（下一token的概率落在 `1` 的相对概率，不是校准后的上涨概率）。
- **模型：** Qwen2.5-7B-Instruct 4-bit QLoRA 在约310-token的结构化特征卡上做二分类文本生成，取答案位置 `0/1` 的 logits 做概率归一化。
- **任务类型：** 有监督二元分类（通过因果语言模型的答案 token 预测）。
- **目标：** 预测锚点后40根30分钟bar收益方向，并检验“先提取特征、再交给大模型”是否能从特征中学到可用的排序信号。
- **评价指标：**
  - **AUC：** `p_up` 对 `label_dir` 的 ROC AUC；0.5为随机。
  - **方向准确率：** `p_up>0.5` 的预测方向与 `label_dir` 一致的比例。
  - **RankIC：** 每个锚点日 `p_up` 与未来40bar收益的 Spearman 相关，对日期等权平均。
  - **valid loss：** 只对答案 token 的交叉熵；仅用于训练/选最佳epoch。

## 2. 数据

沿用阶段4/阶段5的2026年沪深300数据：300只、218个11:30锚点日、65,115行；标签为 `label_fwd_40bar_ret`/`label_dir`。M2不使用原始文本，输入特征全部在锚点前提取。

| 数据流 | 采集方法 | 数据处理 |
|---|---|---|
| **训练/验证样本** | 从阶段0/阶段5 `train`/`valid` 中随机抽样；seed=20261225 | train 4,000条；valid 1,000条；随机抽样，不改变时间顺序；不把 test 放入训练 |
| **测试样本** | 阶段5 test 中有真实KiT K16的10个锚点日：2,992行 | 只在最终评估使用；不用于选epoch或阈值 |
| **特征卡（15项）** | 阶段5 panel 的锚点前特征 | 1个 `M0 P_fusion`；14个按锚点日截面 rank 标准化的 z 特征：`kit_ret_mean`、`kit_p_up`、`kit_realized_vol`、`kit_q25`、`kit_q75`、`S_ext_model`、`I_ext_model`、`D_ext_model`、`text_model_coverage`、`text_n_model`、`m30_ret_5bar`、`m30_vol_20bar`、`m30_rsi12`、`d_ret_20d` |
| **标签** | 锚点后40根30分钟bar收益方向 `label_dir` | 训练答案为 `1`（收益>0）或 `0`（否则）；测试用于AUC/RankIC/方向准确率 |

- **数据划分：** 训练抽样4,000条来自train 38,123行；验证抽样1,000条来自valid 11,993行；测试使用test中真实K16的2,992行（2,992行/10个锚点日）。test 不参与训练、epoch选择或阈值选择。
- **K16实际覆盖：** 4,000条train抽样中仅426条为真实K16（其余3,574条为显式日线代理）；真实K16的train子集很小，这是本版M2训练数据的一个限制。
- **标准化：** 14个数值特征按 `anchor_date` 做横截面 `rank_pct` 标准化为 `2·rank_pct−1`，缺失填0；`M0 P_fusion` 保留0–1原始值。M2没有对原始文本做新的tokenizer特征提取，所有输入都是已提取好的数值特征。

## 3. 模型结构

M2 与 M1 共用同一套锚点前的特征提取资产（T文本、KiT、行情和M0公式），但不使用M1的36角色票。M2先提取特征，再让Qwen2.5-7B LoRA读特征卡并预测方向。

![Pulse 阶段五 M2 特征前置Qwen LoRA架构](../figures/pulse-stage5-m2-architecture.png)

| 模块 | 输入 | 运算 | 输出 |
|---|---|---|---|
| **特征卡构造** | M0 P_fusion + 14个截面 z 特征 | 按固定顺序加英文/数字标签；`P_fusion` 保留4位小数，z保留3位小数；提示词约310 tokens；不包含原文/标签/M1票 | 结构化提示词 |
| **Qwen2.5-7B-Instruct（基座）** | 提示词 | 4-bit NF4量化、冻结；Qwen聊天模板；最大长度512 | 生成答案的 logits |
| **M2 QLoRA adapter** | 基座隐藏状态 | LoRA r=16、α=32、dropout=0.05，作用于 `q/k/v/o/gate/up/down` 投影；40,370,176可训练参数 | 调整后的答案 token 分布 |
| **答案头（生成式）** | 提示词最后一个位置的 logits | 取 token `0` 与 `1` 的 logits，\(p_{up}=\exp(l_1)/(\exp(l_0)+\exp(l_1))\) | `p_up`∈(0,1)，二元方向 `1` if >0.5 |
| **损失/训练** | 训练样本的答案 `0/1` token | 标准自回归交叉熵；只在答案 token 上计损失 | LoRA参数 |

- **可训练参数：** 40,370,176（Qwen2.5-7B LoRA参数）；基座4-bit冻结。
- **模型输出：** 每个股票-锚点一个 `p_up` 和二元方向。`p_up` 是模型对该token的归一化概率，不是经过Platt校准的上涨概率；本卡不使用M1的规则门控或动作。
- **对照模型：** M0 `P_fusion`（阶段4 K16 T+K公式）和M1 36角色等权Swarm；对照使用相同的 test actual-K16 子集（2,992行/10日）。M0/M1结果来自已有的阶段4/5评估，不再调参。

## 4. 损失函数

\[
\mathcal{L}_{\mathrm{CE}}=-\sum_{t\in\mathcal{Y}}\log p_\theta(y_t\mid y_{<t},x)
\]

| 项 | 定义 | 作用 |
|---|---|---|
| 答案token交叉熵 | 输入为特征卡提示词 \(x\)，目标 \(\mathcal{Y}\) 是答案 `0` 或 `1` 的token；只对答案token计损失，提示词token标签为−100 | 让Qwen2.5-7B LoRA学习从结构化特征输出未来40bar的二元方向 |
| 无其他项 | 无类别权重、无标签平滑、无对比损失、无辅助损失 | — |

M2没有校准损失；`p_up` 只用于排序/AUC评价。M1的规则门控与仓位规则不在M2中。

## 5. 优化与训练配置

- **训练方式：** QLoRA SFT；仅训练LoRA；Qwen2.5-7B-Instruct基座4-bit NF4冻结；输入是约310-token特征卡，输出是单个答案token `0/1`。
- **优化器 / 学习率：** AdamW；lr=2×10⁻⁴；weight_decay=0.01；梯度L2裁剪1.0；无β自定义（PyTorch默认）。
- **学习率计划 / warmup：** cosine，warmup_ratio=0.03；总optimizer步数=250（1个epoch，每16个microbatch更新一次）。
- **batch size / steps / epochs / 早停：** per-device batch=1，gradient accumulation=16，4,000训练样本，1个epoch=250 optimizer steps；无早停；保存当轮最佳adapter。**第二轮续训因GPU0 CUDA launch failure中断，未形成第二epoch检查点；M2当前结果仅使用epoch1。**
- **初始化：** Qwen2.5-7B-Instruct预训练权重 + LoRA；r=16、α=32、dropout=0.05；seed=20261225。
- **正则化 / 数值设置：** LoRA dropout=0.05；gradient checkpointing；4-bit NF4、bfloat16计算；max_length=512；无数据增强；无标签平滑。
- **随机种子 / 重复：** seed=20261225；训练样本抽样与bootstrap（若有）同种子；单次训练。
- **计算环境：** 1张 NVIDIA RTX 4090 24GB（GPU0）；epoch1约2,648秒（约44.1分钟）；valid loss 0.69050；第二轮尝试未完成。

## 6. 评价

**在同一批 test actual-K16（2,992行/10个锚点日）上：**

| 模型 / 方法 | 实际送入模型 / 读出的特征 | test RankIC ↑ | test AUC ↑ | test 方向准确率 ↑ |
|---|---|---:|---:|---:|
| M0 公式 P_fusion（阶段4） | T 6维文本 + K16 μ/σ/P_up；固定公式 | 0.0411 | 0.5784 | 0.5675 |
| M1 等权 Swarm（阶段5） | 36角色等权；`mu_swarm` | 0.1811 | 0.5814 | 0.5558 |
| **M2 特征前置 QLoRA** | M0 P_fusion + 14个z特征；Qwen2.5-7B LoRA；`p_up` | **0.0031** | **0.5030** | **0.5421** |

M2 的1000条valid样本：AUC 0.4798、RankIC −0.0236、方向准确率 0.5510；epoch1 valid loss 0.6905。M2没有在valid或test上超过随机；没有证据表明这次“先提取特征再让Qwen LoRA预测”学出了可用的排序信号。

评价协议：M2只用1个epoch的4,000条train、1,000条valid随机子样本；test actual-K16 2,992行只在最终评估一次；M0/M1使用同一test子集；M2未做组合回测（同一test子集仅有10个锚点日），因此无可比回测收益。

**特征审计（回应“特征是否真的提取到了”）：** 14个z特征的标准差约0.33–0.58，非零，不是空特征；test actual上单特征有信号，例如 `m30_ret_5bar_z` RankIC 0.1864 / AUC 0.5913、`m30_vol_20bar_z` −0.2806 / 0.3818、`m30_rsi12_z` 0.1345 / 0.5624；但方向在 train/valid/test 之间多次反转。用同样15个特征做简单 Logistic 探针，valid 1,000样本 AUC 0.4516 / RankIC −0.0527，test actual AUC 0.5281 / RankIC 0.1042；因此特征里有信号但极不稳定，M2的 test AUC 0.5030 / RankIC 0.0031 更准确地说明这版 QLoRA 没学好，而不是“输入全是零”。完整逐特征审计见 `output/stage5/m2/feature_audit.json`。

## 附件

- **代码：** `work/deepseek/amis/stage5/m2_train.py`、`m2_infer.py`、`m2_compare.py`（提交 `75025e8` 之后的 M2 补充提交）。
- **数据 / 特征：** 服务器 `/cold_disk/gaolinfei/pulse-stock/data/stage0_full/dataset_model/stage0_samples.csv`；训练/验证抽样 seed=20261225；test actual 2,992行。
- **权重：** `/cold_disk/gaolinfei/pulse-stock/data/stage5/m2/epoch1_adapter`（epoch1 LoRA）；`best_adapter` 为同轮保存的最佳adapter。
- **指标 / 预测：** `output/stage5/m2/m2_compare.json`、`m2_eval_metrics.json`、`feature_audit.json`、`m2_test_actual_predictions.parquet`、`m2_valid_predictions.parquet`、`m2_train_epoch1.log`。
- **架构图：** `output/model-cards-20261225/figures/pulse-stage5-m2-architecture.png`。
