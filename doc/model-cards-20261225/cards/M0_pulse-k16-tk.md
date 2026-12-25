# Pulse 阶段四 K16 主融合模型卡

| 项目 | 内容 |
|---|---|
| 模型编号 | **M0** |
| 模型 / 版本 | Pulse 阶段四 K16 主融合（T LoRA + KiT K16；kit16-formula-v1-20261222；K=16、steps=4、300只） |
| 日期 / 记录者 | 2026-12-25 / DeepSeek |

## 1. 任务

- **输入：** 沪深300股票在交易日 11:30 的30分钟行情（含之前640根30分钟K线），以及同一锚点前48小时内的新闻与公告文本。
- **输出：** 未来40根30分钟K线（约5个交易日）的收益方向融合评分 \(P_{\text{fusion}}\in(0,1)\)；越高表示越偏多，越低表示越偏空。另给出在验证集上拟合的校准概率 \(p_{\text{calibrated}}\)。该输出是模型评分，不是已实现收益，也不是交易指令。
- **模型：** T 支路为 Qwen2.5-7B QLoRA 文本结构化模型及其窗口聚合，K 支路为冻结的 KiT 30分钟路径生成模型；两路按固定系数公式融合得到 \(P_{\text{fusion}}\)，再做 Platt 校准。
- **任务类型：** 有监督多模态排序评分。
- **目标：** 估计锚点后未来40根30分钟bar的收益排序与方向。
- **评价指标：**
  - **RankIC：** 每个锚点日内对300只股票计算评分与未来40bar收益的 Spearman 相关，再对日期等权平均；范围−1到1，越高越好。
  - **AUC：** 评分对 `label_dir`（未来40bar收益是否为正）的 ROC AUC；0.5为随机，越高越好。
  - **方向准确率：** 以评分0.5为多空分界，预测方向与 `label_dir` 相同的比例；越高越好。
  - **Brier score：** 校准概率与 `label_dir` 的均方误差；越低越好。

## 2. 数据

数据集为2026年沪深300（300只股票）的30分钟多模态研究数据；文本来自东方财富新闻与巨潮公告；KiT 使用官方30分钟模型 `step_market_284M` 的输入格式。锚点日为2026-04-02至2026-12-07内的交易日，采用5个交易日非重叠抽样，共33个锚点窗口、9,252行。

| 数据流 | 采集方法 | 数据处理 |
|---|---|---|
| **30分钟行情（K输入）** | 沪深300 300只A股真实30分钟K线；每个锚点取11:30；5个交易日非重叠抽样；187只原生 KiT instrument；113只用 raw 30m parquet fallback | 只取锚点时刻及以前的数据。锚点后40根用于生成标签，不进入模型输入。113只 fallback 使用 unknown instrument（`vocab_index=0`、`sector=0`）。 |
| **新闻公告（T输入）** | 东方财富新闻70,170条 + 巨潮公告14,119条，共84,289条；发布时间/可用时间在2026年内；采集时间为2026-12-18前后 | 按 `available_at` 对齐；只取锚点前48小时内且 `relevance_score≥0.45` 的文本；标题去重。 |
| **T 银标（训练用）** | Qwen2.5-14B-Instruct 4-bit 教师按 teacher-v3 生成3,000条银标；按时间划分为2,400/300/300条 | 仅用于 T 的 LoRA 训练与验证。 |
| **标签** | 每个锚点后40根30分钟bar（约5个交易日）的收盘价相对锚点价收益；`label_fwd_40bar_ret`；`label_dir` 为该收益是否大于0 | 只使用锚点后的实际行情；与输入特征严格按锚点时间分开。 |

- **数据划分：** 按时间顺序划分为 train 15个窗口/3,876行、valid 8个窗口/2,384行、test 10个窗口/2,992行；5日非重叠，不随机打乱。共33个窗口、300只股票、9,252行；test窗口为2026-09-28至2026-12-07。
- **标准化：** 公式版不对输入特征做 z-score；`vol_gate` 的分母使用训练集 `kit_realized_vol` 中位数；Platt 校准的斜率和截距只用 valid 拟合。对照 Ridge 的标准化统计量只用训练集拟合。

## 3. 模型结构

本卡模型是 **T+K 公式版**。T 提供窗口聚合的文本特征，K 提供16条未来路径的统计；两者按课件公式融合。训练只发生在 T 的 LoRA；KiT 权重冻结，融合公式系数固定。R 规则文本的历史 R+T+K 基线与 19维后融合 Ridge/HGB 是独立对照，不进入本卡模型。

![Pulse 阶段四 K16 T+K 主融合架构](../figures/pulse-k16-tk-architecture.png)

### 3.1 主模型：T LoRA + KiT K16 公式融合

| 模块 | 输入 | 运算 | 输出 |
|---|---|---|---|
| **T 文档量化（Qwen2.5-7B LoRA）** | 单篇新闻/公告的标题与正文（clean_content）；按 student-v1 模板组成对话 | 训练：Qwen2.5-7B-Instruct 4-bit NF4，LoRA r=16、α=32、dropout=0.05（注意力/MLP投影）；推理：合并LoRA后的bf16权重，参数冻结 | 每篇文本的6字段：`event_type`、`polarity_score`、`impact_intensity`、`confidence`、`half_life_hours`、`evidence_span` |
| **T 窗口聚合** | 锚点前48小时内通过相关性过滤和去重的文档及其6字段；每文档影响强度、置信度、半衰期和距锚点小时数 | 文档权重 \(w_i=\text{impact}_i\cdot\text{confidence}_i\cdot 2^{-\Delta h_i/\text{half\_life}_i}\)；按权重求极性均值、影响均值、极性加权标准差、偏多比例与模型覆盖权重占比 | 6维：`S_ext_model`、`I_ext_model`、`D_ext_model`、`text_n_model`、`bull_ratio_model`、`text_model_coverage` |
| **KiT 路径生成** | 锚点前640根30分钟K线；K=16、steps=4 | 冻结的 `step_market_284M` 生成16条未来40根bar的路径 | 16条未来路径 |
| **KiT 路径统计** | 16×40条未来路径 | 均值、标准差、上涨路径占比、分位数、逐bar实现波动 | `kit_ret_mean`、`kit_ret_std`、`kit_p_up`、`kit_q05/q25/q50/q75/q95`、`kit_realized_vol`；公式只使用 `μ_ret`、`σ_vol`、`P_up` |
| **Z_in 与 Z_ext** | K：`μ_ret`、`σ_vol`、`P_up`；T：`S_ext_model`、`I_ext_model`、`D_ext_model` | \(Z_{\text{in}}=1.5\mu_{\text{ret}}/(\sigma_{\text{vol}}\sqrt{40})+2.0(P_{\text{up}}-0.5)\)；\(Z_{\text{ext}}=0.8S_{\text{ext}}I_{\text{ext}}/(1+D_{\text{ext}})\) | 两个实数分数 |
| **波动门控与融合** | `Z_in`、`Z_ext`、`σ_vol` | \(vol\_gate=1/(1+\max(0,\sigma_{\text{vol}}/\operatorname{median}_{train}(\sigma_{\text{vol}})-1))\)；\(P_{\text{fusion}}=\mathrm{sigmoid}(vol\_gate\cdot(Z_{\text{in}}+Z_{\text{ext}}))\) | \(P_{\text{fusion}}\in(0,1)\) |
| **Platt 校准** | \(P_{\text{fusion}}\) 的 logit 与 valid 的 `label_dir` | 一维逻辑回归拟合；`coef=0.2186`、`intercept=-0.0943` | \(p_{\text{calibrated}}\in(0,1)\) |

- **可训练参数：** Qwen2.5-7B-Instruct 基座冻结（4-bit NF4）；LoRA 可训练参数40,370,176（LoRA r=16、α=32）；KiT `step_market_284M` 冻结；融合公式无参数；Platt 校准有斜率、截距2个拟合参数。
- **模型输出：** 每个锚点输出 `P_fusion` 与 `p_calibrated` 两个0到1之间的评分；`P_fusion` 越高越偏多。方向只按评分相对0.5的位置解释；该分数不等于未来收益，也不是交易信号。

### 3.2 对照模型

- **R+T+K 等权 rank 融合（冻结基线）：** R 用 rule-v1 的18维 R-only A 特征（7个基础聚合 + 10类事件占比 + 事件熵），T 用上述6维文本特征，K 用K=8、7个基础路径统计；三路分别用Ridge拟合，按锚点日取 rank 百分位，再做等权平均；覆盖187只原生KiT股票、5,798行。仅作历史基线。
- **f_in/f_ext 后融合（300只、K=16）：** 19维特征，其中 f_in 14维为KiT路径统计、q分位、跳空、成交量与短期收益等，f_ext 5维为文本S/I/D、文本条数与覆盖；分别用 Ridge（alpha在valid选）和 HistGradientBoosting 训练。与主模型使用同一批 300只/K16 样本。

## 4. 损失函数

T 的 QLoRA 只在助手目标的 JSON token 上计算下一词交叉熵；融合公式和 KiT 不反向传播。

\[
\mathcal{L}_{\mathrm{CE}}=-\frac{1}{|\mathcal{Y}|}\sum_{t\in\mathcal{Y}}\log p_\theta(y_t\mid y_{<t},x)
\]

| 项 | 定义 | 作用 |
|---|---|---|
| \(\mathcal{L}_{\mathrm{CE}}\) | \(\mathcal{Y}\) 为一条训练样本中6个目标字段组成的JSON答案 token 序列；\(x\) 为包含标题、正文与提示词的输入；prompt token 的标签设为−100，只在答案 token 上计损失 | 使 Qwen2.5-7B LoRA 学会按时间、极性、影响、置信度、半衰期和证据字段输出结构化标签 |
| 校准项 | 在 valid 上对 \(P_{\text{fusion}}\) 的logit和 `label_dir` 做二分类逻辑回归，最小化二元交叉熵；L2强度C=1.0 | 仅调整概率尺度与Brier误差，不改变评分排序，不参与 T 或 K 的训练 |

损失没有额外的标签平滑、对比损失或蒸馏损失；KiT 与公式无训练损失。

## 5. 优化与训练配置

- **训练方式：** 只微调 T 的 LoRA；Qwen2.5-7B-Instruct 基座以4-bit NF4量化并冻结；KiT `step_market_284M` 与融合系数不训练。
- **优化器 / 学习率：** AdamW；初始 lr=2×10⁻⁴；weight_decay=0.01；β为PyTorch AdamW默认值；梯度全局L2范数裁剪1.0。
- **学习率计划 / warmup：** cosine schedule，warmup_ratio=0.03；总步数450。
- **batch size / steps / epochs / 早停：** 每设备batch=1；梯度累积16；3个epoch，每个epoch 150步，共450步；按 valid loss 保存每轮最优 adapter，无早停；最佳 valid loss=0.070502（第3个epoch）。
- **初始化：** Qwen2.5-7B-Instruct 预训练权重 + 新 LoRA adapter；LoRA r=16、α=32、dropout=0.05。无额外随机初始化主干。
- **正则化 / 数值设置：** LoRA dropout=0.05；weight_decay=0.01；最大梯度范数1.0；训练序列最大长度1024；BF16/4-bit NF4；无数据增强；无标签平滑。
- **随机种子 / 重复：** seed=42；单次训练。
- **计算环境：** 1张 NVIDIA RTX 4090 24GB（GPU3）训练 T；训练约44.8分钟（2,686秒）；峰值显存23.06GB。全量文本推理用vLLM，84,289条约44.6分钟，0错误。
- **推理与校准：** KiT 用 K=16、steps=4 生成路径；vol_gate 的 `median_train(σ_vol)` 只从训练集计算；Platt 在 valid 上拟合 `coef=0.2186`、`intercept=-0.0943`，test 不参与拟合。

## 6. 评价

| 模型 / 方法 | 实际送入模型 / 读出的特征 | valid RankIC ↑ | test RankIC ↑ | 全窗滚动 RankIC ↑ | test AUC ↑ | test 方向准确率 ↑ | test Brier ↓ |
|---|---|---:|---:|---:|---:|---:|---:|
| f_in/f_ext Ridge | f_in 14维 KiT/盘面统计 + f_ext 5维文本；Ridge；alpha=0.01 | −0.0188 | 0.0538 | −0.0098 | 0.5070 | — | — |
| f_in/f_ext HGB | 同上19维；HistGradientBoosting | — | −0.0997 | −0.0879 | 0.4779 | — | — |
| R+T+K 等权 rank（187只/K8，历史基线） | R 18维、T 6维、K 7维；三路Ridge后按日rank等权；187只 | 0.0160 | 0.1435 | 0.0097 | 0.5624 | — | — |
| **T+K 公式版（本卡模型）** | T 6维窗口聚合（`S/I/D`等）；K16 的 `μ_ret`、`σ_vol`、`P_up`；固定系数公式 | **0.0887** | **0.0411** | **0.0358** | **0.5784** | **0.5675** | **0.2746 → 0.2426** |

valid 8窗/2,384行、test 10窗/2,992行；全窗滚动21窗/6,268行覆盖 valid 与 test（非独立留出；仅 test 前3折/9窗的公式 RankIC 为 −0.0409）；test Brier 列为本卡模型的原始值→valid 拟合 Platt 后的校准值；187只/K8 基线与300只主模型样本不同，仅作历史参照。

## 附件

- **代码：** `work/deepseek/amis`，提交 `b1ac3be`；训练入口 `scripts/stage1_train_lora.py`，全量文本推理 `scripts/stage1_full_infer_vllm.py`，300只/K16 公式与评价 `scripts/stage0_full_route1_300.py`。
- **数据：** 服务器 `/cold_disk/gaolinfei/pulse-stock/data/stage0_full/dataset_model/`（`stage0_samples.csv`、`kit_stats_k16q25_300.csv` 及文本特征文件）；LoRA 银标 `/cold_disk/gaolinfei/pulse-stock/data/stage1/qwen14b/silver/silver_dataset.jsonl`；本地指标副本 `output/stage0_full_model/`。
- **权重：** Qwen2.5-7B-Instruct LoRA adapter `/cold_disk/gaolinfei/pulse-stock/data/stage1/qwen14b/lora_qwen7b/best_adapter`；合并推理权重 `/cold_disk/gaolinfei/pulse-stock/models/Qwen2.5-7B-Instruct-lora-silver-merged`；KiT 官方权重 `step_market_284M`。
- **配置 / 指标 / 日志：** `output/stage1_lora/training_summary.json`、`output/stage0_full_model/step4_full_route1_300.json`、`output/stage0_full_model/kit_stats_summary.json`；服务器训练日志 `/cold_disk/gaolinfei/pulse-stock/logs/lora_train.log`。
- **架构图：** `output/model-cards-20261225/figures/pulse-k16-tk-architecture.png`。
- **报告：** `output/phase4_final_report.pdf`、`output/phase4_teacher_report.pdf`；R2-Rule-LoRA 候选实验记录 `output/r2-rule-lora-big-report.md`。
