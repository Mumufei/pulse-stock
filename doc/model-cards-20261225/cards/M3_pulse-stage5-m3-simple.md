# Pulse 阶段五 M3-simple 全特征上限模型卡

| 项目 | 内容 |
|---|---|
| 模型编号 | **M3** |
| 模型 / 版本 | M3-simple-all：87维结构化特征 → Ridge（alpha=10）；真实K16上限测试 |
| 日期 / 记录者 | 2026-12-25 / DeepSeek |

## 1. 任务

- **输入：** 同一股票-锚点已提取的87维特征：R规则文本18维、T LoRA文本6维、K KiT统计9维、行情/2H/30M/日线53维、M0 P_fusion 1维。
- **输出：** 未来40根30分钟bar收益的连续回归分数；分数越高表示模型越偏多，不是概率，也不是实际收益。
- **模型：** 87维特征填充缺失、按训练集做z标准化后，接Ridge回归（alpha=10）。
- **任务类型：** 有监督连续回归（跨日横截面排序评估）。
- **目标：** 对未来40根30分钟bar的收益做横截面排序，并估计当前已提取特征的简单模型性能上限。
- **评价指标：**
  - **RankIC：** 每个锚点日内回归分数与未来40bar收益的 Spearman 相关，再对日期等权平均；越高越好。
  - **AUC：** 回归分数对 `label_dir` 的 ROC AUC；0.5为随机。
  - **方向准确率：** 分数>0与 `label_dir` 相同的比例。

## 2. 数据

使用2026年沪深300的真实KiT K16样本：300只股票、33个11:30锚点日、9,252行；只使用 `kit_source=actual` 的行，不用日线代理。时间切分：train 15日/3,876行、valid 8日/2,384行、test 10日/2,992行。

| 数据流 | 采集方法 | 数据处理 |
|---|---|---|
| **特征主表** | Stage 5 `stage0_samples.csv` + K16统计 + 事件特征；只取实际K16（33日/9,252行） | 30分钟行情、日线、2小时重采样、48小时文本窗口；按锚点日截面标准化；**标签不进特征** |
| **R 规则文本（18维）** | rule-v1 规则量化；7个基础聚合 + 10类事件占比 + 事件熵 | 只取锚点前48h、available_at≤anchor的文本 |
| **T LoRA 文本（6维）** | Qwen2.5-7B LoRA 对84,289条文本的S/I/D、text_n、bull_ratio、coverage | 只取48h窗口内的历史文本 |
| **K KiT统计（9维）** | 官方 `step_market_284M` K=16、steps=4；mean/std/P_up/q05/q25/q50/q75/q95/realized_vol | 每个锚点前长度640根30m；33个锚点日有真实K16 |
| **行情/2H/30M/日线（53维）** | 300只A股真实行情；30m、2h、daily、intraday | 锚点及以前数据；2h由30m重采样；不做未来回填 |
| **M0 P_fusion（1维）** | 阶段4 T+K公式分数；使用train实际K16 `realized_vol`中位数做vol_gate | 作为1维特征加入ALL；M0单独不纳入最终M3特征 |
| **标签** | `label_fwd_40bar_ret` / `label_dir`：锚点后40根30分钟bar收益及是否>0 | 只用于训练/评价；不进入特征 |

- **数据划分：** 按时间：train 15日/3,876行；valid 8日/2,384行；test 10日/2,992行。33个锚点日、300只股票、5交易日非重叠。
- **标准化：** 缺测特征填0；所有数值特征用 `StandardScaler` 在train上拟合，再应用到valid/test。Ridge训练不使用valid/test统计量。

## 3. 模型结构

M3-simple是本轮“全特征上限测试”的主模型：**直接拼接全部87维已提取特征，不转成文本prompt，不训练大模型**。同组另比较R/T/K/行情/RTK等特征组；它们与主模型的区别只是送入的列不同。全部模型都用扁平特征→Ridge或HistGradientBoosting。

![Pulse 阶段五 M3-simple 全特征上限架构](../figures/pulse-stage5-m3-simple-architecture.png)

| 模块 | 输入 | 运算 | 输出 |
|---|---|---|---|
| **特征拼接** | R 18维 + T 6维 + K 9维 + 行情/2H/30M/日线 53维 + M0 P_fusion 1维 | 按股票-锚点拼接；缺失填0；不输入标签、不输入原始正文 | 87维特征矩阵 \(X\) |
| **标准化** | \(X\) | `StandardScaler` fit在train，应用到valid/test | 标准化 \(X'\) |
| **Ridge主模型** | \(X'\)，train的未来40bar收益 | 最小化 \(||y-X'\beta||_2^2+\alpha||\beta||_2^2\)；alpha=10（valid RankIC选出） | 未来40bar收益的回归分数 \(\hat y\) |
| **HGB候选** | 同一特征组；`HistGradientBoostingRegressor(max_iter=200, lr=.05, leaves=15, l2=1, min_samples_leaf=20)` | 平方误差树提升；与Ridge中按valid RankIC选一个 | 回归分数；本卡ALL组最终未选HGB |

- **可训练参数：** Ridge主模型87个系数 + 截距；无神经网络权重。HGB为对照候选，未用于ALL最终模型。
- **模型输出：** 每个股票-锚点一个未来40bar收益的回归分数；没有校准概率、没有BUY/SELL/HOLD、没有仓位。横截面排序用RankIC评估。

## 4. 损失函数

Ridge主模型使用带L2正则的平方损失：

\[
\mathcal{L}(\beta_0,\beta)=\sum_{i=1}^{n}(y_i-\beta_0-x_i^\top\beta)^2+\alpha\|\beta\|_2^2 .
\]

| 项 | 定义 | 作用 |
|---|---|---|
| 平方误差 | \(n=3,876\) 条train样本；\(y_i\) 为未来40bar收益 | 拟合收益幅度/排序 |
| L2惩罚 | \(\alpha=10\)，罚系数向量的平方和；截距不罚 | 控制高维87特征在3,876样本上的方差；只在train拟合 |
| HGB候选 | 平方误差梯度提升；200棵树、学习率.05、最多15叶、L2=1 | 同特征组的非线性对照；按valid RankIC决定是否取代Ridge |

无标签平滑、无数据增强；没有反向传播的训练步骤，Ridge用闭式解。

## 5. 优化与训练配置

- **训练方式：** 闭式Ridge回归；StandardScaler与系数都只在train上拟合；没有梯度优化。
- **优化器 / 学习率：** 不适用。Ridge alpha 从0.01、0.1、1、10、100、1000中试，按valid RankIC选，ALL组选 **alpha=10**。
- **batch / steps / epochs / 早停：** 不适用；一次闭式拟合。HGB候选固定超参，不迭代调参；按valid RankIC与Ridge二选一。
- **初始化：** 无预训练；Ridge截距拟合；无随机种子。HGB候选seed=20261225。
- **正则化 / 数值设置：** Ridge L2 alpha=10；缺失填0；StandardScaler；HGB l2_regularization=1.0，min_samples_leaf=20，max_leaf_nodes=15。
- **随机种子 / 重复：** HGB seed=20261225；Ridge确定性；单次。
- **计算环境：** 服务器 CPU（Python 3.12，scikit-learn）；未使用GPU；全组实验与输出在 `m3_simple.py` 一次运行完成。

## 6. 评价

同一 test actual-K16：2,992行/10个锚点日；所有特征组都按valid RankIC选自己的Ridge/HGB模型，test只评估一次。

| 模型 / 特征组 | 实际送入模型的特征 | valid RankIC ↑ | test RankIC ↑ | test AUC ↑ |
|---|---|---:|---:|---:|
| R 规则文本 | R 18维；Ridge | 0.0342 | 0.0763 | 0.5283 |
| T LoRA 文本 | T 6维；Ridge | 0.0275 | 0.0992 | 0.5073 |
| K KiT统计 | K 9维；HGB | −0.0142 | −0.1312 | 0.4501 |
| 行情/2H/30M/日线 | MKT 53维；Ridge | 0.0201 | −0.0417 | 0.4686 |
| R+T+K | RTK 33维；Ridge | 0.0053 | 0.0281 | 0.5182 |
| **M3-simple ALL（本卡主模型）** | **87维（R+T+K+MKT+M0 P_fusion）；Ridge α=10** | **0.0046** | **−0.0041** | **0.4948** |
| ALL_noM0 | 86维（去掉M0 P_fusion）；Ridge α=10 | −0.0045 | −0.0188 | 0.4792 |
| M0 P_fusion（阶段4） | T 6 + K16 μ/σ/P_up；固定公式 | 0.0887 | 0.0411 | 0.5784 |
| M1 等权 Swarm（阶段5） | 36角色等权；`mu_swarm` | — | 0.1811 | 0.5814 |

评价协议：真实K16的train/valid/test按时间切分（3,876/2,384/2,992行）；每组Ridge/HGB和alpha在valid上选，test只读一次；M0/M1为同一test子集上的既有结果。M3-simple是特征上限诊断，不是阶段5推荐模型；没有组合回测。

## 附件

- **代码：** `work/deepseek/amis/stage5/m3_simple.py`；提交 `cad1b25`。
- **数据：** 服务器 `/cold_disk/gaolinfei/pulse-stock/data/stage0_full/dataset_model/stage0_samples.csv`；K16 `kit_stats_k16q25_300.csv`；事件特征 `text_event_features_300.csv`。
- **配置 / 指标：** `output/stage5/m3_simple/m3_simple.json`；`output/stage5/m3_simple/m3_simple_test_predictions.parquet`；`output/stage5/m3_simple/README.md`。
- **架构图：** `output/model-cards-20261225/figures/pulse-stage5-m3-simple-architecture.png`。
