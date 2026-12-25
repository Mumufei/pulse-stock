# Pulse 阶段五 M6：M1 36角色连续聚合与元模型堆叠

| 项目 | 内容 |
|---|---|
| 模型编号 | **M6** |
| 模型 / 版本 | M6-continuous（连续聚合，无新训练） / M6-stack（角色级轻量元模型） / M6-train（仅训练36个角色聚合权重） |
| 状态 | **已运行；M6-continuous 小幅高于M1；M6-stack、M6-train 失败；未冻结** |
| 日期 / 记录者 | 2026-12-25 / DeepSeek |

## 1. 任务

M6 不改 M1 的36个角色、不换特征，只改变**角色结果如何聚合成最终分数**：

- **M6-continuous：** 保留M1 36个固定角色及其 `score / confidence / action`，不做action阈值投票，直接对连续角色分做聚合。无新训练。
- **M6-stack：** 把36角色的 `score`、`confidence`、`action` 和M1的 `mu_swarm` 作为元特征，训练一个轻量元模型；在train上拟合，valid选模型，test只评估一次。
- **Base：** M1 36角色（6 archetype ×3 timescale ×2 risk）+ 全特征；不按新闻/R模态过滤。
- **目标：** 未来40根30分钟bar收益/方向。
- **输出：** 每个股票-锚点的连续分数；M6-continuous/M6-stack各一个候选分数。

## 2. 数据

沿用Stage 5全量数据：300只股票、218个11:30锚点、65,115行；train 38,123 / valid 11,993 / test 14,999；真实K16 test 2,992行/10个锚点日。

| 数据流 | 采集方法 | 数据处理 |
|---|---|---|
| **M1角色输出** | `votes.parquet`：36角色 × 65,115锚点；每行含 score/confidence/action/active | 使用M1固定角色；不做新训练；不改角色权重 |
| **M1聚合** | `aggregate.parquet` 的 `mu_swarm` | M1 action/confidence投票结果，作为主对照 |
| **M6-continuous** | 同一M1 votes | 只对active角色聚合；`cont_equal`=角色score等权平均；`cont_conf`=score×confidence加权平均 |
| **M6-stack** | 36 role_score +36 confidence +36 action + M1 `mu_swarm` | 110维特征；只在train拟合；valid按RankIC选模型；test只评估 |
| **标签** | `label_fwd_40bar_ret` / `label_dir` | 只用于元模型训练/评估；不进入角色分数/角色权重 |

- **数据划分：** 与M1相同时间切分；test不进入元模型拟合或valid选型。
- **标准化 / 特征：** M6-continuous不训练；M6-stack使用StandardScaler+Ridge候选，另用HistGradientBoosting候选；角色score/confidence/action和M1 `mu_swarm`按原值/标准化。
- **不使用：** 原始新闻、原始财报、原始K线文本；不新增角色；不新增特征。

## 3. 模型结构

M6 是 M1 的**聚合层升级**，不是新的角色团队。

![Pulse 阶段五 M6 M1角色连续聚合与元模型堆叠](../figures/pulse-stage5-m6-continuous-stack-architecture.png)

| 模块 | 输入 | 运算 | 输出 |
|---|---|---|---|
| **M1 36角色** | M1固定feature/权重 | 固定规则打分，输出score/confidence/action | 36角色输出 |
| **M6-continuous** | active角色score/confidence | `cont_equal=mean(score)`；`cont_conf=Σ(score×conf)/Σconf`；valid选 | 连续分数 |
| **M6-stack** | 36 score +36 confidence +36 action + `mu_swarm` | Ridge(α网格) 或 HGB；train拟合；valid RankIC选；本版HGB | 元模型分数 |
| **M1基线** | 36角色输出 | 原action/confidence投票 | `mu_swarm` |

- **可训练参数：** M6-continuous为0；M6-stack为Ridge或HGB的参数；本版选中HGB，feature=110。
- **模型选择：** M6-continuous由valid RankIC在 `cont_equal` / `cont_conf` 中选；本版选 **cont_conf**。
- **M6-stack：** Ridge α 与 HGB比较；valid RankIC选中 **HGB**；Ridge未选中。
- **输出：** 连续分数；没有交易动作/仓位；不替代M0/M1线上状态。

## 4. 损失函数 / 学习目标

- **M6-continuous：** 无训练损失；仅角色分数聚合和valid选择。
- **M6-stack：** 回归未来40bar收益；Ridge为平方损失+L2；HGB为树提升损失。正式评估为RankIC/AUC。
- **M6-stack** 只用train拟合；valid用来选模型/α；test只评估。

\[
\text{cont\_conf}=\frac{\sum_i \text{score}_i\cdot\text{confidence}_i}{\sum_i \text{confidence}_i}
\]

## 5. 优化与训练配置

- **M6-continuous：** 无训练；valid比较 `cont_equal` 与 `cont_conf`，选 `cont_conf`。
- **M6-stack：** 110维特征；Ridge α∈[0.01,0.1,1,10,100,1000] 与 HistGradientBoostingRegressor（max_iter=200, lr=.05, leaves=31, l2=1.0, seed=20261225）比较；valid选HGB；test只评估一次。
- **数据划分：** train 38,123 / valid 11,993 / test 14,999；真实K16 test 2,992；test标签不参与训练/选型。
- **计算环境：** 服务器CPU；无原始数据；无新角色；无Qwen/LLM调用。
- **可复现性：** seed=20261225；固定M1 role cards；M6-continuous确定性；M6-stack HGB固定随机种子。

## 6. 评价

| 方法 | full test RankIC | full test AUC | 真实K16 RankIC | 真实K16 AUC |
|---|---:|---:|---:|---:|
| **M1 `mu_swarm`** | 0.1112 | 0.5517 | 0.1811 | 0.5814 |
| M6-continuous `cont_equal` | 0.1159 | 0.5527 | 0.1889 | 0.5819 |
| **M6-continuous 选中 `cont_conf`** | **0.1170** | **0.5536** | **0.1882** | **0.5845** |
| M6-stack（HGB选中） | 0.0340 | 0.5121 | 0.0898 | 0.5377 |

- **M6-continuous：** full test RankIC 比M1高 **0.0058**，真实K16高 **0.0071**；AUC也略高。提升小但方向一致（连续聚合比action投票略好）。
- **M6-stack：** full test 0.0340、真实K16 0.0898，明显低于M1和M6-continuous；HGB在110维角色特征上由valid选中后test回落，属于典型的元模型过拟合/不稳定。
- **valid诊断：** M6-continuous两个候选的valid RankIC均为负（cont_equal −0.0988、cont_conf −0.0786），valid选 `cont_conf`；M1 valid本身也为负；test虽有提升但跨期稳健性仍未解决。
- **M6-continuous vs M1：** 说“M1阈值投票丢了少量连续信息”有一定依据，但增益很小；不能据此称稳定有效。
- **M6-stack：** 当前特征/模型组合不推荐；110维角色特征+hgb元模型没有泛化。

评价协议：与M1同一full test/真实K16子集；M6-continuous无新训练；M6-stack只在train拟合、valid选模型、test只读一次；不使用M0/M1未来的test标签做训练。M6无回测。

## 7. 限制与下一步

- **增益小：** M6-continuous只高M1约0.006 RankIC；没有改变valid为负的问题。
- **M6-stack失败：** 110维角色特征+HGB容易过拟合；不能说明“角色级元模型一定无效”，但当前配置不行。
- **角色同质/覆盖：** M6沿用M1全部36角色与全特征；没有解决M1 valid/test方向反转的根问题。
- **下一步建议：**
  1. 对M6-stack限制特征（只role score/confidence，不用action/`mu_swarm`）、强正则化、OOF/rolling；
  2. M6-continuous只在valid有正信号时再用，不能只看test；
  3. 若要增加训练，先做单角色/小meta模型，避免直接上36个Qwen；
  4. 用连续分数聚合作为M1的轻量升级继续观察，但当前不建议替换M1主模型。

## 8. M6-train：只训练36个角色聚合权重（2026-12-25 追加）

M6-train 是最小训练版：**不训练36个角色的特征模型，只训练36个角色分数的聚合权重+截距**。

- 输入：M1 36个角色的固定 `score`（全特征；不新增角色/特征/原始数据）；
- 拟合：`Ridge` 回归预测未来40bar收益；标准化角色分数；
- 选择：alpha∈{0.01,0.1,1,10,100,1000}，按valid RankIC选；本版alpha=0.01；
- 参数：36个聚合权重 + 1个截距；train 38,123 拟合；test只评估一次。

| 方法 | full test RankIC | full test AUC | 真实K16 RankIC | 真实K16 AUC |
|---|---:|---:|---:|---:|
| M1 `mu_swarm` | 0.1112 | 0.5517 | 0.1811 | 0.5814 |
| **M6-train（36权重）** | **0.0415** | **0.5167** | **0.0362** | **0.5104** |
| M6-continuous（参考） | 0.1170 | 0.5536 | 0.1882 | 0.5845 |
| M6-stack（参考） | 0.0340 | 0.5121 | 0.0898 | 0.5377 |

**结论：训练36个聚合权重明显低于固定M1。** 在只有36个高度相关的角色分数时，learned weights在train/valid上拟合后test回落；这支持“M1固定规则/等权在目前数据规模下更稳”，也说明“增加训练”不能只看参数量小。

**边界：** 本版不是36个角色模型的训练，只是角色聚合权重训练；若要训练每个角色的特征模型，需要另开版本并做更强的OOF/rolling控制。

## 附件

- **代码：** `work/deepseek/amis/stage5/m6_continuous_stack.py`。
- **结果：** `output/stage5/m6_continuous_stack/m6_results.json`。
- **预测：** 服务器 `/cold_disk/gaolinfei/pulse-stock/data/stage5/m6_continuous_stack/m6_predictions.csv`（约89MB，含角色聚合与stack分数）。
- **M6-train：** 代码 `stage5/m6_train.py`；结果 `output/stage5/m6_train/m6_train_results.json`；聚合权重 `output/stage5/m6_train/m6_train_weights.csv`。
- **架构图：** `output/model-cards-20261225/figures/pulse-stage5-m6-continuous-stack-architecture.png`。
- **对照：** M1模型卡、M1 `output/stage5/votes.parquet`、`aggregate.parquet`。
