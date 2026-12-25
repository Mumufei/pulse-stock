# Pulse 阶段五 M5：M1-style 6+6 团队蜂群（M5-minimal）

| 项目 | 内容 |
|---|---|
| 模型编号 | **M5** |
| 模型 / 版本 | M5-minimal：KiT K16 底稿 + 新闻分析师团队6 + R分析师团队6 + 1研判师 + 1裁判；M1-style 规则蜂群 |
| 状态 | **已运行；6+6最小验证；未训练梯度、未冻结** |
| 日期 / 记录者 | 2026-12-25 / DeepSeek |

## 1. 任务

- **Base：** 冻结的 KiT K16 对未来40根30分钟K线的预测；主分数为 `kit_ret_mean`，按锚点日做截面 z。
- **新闻分析师团队：** 6个角色（M1 的6个 SENTIMENT 角色，按30M/2H/1D × LOW/HIGH），每个只读新闻特征，输出一个修正分；团队内等权。
- **R/财报分析师团队：** 6个角色（M1 的6个 VALUE_EVENT 角色，按30M/2H/1D × LOW/HIGH），每个只读R/财报规则事件特征，输出一个修正分；团队内等权。
- **研判师（1个）：** 读 Base、新闻团队分、R团队分，输出最终修正。
- **裁判（1个）：** 在 valid 上按 RankIC 评估 Base/news/R/研判并给 reputation 权重；test 不使用未来标签。
- **最终分数：** M5 `judge_score`（valid reputation 加权）；本版权重为等权时等于 `research_score`。
- **任务类型：** M1-style 固定规则团队蜂群（无梯度训练；无LLM训练；只用特征）。
- **评价指标：** per-anchor-date RankIC、池化 AUC、方向准确率。

## 2. 数据

沿用阶段5全量数据：300只、218个11:30锚点、65,115行；train 38,123 / valid 11,993 / test 14,999；真实K16 test 2,992行/10个锚点日；test 不参与角色权重/裁判权重选择。

| 数据流 | 采集方法 | 数据处理 |
|---|---|---|
| **Base** | KiT K16 `kit_ret_mean`；`kit_source=actual/proxy` | 按锚点日做截面 rank pct → 2·pct−1，作为 `base_z` |
| **新闻团队输入** | M1 SENTIMENT 角色使用的新闻特征：`S_ext_model`、`bull_ratio_model`、`text_n_model`、`S_ext_rule` | 只保留新闻特征；不使用R事件；不使用原始新闻正文 |
| **R团队输入** | M1 VALUE_EVENT 角色使用的R事件：`rule_event_EARNINGS`、`ORDER_CONTRACT`、`FINANCING`、`SHAREHOLDER`、`DIVIDEND_BUYBACK` | 只保留R事件；不使用新闻特征；不使用原始R文本 |
| **标签** | `label_fwd_40bar_ret` / `label_dir` | 只进入最终评价，不进入任何角色分数 |
| **角色网格** | M1-style 6个新闻角色（SENTIMENT×time×risk）；6个R角色（VALUE_EVENT×time×risk） | 6+6最小验证；所有角色固定规则、无梯度 |

- **数据划分：** 沿用 M1 的 train/valid/test；test只最终评估；角色权重/裁判权重只用valid；无未来标签进入角色输入。
- **标准化：** 特征按锚点日 rank pct→[−1,1]；新闻/R角色权重各自按L1归一；团队分是角色分等权平均；Base/新闻/R/研判最后都是截面z量级。
- **原始数据：** 本版不使用原始新闻/原始财报/原始K线文本；只使用已提取特征。

## 3. 模型结构

M5-minimal 沿用 M1 的固定角色与等权聚合方式，只把角色组织为新闻团队、R团队、1研判和1裁判。

| 模块 | 输入 | 运算 | 输出 |
|---|---|---|---|
| **Base** | KiT K16 `kit_ret_mean` | 按日期截面rank z | `base_z` |
| **新闻团队（6）** | 6个 M1 SENTIMENT 角色卡；只读4个新闻特征 | 固定加权和，clip[−1,1]；角色等权平均；无新闻文本时该行记0 | `news_team` |
| **R团队（6）** | 6个 M1 VALUE_EVENT 角色卡；只读5个R事件特征 | 固定加权和，clip[−1,1]；角色等权平均 | `r_team` |
| **研判师（1）** | Base + news_team + r_team | 固定等权：`(base_z + news_team + r_team)/3` | `research_score` |
| **裁判（1）** | valid上的Base/news/R/research与真实未来收益 | 计算valid RankIC；取正IC归一为 reputation 权重 | `judge_score` |
| **最终** | 上述候选分 | 若valid IC全≤0，则等权fallback；本版即此情况 | M5 final |

- **可训练参数：** 0；无神经网络梯度；角色权重来自M1固定规则；裁判仅做valid RankIC权重。
- **模型输出：** 每个股票-锚点一个连续分数；无交易动作/仓位。
- **与M1的区别：** M1是36个通用规则角色；M5-minimal把新闻/R分成6+6团队，并增加研判与裁判；Base改为KiT K16 `kit_ret_mean`。
- **规则过滤：** 新闻角色只保留新闻特征，R角色只保留R事件特征；非模态特征不进入团队分数；原始数据未接入。

## 4. 损失函数

本版没有梯度训练损失；M1-style 规则与valid reputation：

\[
\text{research}=\frac{\text{base\_z}+\text{news\_team}+\text{r\_team}}{3}
\]

\[
\text{judge\_score}=\sum_{c\in\{base,news,r,research\}} w_c\,s_c,\qquad
w_c=\frac{\max(0,\mathrm{RankIC}_{valid,c})}{\sum_{c'}\max(0,\mathrm{RankIC}_{valid,c'})}
\]

| 项 | 定义 | 作用 |
|---|---|---|
| 无梯度训练 | 固定角色权重/等权团队；不做SFT/RL/梯度更新 | 按用户要求保持 M1-style；先看6+6结构有没有方向 |
| 角色评分 | 加权特征z和，clip[−1,1] | 新闻/R团队分别把模态信息变成修正分 |
| 团队聚合 | 6角色等权平均 | M1-style团队对个股意见的聚合 |
| 裁判reputation | valid RankIC为正的候选按比例加权；有效IC情况见§6 | 用valid评估，不碰test |

## 5. 优化与训练配置

- **训练方式：** 无训练；M1-style固定角色；无优化器、无反向传播、无epoch。
- **角色构成：** 新闻团队 = 6个 M1 `SENTIMENT` 卡片；R团队 = 6个 M1 `VALUE_EVENT` 卡片；每个团队内部等权。
- **研究/裁判：** 研判师为固定等权公式；裁判为valid RankIC权重；本版valid IC全部为负，fallback为各候选等权0.25。
- **随机种子：** 无训练随机性；结果由固定公式决定。
- **计算环境：** 服务器CPU；单次全量65,115行确定性计算；无GPU。
- **数据泄漏控制：** 没有把标签/未来K线放进角色；valid只用于裁判reputation；test只最终评估。

## 6. 评价

| 模型 | full test RankIC | full test AUC | 真实K16 RankIC | 真实K16 AUC |
|---|---:|---:|---:|---:|
| Base KiT `base_z` | 0.0238 | 0.5064 | 0.0337 | 0.5028 |
| 新闻团队 | −0.0064 | 0.5017 | 0.0025 | 0.5040 |
| R团队 | −0.0222 | 0.4988 | −0.0202 | 0.5032 |
| 研判师 | 0.0147 | 0.5069 | 0.0242 | 0.5030 |
| **M5 final（裁判）** | **0.0147** | **0.5069** | **0.0242** | **0.5030** |
| M4 zero-shot（对照） | 0.0049 | 0.4925 | 0.0071 | 0.5597 |
| M1 等权 Swarm | 0.1112 | 0.5517 | 0.1811 | 0.5814 |

- **M5 vs M4：** M5 full test RankIC 0.0147 vs M4 0.0049；真实K16 0.0242 vs M4 0.0071，RankIC有提升。AUC在真实K16子集上低于M4（0.5030 vs 0.5597），未全面超过。
- **M5 vs Base：** M5 full test 0.0147 < Base 0.0238；真实K16 0.0242 < Base 0.0337，仍未超过Base。
- **M5 vs M1：** M5 明显低于 M1（full 0.1112/0.5517，真实K16 0.1811/0.5814）。
- **valid诊断：** Base/news/R/research 的valid RankIC全部为负（Base −0.1492、news −0.0571、R −0.0441、research −0.1523），裁判因此fallback为等权0.25；本版团队修复没有在valid里给出正向信号。
- **团队信号：** 新闻团队在full test为−0.0064、R团队为−0.0222；两者都弱于Base；研判师的等权组合回落到0.0147。

评价协议：同一full test 14,999/50日与真实K16测试2,992/10日；M1为同test的既有结果；M4为上一版zero-shot结果。M5无训练、无回测。表内Base的AUC是对逐日rank-z后的分数计算；它与M4原始`kit_ret_mean`的AUC不可直接按数值比较，层间比较以RankIC为主。

## 7. 版本、已知边界

- **M5-minimal 6+6：** 新闻6（SENTIMENT×3 timescale×2 risk）+ R6（VALUE_EVENT×3×2）+1研判+1裁判；满足本轮最小验证。
- **不是36+36完整版：** 36+36是后续扩展；本卡结果只代表6+6规则版。
- **无原始数据：** 仍只用特征；未接入原始新闻/原始财报。
- **无LLM：** M5是M1-style规则角色，不是Qwen prompt蜂群；训练/聚合不做梯度。
- **裁判限制：** 裁判看到的是valid结果不是未来在线结果；本版valid全部负IC，fallback等权；裁判没有产生有效加权。
- **下一步：** 先确认6+6规则版是否有后续；若要扩到36+36或接LLM/raw数据，另立版本，不覆盖本卡。

## 8. 消融实验（2026-12-25 追加）

同一全量65,115行、同一test；无训练，只做规则/特征/角色数量的对照：

| 方法 | full test RankIC | 真实K16 RankIC | 说明 |
|---|---:|---:|---|
| M1-full（36角色，全特征） | 0.1112 | 0.1811 | M1基准 |
| M1-12（仅SENTIMENT+VALUE_EVENT，12角色，全特征） | 0.0047 | 0.0474 | 角色覆盖减少 |
| M1-moda（M1角色，仅新闻/R特征，24个非空角色） | −0.0102 | −0.0003 | 模态过滤 |
| M5-team-full（6+6，全特征，团队连续分） | 0.0392 | 0.0676 | 团队结构+全特征 |
| **M5-team-full R团队单独** | **0.1483** | **0.1917** | 全特征VALUE_EVENT角色；含市场特征（Base为KiT） |
| M5-team-full news团队单独 | −0.0014 | 0.0158 | 新闻角色单独弱 |
| M5-team-moda（当前6+6，仅新闻/R） | 0.0147 | 0.0242 | 当前M5 |

消融结论：

- 特征过滤明显掉分：M1-full→M1-moda（0.1112→−0.0102）；M5-team-full→M5-team-moda（0.0392→0.0147）。
- 角色覆盖/数量明显重要：M1-full→M1-12（0.1112→0.0047）。
- **团队连续分有信号**：M5-team-full的R团队单独0.1483/0.1917，但它使用完整M1特征（含市场/KiT），不是纯R；且valid IC全负、裁判fallback等权，最终research没有利用R团队强信号。
- 因此当前结果更支持“**模态过滤+角色缩减+最终等权/裁判失效**”导致M5下降，而不是“团队化本身无效”。

完整消融结果见 `output/stage5/m5_ablation/README.md` 与 `m5_ablation_results.json`。

## 附件

- **代码：** `work/deepseek/amis/stage5/m5_minimal.py`。
- **结果 / 分数：** `output/stage5/m5_minimal/m5_results.json`；服务器 `/cold_disk/gaolinfei/pulse-stock/data/stage5/m5_minimal/m5_scores.csv`。
- **对照：** M1 `M1_pulse-stage5-swarm.md`；M4 `M4_pulse-stage5-prompt-swarm.md`；KiT K16 `kit_stats_k16q25_300.csv`。
- **规则来源：** M1 `output/stage5/role_cards.json` 的 `SENTIMENT` 与 `VALUE_EVENT` 卡片（新闻/R特征过滤、L1归一）。
