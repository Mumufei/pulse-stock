# Pulse 阶段五 M4：KiT 底稿 + 四角色零样本提示词蜂群（M4-minimal）

| 项目 | 内容 |
|---|---|
| 模型编号 | **M4** |
| 模型 / 版本 | M4-minimal：KiT K16 底稿 + 四角色 Qwen2.5-7B-Instruct zero-shot prompt swarm |
| 状态 | **zero-shot 基线；未训练角色、未做裁判反馈回路；未冻结** |
| 日期 / 记录者 | 2026-12-25 / DeepSeek |

## 1. 任务

- **Base：** 冻结的 KiT K16 对未来40根30分钟K线的预测；使用 `kit_ret_mean`、`kit_ret_std`、`kit_p_up`、`kit_q05/q25/q50/q75/q95`、`kit_realized_vol`（`kit_source=actual` 或 `proxy`）。
- **新闻分析师：** 只读取新闻特征 T6（`S/I/D/bull_ratio/text_n/text_coverage`）与 Base，输出对 KiT 均值收益的修正 `delta_news`。
- **财报/R分析师：** 只读取 R 规则事件/财报规则特征与 Base，输出修正 `delta_r`。
- **研判师：** 读取 Base、`delta_news`、`delta_r` 及各自的置信度和理由，输出 `delta_research`。
- **裁判：** 读取 Base、三个角色输出，输出三个角色的 0–1 质量分、`feedback` 和最终裁决 `final_delta`；推理时看不到未来。
- **最终信号：** `M4_final = kit_ret_mean + final_delta × kit_ret_std`。`delta` 以 `kit_ret_std` 为单位，范围 [−2,2]。
- **输出：** 每个股票-锚点的最终分数；不直接输出交易动作或仓位。
- **任务类型：** 零样本多角色提示词决策/回归（不是参数训练）。
- **评价指标：**
  - **RankIC：** 每个锚点日分数与未来40bar收益的 Spearman 相关，对日期等权平均。
  - **AUC：** 最终分数对 `label_dir` 的 ROC AUC。
  - **方向准确率：** 分数>0与 `label_dir` 一致的比例。

## 2. 数据

使用阶段0/阶段5的2026年沪深300数据；M4只评估 `test`，不训练角色。全量 test 14,999行/50个锚点日；其中真实 KiT K16 test 2,992行/10个锚点日。所有 prompt 中不含标签、不含未来K线、不含未来收益。

| 数据流 | 采集方法 | 数据处理 |
|---|---|---|
| **测试主表** | Stage 5 `stage0_samples.csv` + K16 auto（33个真实日 + 其余显式日线代理）+ R事件 + T模型文本 | 只用 `split=test`；全量14,999行；真实K16子集2,992行 |
| **Base KiT** | 官方 `kit_stats_k16q25_300.csv`；阶段4/5已生成 | `kit_ret_mean/std/p_up/quantiles/realized_vol`；含actual/proxy标识；提示词中给出 |
| **新闻特征** | T LoRA 文本特征（`S_ext_model/I_ext_model/D_ext_model/bull_ratio_model/text_n_model/text_model_coverage`） | 只在新闻分析师 prompt 中使用；不把R事件给新闻分析师 |
| **R/财报特征** | `rule_event_*` 规则事件、财报规则特征、事件熵/计数 | 只在R分析师 prompt 中使用；不把新闻特征给R分析师 |
| **标签** | `label_fwd_40bar_ret` / `label_dir`：未来40根30分钟bar收益及方向 | 只进入最终评估；**不进入任何 prompt；不用于训练/选epoch** |
| **提示词隔离** | 每个角色单独调用一次 Qwen2.5-7B-Instruct | 新闻/R互不共享原始特征；研判师只看两位分析师的JSON输出；裁判只看角色输出，不看未来 |

- **数据划分：** 本轮是纯 zero-shot 基线，不使用 train/valid 拟合任何角色；prompt 只读 test 特征；test标签只用于最终评估。
- **标准化 / 预处理：** KiT特征保留原始量纲；`text`/`R` 特征缺失填0；prompt 数字保留5位小数；输出 `delta` 截断到[−2,2]，`confidence` 截断到[0,1]。
- **防泄漏：** 锚点后K线、未来收益、未来标签均不在提示词和裁判可见上下文中。

## 3. 模型结构

M4-minimal 不训练新参数，不加载 LoRA；使用冻结的 Qwen2.5-7B-Instruct，通过四个独立角色 prompt 完成角色分工。每个角色输出严格JSON；最终由裁判裁决。

![Pulse 阶段五 M4 KiT底稿+四角色零样本智能体蜂群](../figures/pulse-stage5-m4-prompt-swarm-architecture.png)

| 模块 | 输入 | 运算 | 输出 |
|---|---|---|---|
| **Base KiT** | K16预测统计 | 固定底稿；`base_score=kit_ret_mean` | 基预测均值/标准差/分位 |
| **新闻分析师** | Base + T6新闻特征 | Qwen2.5-7B prompt；只读新闻；温度0 | `delta_news`、`confidence`、`reason` |
| **财报/R分析师** | Base + rule_event特征 | Qwen2.5-7B prompt；只读R；温度0 | `delta_r`、`confidence`、`reason` |
| **研判师** | Base + 两个分析师JSON | Qwen2.5-7B prompt；处理分歧；温度0 | `delta_research`、`confidence`、`reason` |
| **裁判** | Base + 三个角色JSON | Qwen2.5-7B prompt；过程评分+最终裁决；不看未来 | `news_score/r_score/research_score`、`final_delta`、`feedback` |
| **最终分数** | Base + 裁判`final_delta` | `base + final_delta × std` | M4 final score |

- **可训练参数：** 无新增；Qwen2.5-7B-Instruct 基座冻结；无LoRA、无角色分类头。
- **模型输出：** 角色JSON + M4 final score；不使用M1的36个规则角色，不加载N0权重。
- **裁判反馈：** 本版只记录 `feedback`，不回流训练；本卡结果全部为零样本一次性推理。

## 4. 损失函数

本轮**没有训练损失**；角色与裁判均由冻结Qwen7B按prompt输出，未做SFT/RL/偏好优化。评价使用外部指标：

\[
\text{M4 score}= \text{kit\_ret\_mean} + \Delta_{\text{judge}}\cdot \text{kit\_ret\_std}
\]

| 项 | 定义 | 作用 |
|---|---|---|
| 无训练损失 | 角色prompt zero-shot；裁判prompt zero-shot | 先验证提示词蜂群是否有增量，不引入训练过拟合 |
| 评估用RankIC | 每个锚点日M4 score与 `label_fwd_40bar_ret` 的Spearman相关 | 衡量横截面排序 |
| 评估用AUC | M4 score对 `label_dir` 的ROC AUC | 衡量方向区分度 |
| 裁判角色分 | 三个角色的0–1过程评分 | 仅作为角色行为诊断，非训练奖励 |

## 5. 优化与训练配置

- **训练方式：** 无训练；四个角色分别用 Qwen2.5-7B-Instruct zero-shot prompt；裁判也使用同一基座；温度0。
- **优化器 / 学习率 / batch / epochs：** 不适用；不做梯度更新。
- **初始化：** 冻结的 Qwen2.5-7B-Instruct；无LoRA；无随机初始化参数。
- **正则化 / 数值设置：** 无训练正则；`delta`裁剪[−2,2]，`confidence`裁剪[0,1]；JSON解析失败时该角色记0；不使用标签做prompt填充。
- **随机种子 / 重复：** 温度0；vLLM seed默认；单次全量推理。
- **计算环境：** 服务器 NVIDIA RTX 4090；vLLM 0.25；Qwen2.5-7B-Instruct bf16；max_model_len=2048，max_new_tokens=160；全量test 14,999行×4角色；新闻/R/研判/裁判顺序调用。
- **覆盖：** 全量test 14,999行；真实K16 test 2,992行；解析成功数：新闻14,999、R 14,997、研判14,999、裁判14,998。

## 6. 评价

**全量 test（14,999行/50个锚点日）与真实K16子集（2,992行/10日）：**

| 模型 / 角色 | full test RankIC | full test AUC | actual-K16 RankIC | actual-K16 AUC |
|---|---:|---:|---:|---:|
| **Base KiT（kit_ret_mean）** | 0.0238 | 0.5161 | 0.0337 | 0.5722 |
| 新闻分析师 | −0.0060 | 0.4878 | 0.0462 | 0.5672 |
| 财报/R分析师 | 0.0094 | 0.4941 | 0.0032 | 0.5621 |
| 研判师 | −0.0010 | 0.4893 | 0.0150 | 0.5647 |
| **裁判最终（M4 final）** | **0.0049** | **0.4925** | **0.0071** | **0.5597** |
| M1 等权 Swarm | 0.1112 | 0.5517 | 0.1811 | 0.5814 |

- **full test：** M4 final RankIC 0.0049、AUC 0.4925，低于 Base 0.0238/0.5161，也远低于 M1 0.1112/0.5517。
- **actual-K16：** M4 final RankIC 0.0071、AUC 0.5597，低于 Base 0.0337/0.5722 和 M1 0.1811/0.5814；新闻分析师单独在该子集有 0.0462，但全量 test 为 −0.0060，不稳定。
- **裁判角色分：** 新闻 0.704、财报 0.626、研判 0.717；这些自评分数没有对应到更高的预测表现，说明零样本裁判目前不能可靠地把“看起来合理”与“预测正确”区分开。
- **解析：** JSON解析率>99.98%；裁判对部分样本输出幅度较大，最终分数被裁判的 `final_delta` 主导。

评价协议：全量test 14,999行只用于最终评估；不使用任何train/valid标签训练角色；M1同样是同一test/actual子集上的对应结果；M4无训练、无回测。

**结论（zero-shot 基线）：** 在KiT K16底稿上，这版四角色零样本提示词蜂群**没有取得增量**；裁判最终分低于Base与M1。它不能证明“训练后的蜂群”无效，但说明**仅靠零样本角色提示词和当前裁判形式，方向性增量不足**。

## 7. 限制与下一步

- **未训练：** 角色与裁判都未训练；没有裁判反馈回路，也没有用未来结果训练裁判。
- **裁判无未来：** 推理时裁判看不到真实未来；本版裁判只能做过程评分，未验证其校准性。
- **信息接口：** 新闻分析师只看到T6汇总特征，R分析师只看到规则事件特征；不是原始新闻文本/原始财报。
- **Base覆盖：** 全量test里KiT既有actual也有proxy；真实K16子集只有10个测试日，波动大。
- **下一步：** 若继续，应先把Base/M1的差距处理干净，再训练裁判/研判师；否则即使训练，也可能只是在弱Base上增加噪声。

## 附件

- **代码：** `work/deepseek/amis/stage5/m4_zero_shot.py`。
- **数据 / 输出：** `/cold_disk/gaolinfei/pulse-stock/data/stage5/m4_zero_shot/`；本地 `output/stage5/m4_zero_shot/`（`m4_results.json`、`m4_test_predictions.csv`、四个角色JSONL）。
- **架构图：** `output/model-cards-20261225/figures/pulse-stage5-m4-prompt-swarm-architecture.png`。
- **Base / 对照：** KiT K16 `data/stage0_full/dataset_model/kit_stats_k16q25_300.csv`；Stage5 `aggregate.parquet` 中的M1 `mu_swarm`；M1模型卡 `M1_pulse-stage5-swarm.md`。
