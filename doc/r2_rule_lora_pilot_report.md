# R2-LoRA 小规模验证（规则蒸馏）

> 2026-12-22  
> 思路：保留规则 R1，新增一个与 T 不同的 **R2-LoRA**：用 rule-v1 标签做教师，训练 Qwen2.5-7B LoRA；判断它能否学到规则版的事件/情绪，再决定是否做全量特征和融合权重。

## 训练设置

- 数据：`silver_dataset.jsonl` 3,000 条，但把 `label` 从 Qwen14B 教师标签替换为 **rule-v1 标签**（规则版是 teacher）。
- 只做小规模试跑：
  - train 1,200 条
  - valid 200 条
  - test 300 条（silver test 的 input，用来测对 rule 标签的模仿）
- QLoRA：Qwen2.5-7B-Instruct，4-bit NF4，LoRA r=16、alpha=32、dropout=0.05；trainable params 40,370,176。
- 1 epoch、75 optimizer steps、max_length=768、batch=1、grad_accum=16、lr=2e-4、seed=42。
- 训练用时约 6 分钟；valid loss 0.10493；GPU0 峰值约 19.76GB。
- 不是 T 的复制：T 的教师是 Qwen14B 银标；R2 的教师是 rule-v1 规则标签。

## 文档级验证（300 条 held-out，比较对象 = rule-v1 标签）

| 模型 | 事件一致率 | 情绪 Pearson | 情绪 Spearman | 情绪 MAE | 影响 MAE |
|---|---:|---:|---:|---:|---:|
| R1 规则版 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 0.0000 |
| R2-Rule-LoRA（小） | **0.7500** | **0.5778** | **0.5925** | **0.2796** | **0.1393** |
| T-Silver-LoRA | 0.6500 | 0.5234 | 0.5142 | 0.3861 | 0.1629 |

说明：R2 不是比 rule 更准（它不可能超过 rule 教师本身），而是看它能否用语言模型学到 rule 的事件与情绪结构。小模型在 300 条 held-out 上比 T 更接近 rule 标签，说明“规则蒸馏 LoRA”有可学习信号。

## 当前状态 / 还没做

- 小模型训练与 300 条文档级验证已完成。
- 为了做 **锚点级 T+K 融合权重**，需要 R2 对 84,289 条文本做全量推理；全量推理已启动（vLLM，约 84k 条，GPU1），完成后才能生成 300 只 K16 锚点的 R2 特征并测试权重。
- 已启动的权重计划（如全量结果可用）：
  - R2 是小权重附加项，优先试 `w_R2 = 0.05, 0.10, 0.15`；
  - 公式 T+K 作为主体，按 `score = w_R2 * rank(R2) + (1-w_R2) * rank(T+K formula)`；
  - 仍只看 valid 选权重，滚动/test 只做报告。
- 线上主判断不改；阶段5不做。

## 文件

- 训练摘要：`data/stage1/r2_rule/lora_rule_small/training_summary.json`
- 文档级评估：`data/stage1/r2_rule/eval_rule_test.json`
- rule-labeled 数据：`data/stage1/r2_rule/silver_rule_dataset.jsonl`
