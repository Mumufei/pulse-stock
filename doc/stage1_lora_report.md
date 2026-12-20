# Qwen2.5-7B-Instruct QLoRA 银标训练报告

> 日期：2026-12-20｜执行范围：**用 3,000 条银标训练 Qwen2.5-7B QLoRA，并在 107 条评估集与 300 条银标 test 上评估**
> 未合并适配器、未做全量文本推理、未切换线上量化。

## 1. 训练数据

- 银标：3,000 条（2,998 条教师直接输出 + 2 条 `half_life_hours` 由 `rule-v1` 补齐）
- 切分：train **2,400** / valid **300** / test **300**
- 学生 prompt：`student-v1`（沿用 teacher-v3 的事件定义，去掉 few-shot 示例；训练/推理一致）
- 训练目标 JSON：`event_type / polarity_score / impact_intensity / confidence / half_life_hours / evidence_span`
- 训练集没有使用 test 的 300 条；原 107 条评估集也未进银标。

## 2. 配置与结果

| 项目 | 配置 |
|---|---|
| 基座 | Qwen2.5-7B-Instruct，冻结 |
| 量化 | bitsandbytes 4-bit NF4（QLoRA），双量化 |
| LoRA | r=16，alpha=32，dropout=0.05 |
| LoRA target | q/k/v/o + gate/up/down proj |
| 可训练参数 | **40,370,176**（约 40.4M） |
| 最大长度 | 1024 tokens |
| batch / 累积 | 1 / 16（等效 batch 16） |
| 优化 | AdamW，lr 2e-4，cosine，warmup 3%，weight decay 0.01 |
| epochs / steps | 3 / 450 |
| 训练时间 | **2,686 秒 ≈ 44.8 分钟**（GPU3） |
| 峰值显存 | **23.06 GB**（24GB 卡；训练期间余量很小） |
| 最佳 valid loss | **0.070502**（epoch 3；epoch 1 = 0.087816，epoch 2 = 0.070704） |

仅 `best_adapter` 155MB，`last_adapter` 155MB；tokenizer 与训练摘要另存。

## 3. 评估结果

评估对象为 **LoRA 学生 vs 银标教师**（不是人工金标）；指标脚本只对同一 `content_hash` 配对。

### 3.1 原 107 条评估集（teacher-v3 / 107）

| 指标 | 值 |
|---|---:|
| 预测有效 | 107 / 107（0 错误） |
| 证据合法率 | **98.13%** |
| 事件一致率（vs teacher） | **94.39%** |
| 极性符号一致率（非零） | **96.91%**（全部 96.26%） |
| 极性 Pearson | **0.9629** |
| 极性 Spearman | **0.9637** |
| 极性 MAE | 0.0509 |
| impact MAE | 0.0336 |
| confidence MAE | 0.0154 |
| half_life MAE | 16.90 小时 |

### 3.2 银标 test 300 条（time split）

| 指标 | 值 |
|---|---:|
| 预测有效 | 300 / 300（0 错误） |
| 证据合法率 | **99.33%** |
| 事件一致率（vs teacher） | **91.00%** |
| 极性符号一致率（非零） | **95.79%**（全部 94.33%） |
| 极性 Pearson | **0.9390** |
| 极性 Spearman | **0.9281** |
| 极性 MAE | 0.0449 |
| impact MAE | 0.0327 |
| confidence MAE | 0.0228 |
| half_life MAE | 18.72 小时 |

- 学生与教师非常接近，说明 2,400 条 train 银标足以让 7B **模仿教师输出风格与结构化判断**。
- 这不等于“学生超过教师”或“达到人工准确率”：教师自身在 107 条上的事件一致率只有 63.55%（vs 规则），极性 Pearson 0.6409；上表是**学生 vs 教师**，不是人工 gold。
- 107 条评估集和银标 test 均未参与训练；test 300 是按发布时间靠后的银标留出集。
- 训练集里约 0.6% 的超长输入在 1024 token 处截断了 prompt 尾部（target 保留）；这是 24GB 显存下 batch=1 的折中。

## 4. 文件位置

服务器（`/cold_disk/gaolinfei/pulse-stock/data/stage1/qwen14b/lora_qwen7b/`）：

- `best_adapter/`（推荐；155MB）
- `last_adapter/`
- `training_summary.json`、`training_history.json`
- `out_eval107/`（预测 + `student_vs_teacher_summary.json`）
- `out_silver_test/`（预测 + `student_vs_teacher_summary.json`）

本机副本（`output/stage1_lora/`）：

- `training_summary.json`、`training_history.json`
- `eval107_student_vs_teacher.json`、`silver_test_student_vs_teacher.json`
- `eval107_predictions.jsonl`、`silver_test_predictions.jsonl`
- `adapter_config.json`

## 5. 后续

- 目前只保存 LoRA 适配器，**没有 merge 到基座，也没有变更线上（仍为 rule-v1）**。
- 建议下一步：对 107 条与银标 test 做人工/半人工抽检 → 再决定是否 merge、做阶段 0 全量文本推理（65,115 行）→ 最后做 KiT/融合与回测。
