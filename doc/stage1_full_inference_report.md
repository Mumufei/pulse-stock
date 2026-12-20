# 全量文本推理报告（阶段 0 全量，84,289 条）

> 日期：2026-12-20｜范围：对 300 只股票 2026 年的全部 84,289 条文本做 LoRA 学生推理，并生成带模型特征的 65,115 行阶段 0 样本表
> 已知抽检问题保留，未修改银标、未重新训练模型；问题登记见 `docs/known-issues.md`。

## 1. 推理配置

| 项目 | 值 |
|---|---|
| 模型 | Qwen2.5-7B-Instruct + 银标 LoRA（已合并为 bf16） |
| Prompt | `student-v1`（teacher-v3 事件定义，无 few-shot） |
| 推理后端 | vLLM 0.25.0（bf16，eager 模式） |
| 设备 | GPU3（RTX 4090 24GB） |
| 输入 | `stage0_full/intel_history` 全部 84,289 条（新闻 70,170 + 公告 14,119） |
| 输出 | `data/stage1/qwen14b/full_infer/out/model_quant.jsonl` |
| 运行时间 | 2,675.6 秒 ≈ **44.6 分钟** |
| 吞吐 | 约 **31.5 条/秒**（含模型加载、分块生成与校验） |

- 模型以 bf16 合并部署到 vLLM；LoRA 适配器仍在 `data/stage1/qwen14b/lora_qwen7b/best_adapter`，未覆盖基座。
- 输入覆盖 84,289 条、300 只股票；输出 84,289 条，**0 条解析失败**；所有输出 `inference_backend=vllm`、`prompt_version=student-v1`、`model_id=Qwen/Qwen2.5-7B-Instruct+LoRA-silver-merged`。

## 2. 全量推理结果

| 指标 | 值 |
|---|---:|
| 记录数 | 84,289 |
| 错误数 | **0** |
| 唯一 content_hash | 84,289 |
| 覆盖股票 | 300 |
| 证据合法率 | **98.83%** |
| `repaired` | 9 条 |
| 平均 polarity | 0.1526 |
| 平均 impact | 0.3386 |
| 平均 confidence | 0.7423 |

事件分布：

| event_type | 数量 |
|---|---:|
| OTHER | 47,285 |
| EARNINGS | 10,689 |
| SHAREHOLDER | 7,362 |
| DIVIDEND_BUYBACK | 5,477 |
| FINANCING | 4,832 |
| RESEARCH_RATING | 4,442 |
| CAPEX_CAPACITY | 1,714 |
| POLICY_INDUSTRY | 1,005 |
| ORDER_CONTRACT | 870 |
| REGULATION_RISK | 613 |

已知边界问题（如资金流被标 FINANCING、非研报被标 RESEARCH_RATING、审批被标 REGULATION_RISK、学生过度使用 Policy/Research 等）按约定保留，未在推理阶段修改；详见 `docs/known-issues.md`。

## 3. 带模型特征的阶段 0 数据集

在 `data/stage0_full/dataset_model/` 生成新的 65,115 行样本表（不覆盖原 `dataset/`）：

| 项目 | 值 |
|---|---:|
| 样本表 | `stage0_samples.csv`（65,115 × 73 列；模型特征列已填充） |
| 股票 | 300 |
| 切分 | train 38,123 / valid 11,993 / test 14,999 |
| 模型量化记录加载 | **84,289** |
| 有文本锚点 | 29,744 / 65,115（45.68%） |
| 模型特征非空锚点 | **29,740** |
| 模型文本项平均覆盖 | 2.05 条/锚点 |

- 新模型特征列：`text_n_model`、`S_ext_model`、`I_ext_model`、`D_ext_model`、`bull_ratio_model`、`text_model_coverage`。
- 29,744 个有文本锚点中，29,740 个得到非空模型特征；剩余 4 个（均 601618，2026-08-19/20、10-19/20）虽然文本及模型定量记录存在，但当日权重和为 0，模型特征为空。
- 29,744 个有文本锚点的模型文本权重覆盖率为 1.0（即模型定量记录覆盖了参与聚合的文本）；4 个空值来自权重为 0，不是缺推理。
- 原 `dataset/`（规则特征版）仍保留；`dataset_model/` 为带模型特征版本，便于后续 KiT/融合实验。
- 模型特征文件：`data/stage1/qwen14b/full_infer/out/model_quant.jsonl`（84,289 条）；阶段 0 数据集：`data/stage0_full/dataset_model/stage0_samples.csv`（约 63MB）。

## 4. 文件

服务器：

- `/cold_disk/gaolinfei/pulse-stock/data/stage1/qwen14b/full_infer/out/model_quant.jsonl`（84,289 条）
- `/cold_disk/gaolinfei/pulse-stock/data/stage1/qwen14b/full_infer/out/model_quant_errors.jsonl`（0 条）
- `/cold_disk/gaolinfei/pulse-stock/data/stage1/qwen14b/full_infer/out/full_infer_summary.json`
- `/cold_disk/gaolinfei/pulse-stock/data/stage0_full/dataset_model/stage0_samples.csv`
- `/cold_disk/gaolinfei/pulse-stock/data/stage0_full/dataset_model/stage0_summary.json`
- 合并模型：`/cold_disk/gaolinfei/pulse-stock/models/Qwen2.5-7B-Instruct-lora-silver-merged/`（约 15GB）
- vLLM 环境：`/cold_disk/gaolinfei/pulse-stock/envs/vllm/`

本机副本：

- `output/stage1_full_infer/full_infer_summary.json`
- `output/stage0_full_model/stage0_summary.json`
- `output/known-issues.md`
- 本报告：`output/stage1-full-inference-report.md`

## 5. 后续

- 全量模型特征已生成，下一步可进入 KiT / 融合模型（后融合 vs 生成级控制）或先对模型特征做基线评测。
- 已知问题仍保留在问题登记中；若后续清洗银标或修改定义，应按新版本重训/重跑，不覆盖本次结果。
