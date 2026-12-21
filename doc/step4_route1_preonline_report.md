# Step 4 思路一：上线前检查报告

> 日期：2026-12-21  
> 目标：冻结当前 R-only A 候选，按 Step 4 课件思路一补公式、滚动验证和上线前检查。  
> 结论：**冻结完成；公式版与滚动验证完成；上线前检查未通过。**

## 1. 已冻结版本

- 冻结目录：`output/frozen_step4_v1/`
- 冻结标签：Git tag `freeze-step4-v1-20261221`
- 当前冻结候选：**R-only A + R+T+K 等权决策层 rank 融合**
  - R：18 维（原 7 + 规则事件占比 + 事件熵）
  - T：6 维（LoRA 模型文本）
  - K：7 维（KiT 路径统计）
  - 覆盖：187/300 只；test 1,869 行 / 10 个 5 日非重叠窗口
  - valid 0.0160 / test 0.1435

## 2. 课件公式版

实现：

```text
Z_in = 1.5 × μ_ret / (σ_vol × sqrt(40) + eps)
     + 2.0 × (P_up_kit − 0.5)

Z_ext = 0.8 × S_ext × I_ext / (1 + D_ext)

vol_gate = 1 / (1 + max(0, σ_vol / train_median(σ_vol) − 1))

P_fusion = sigmoid(vol_gate × (Z_in + Z_ext))
```

其中 `σ_vol` 用 KiT 的 `kit_realized_vol`，`μ_ret` 用 `kit_ret_mean`，`P_up` 用 `kit_p_up`。

### 全量分片 test 结果

| 公式文本分支 | valid RankIC | test RankIC | test AUC | test Brier |
|---|---:|---:|---:|---:|
| 规则文本 R | 0.0149 | −0.0124 | 0.5416 | 0.2983 |
| LoRA 模型文本 T | 0.0208 | **−0.0140** | 0.5410 | 0.2978 |

对照冻结候选：

| 模型 | valid | test |
|---|---:|---:|
| R-only A rank 融合 | 0.0160 | **0.1435** |
| 课件公式版（T） | 0.0208 | −0.0140 |

**课件公式版在 test 上没有正排序信号，反而略负；当前 R-only A rank 融合更好。**

## 3. 滚动验证

滚动设置：

- 33 个 5 日锚点窗口；
- 7 折，每折测试 3 个窗口；
- 训练集只使用测试窗口之前的窗口，并丢掉 1 个窗口做 embargo；
- 公式的 vol median 只用当折训练窗口；
- 共得到 21 个滚动 test 窗口 / 3,926 行。

结果：

| 模型 | 滚动 RankIC | 滚动 ICIR | 滚动 AUC | 滚动 Brier |
|---|---:|---:|---:|---:|
| 公式 T | −0.0013 | −0.0069 | 0.5434 | 0.2932 |
| 公式 R | −0.0013 | −0.0070 | 0.5429 | 0.2936 |
| R-only A rank 融合 | **0.0097** | 0.0444 | 0.5047 | 不适用（rank 分） |

### 滚动模态消融（PPT 第 13 页）

| 模型 | 新闻 only | KiT only | 两者都用 |
|---|---:|---:|---:|
| 公式版滚动 RankIC | −0.0319 | +0.0090 | −0.0013 |
| rank 融合滚动 RankIC | **+0.0305** | −0.0288 | +0.0097 |

这里也没有出现“两者都用稳定优于单独使用”：
- rank 融合里，新闻单独 0.0305 反而高于两者都用 0.0097；
- 公式版里，KiT 单独 0.0090 高于两者都用 −0.0013；
- 滚动 AUC：公式版两者 0.5434，rank 两者 0.5047。

关键结论：

- 冻结候选在单次 test 上的 0.1435 没有在滚动验证中复现；
- 滚动 RankIC 只有 0.0097，AUC 0.5047，基本接近随机；
- 公式版滚动 RankIC 为负，AUC 0.543 只是略高于随机；
- 当前结果更像**单次 test 窗口效应**，不像是稳定可上线的信号；
- **没有证据支持“多模态融合稳定优于单模态”**。

### PPT 第 13 页 f_in / f_ext 后融合检查

按课件第 13 页，用：

- `f_in`：KiT 7 个统计 + q_spread/q_skew 代理 + 最近跳空 + 成交量比 + 5-bar 收益
- `f_ext`：模型文本 S/I/D、条数、覆盖率

做一个 Ridge 后融合；valid 选 alpha，滚动用最后一窗做内部验证。

| 模型 | test RankIC | 滚动 RankIC | 滚动 AUC |
|---|---:|---:|---:|
| f_in + f_ext Ridge | 0.0543 | 0.0012 | 0.4936 |
| f_in + f_ext HistGradientBoosting | −0.1012 | −0.0717 | 0.4727 |

f_in/f_ext 后融合也没有在滚动中给出正信号；HistGradientBoosting 更差。

### 概率校准检查

公式版 P_fusion 在 valid 上做 Platt 校准，test 保持不动：

| 版本 | valid Brier | test Brier | test AUC | test 平均概率 |
|---|---:|---:|---:|---:|
| 原始 P_fusion | 0.2724 | 0.2978 | 0.5410 | 约 0.447 |
| Platt 校准 | 0.2393 | **0.2480** | 0.5410 | 0.4758 |

校准改善了 Brier，但没有改变排序能力（test RankIC 仍为负，AUC 约 0.541）。因此只能说明“概率数值可以校准”，不能说模型有正信号。

## 4. 未补齐项

本轮没有完成、但上线前仍需要：

1. **K=16**：当前严格路线仍是 K=8、steps=4；KiT runner 已支持后续补 q25/q75，但测试 GPU 都被占用，尚未重跑；
2. **q25/q75**：当前只存了 q05/q50/q95；代码已改为会输出 q25/q75，待 GPU 空闲后重跑；
3. **完整路径形状**：没有真实路径级最大回撤/偏度；
4. **300 只覆盖**：仍只有 187/300，113 只在 KiT instrument 表中缺失；
5. **f_in 的完整课件口径**：当前公式使用 KiT 的均值/波动/P_up，未包含课件提到的最近跳空、成交量等 f_in 项；
6. **概率校准**：公式版输出的 P_fusion 还未做样本外校准；
7. **自动报告**：公式版/当前候选还没有接入 Stage 4 的自动综合分析报告；
8. **线上接口**：未准备推理 API、特征缓存、前端映射；
9. **Stage 4 线上**：仍是 `rule-v1` 保底版，未替换。

## 5. 上线前检查结论

| 检查 | 状态 |
|---|---|
| 当前版本冻结 | 通过 |
| 课件公式实现 | 完成 |
| 单次 test 评估 | 完成 |
| 滚动验证 | 完成 |
| 课件公式优于 rank 融合 | **否** |
| 滚动后仍稳定为正 | **否（0.0097，AUC 0.5047）** |
| K=16 / q25/q75 | 未完成 |
| 300 只覆盖 | 未完成 |
| 概率校准 | 未完成 |
| 自动报告/API | 未完成 |
| 线上部署 | 未做 |

**上线前门槛：未通过。**  
当前最好的候选仍然是冻结的 **R-only A + R+T+K 等权 rank 融合**；但滚动验证显示信号很弱，不能上线，也不应把单次 test 的 0.1435 当作稳定结果。

## 6. 文件

- 冻结快照：`output/frozen_step4_v1/`
- 公式/滚动指标：`output/stage0_full_model/step4_route1_preonline.json`
- f_in/f_ext 检查：`output/stage0_full_model/step4_fin_postfusion.json`
- 校准检查：`output/stage0_full_model/step4_route1_calibration.json`
- 缺失 KiT instrument 名单：`output/stage0_full_model/missing_kit_instruments.csv`
- 上线前清单：`output/step4_route1_preonline_manifest.json`
- 样例综合报告：`output/step4_route1_sample_report.md`
- 脚本：`work/deepseek/amis/scripts/stage0_step4_route1.py`
- 本报告：`docs/step4-route1-preonline-report.md`
