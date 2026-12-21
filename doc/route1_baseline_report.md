# 方案一（后融合）基线报告

> 日期：2026-12-21｜范围：65,115 行 `dataset_model`，无 KiT stats
> 本报告只做方案一后融合 baseline；不改线上、不改银标。

## 1. 设置

- 数据：`data/stage0_full/dataset_model/stage0_samples.csv`
- 切分：train 38,123 / valid 11,993 / test 14,999；严格按时间切分，test 不参与拟合/挑选
- 特征组：
  - `market_only`
  - `rule_text_only`
  - `model_text_only`
  - `market_plus_rule_text`
  - `market_plus_model_text`
  - `market_plus_rule_model`
  - `rule_plus_model_text`
- 模型：
  - **Ridge**：按原 `stage0_baseline_metrics` 做法，用 valid 选 alpha，再 train+valid 重拟合
  - **HistGradientBoostingRegressor**：3 组超参数，用 valid 选最佳，再 train+valid 重拟合
- **本报告没有 KiT stats**；严格意义上的“KiT 后融合”还需等 KiT 接入。

## 2. 结果（RankIC 均值）

### Ridge

| 特征组 | valid RankIC | test RankIC | test RankIC IR | test 方向准确率 | test AUC |
|---|---:|---:|---:|---:|---:|
| market_only | 0.0074 | −0.1346 | −0.4117 | 45.94% | 0.4451 |
| rule_text_only | 0.0209 | 0.0696 | 0.3538 | 51.04% | 0.5110 |
| model_text_only | 0.0136 | **0.0743** | 0.3632 | 51.81% | 0.5072 |
| market_plus_rule_text | 0.0267 | −0.1234 | −0.4266 | 47.20% | 0.4439 |
| market_plus_model_text | 0.0209 | −0.1342 | −0.4272 | 46.88% | 0.4378 |
| **market_plus_rule_model** | **0.0276** | −0.1243 | −0.4272 | 47.09% | 0.4429 |
| rule_plus_model_text | 0.0227 | 0.0660 | 0.3333 | 51.28% | 0.5090 |

### HistGradientBoosting

| 特征组 | valid RankIC | test RankIC | test RankIC IR | test 方向准确率 | test AUC |
|---|---:|---:|---:|---:|---:|
| market_only | −0.0214 | −0.0905 | −0.3042 | 48.08% | 0.4718 |
| rule_text_only | −0.0009 | 0.0218 | 0.2406 | 50.31% | 0.5019 |
| model_text_only | −0.0269 | 0.0414 | 0.4444 | 49.94% | 0.5096 |
| market_plus_rule_text | −0.0059 | −0.0940 | −0.2949 | 48.34% | 0.4682 |
| market_plus_model_text | 0.0001 | −0.0633 | −0.2191 | 48.58% | 0.4853 |
| market_plus_rule_model | −0.0014 | −0.0895 | −0.2791 | 48.27% | 0.4710 |
| rule_plus_model_text | −0.0075 | 0.0401 | 0.3512 | 51.40% | 0.5110 |

## 3. 结论

1. **按 valid 选出的“最佳”方案一 baseline 是 Ridge + market_plus_rule_model**：valid RankIC 0.0276，但 test RankIC **−0.1243**；不能把它当作有效策略。
2. **测试集上唯一有正信号的是文本特征单独使用**：模型文本 test RankIC 0.0743，略高于规则文本 0.0696；但绝对值仍低，且 valid 很弱。
3. **市场特征在此测试期是负向的**，把市场特征并入文本后会掩盖文本信号；HGB 没有改善，整体弱于 Ridge。
4. **方案一 baseline 目前只能作为对照/保底**，不足以支撑“后融合已经有效”的判断；严格版还需 KiT stats。
5. 未改线上；线上仍为 `rule-v1`。

## 4. 文件

- 指标 JSON：`data/stage0_full/dataset_model/route1_baseline.json`（本机副本 `output/stage0_full_model/route1_baseline.json`）
- HGB 的 `market_plus_model_text` 测试预测：`data/stage0_full/dataset_model/route1_market_plus_model_text_test_predictions.csv`
- 脚本：`work/deepseek/amis/scripts/stage0_route1_baseline.py`

## 5. 下一步

- 方案一可作为后续方案二的 frozen 对照；
- 若继续方案二，先接入 KiT，再做同一 test 上的 head-to-head；
- 方案一若要成为主交付，还需要 KiT stats 以及更好的融合/验证策略。
