# M3-simple：全特征简单模型上限测试

> 2026-12-25，服务器 CPU 运行；不依赖本地电脑，不改线上。  
> 代码：`stage5/m3_simple.py`；结果：`data/stage5/m3_simple.json`、`m3_simple_test_predictions.parquet`。

## 问题

把当前已提取的 R / T / K / 行情 / 2小时特征全部放在一起，先用简单模型（Ridge、HistGradientBoosting）做上限测试：

- 是特征提取/模型不够，还是数据信号本身就弱？
- 测试只使用真实 K16 的 train 3,876 / valid 2,384 / test 2,992 行。
- 特征：R 18、T 6、K 9、Market 53、RTK 33、ALL 87（含 M0 P_fusion）、ALL_noM0 86。
- Ridge alpha 与 Ridge/HGB 选择只用 valid RankIC；test 只做最终报告。
- 输入特征不含标签；按时间切分。

## 结果（test actual-K16）

| 特征组 | 特征数 | valid RankIC | test RankIC | test AUC |
|---|---:|---:|---:|---:|
| R 规则文本 | 18 | 0.0342 | 0.0763 | 0.5283 |
| T LoRA 文本 | 6 | 0.0275 | 0.0992 | 0.5073 |
| K KiT 统计 | 9 | −0.0142 | −0.1312 | 0.4501 |
| 行情/2h/30m/日线 | 53 | 0.0201 | −0.0417 | 0.4686 |
| R+T+K | 33 | 0.0053 | 0.0281 | 0.5182 |
| ALL（含 M0 P_fusion） | 87 | 0.0046 | −0.0041 | 0.4948 |
| ALL_noM0 | 86 | −0.0045 | −0.0188 | 0.4792 |

对照：

- M0 公式（直接 P_fusion）：valid RankIC 0.0887 / test 0.0411；test AUC 0.5784。
- M1 等权 Swarm：同 test actual-K16 上 test RankIC 0.1811 / AUC 0.5814。

## 结论

- **所有特征一起给 Ridge/HGB，test RankIC 反而接近 0，AUC 0.4948；没有超过随机，也没有超过 M0/M1。**
- R 单独 test 0.0763、T 单独 0.0992 有一点正信号，但 valid 偏弱；K/MKT 在 test 上为负；合并后信号被稀释/不稳定。
- 特征的方差和单特征信号表明“不是完全没提取出来”；但当前这套特征作为整体，在真实 K16 的简单线性/树模型上限并不高。
- 这不能证明数据必然没有信号，但说明：**当前特征提取的质量/信息量，或训练样本，是关键瓶颈；单靠继续加大模型不一定有用。**

这一结果支持下一步先改进特征提取（更丰富的 R/T/K 表示）而不是继续只给 Qwen 读15个数字。
