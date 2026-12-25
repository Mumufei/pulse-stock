# Pulse 阶段五 Swarm 决策模型卡

| 项目 | 内容 |
|---|---|
| 模型编号 | **M1** |
| 模型 / 版本 | Pulse 阶段5 Swarm 决策模型（stage5-swarm-v1；36角色等权；5日 top30 回测） |
| 日期 / 记录者 | 2026-12-25 / DeepSeek |

## 1. 任务

- **输入：** 沪深300股票在交易日 11:30 锚点前的行情特征（30分钟、2小时、日线）、该股票前48小时内的新闻公告特征，以及可用的 KiT K16 路径统计或显式日线代理。
- **输出：** 每个股票-锚点一张决策 ticket：`mu_swarm`（−1到1，正值偏多、负值偏空）、`action`（BUY/SELL/HOLD）、`target_weight`（BUY 时0到1，SELL=0，HOLD=null）、`stop_loss_pct`、`take_profit_pct`、`horizon_bars=40`；同时输出 \(H_{\text{norm}}\)、`polar`、`p_max`、`gate_reason` 和排名前列的驱动特征，并生成一段简短的诊断判断报告（结论、证据、主要驱动、边界）。它是研究决策输出，不是未来实际收益，也不是投资建议。
- **模型：** 36个固定规则角色（6原型 × 3观察周期 × 2风险偏好）独立打分，按有效权重聚合成统计量，再经过阈值门控、事件风险否决和仓位上限得到交易 ticket，最后由固定5日 top30 等权回测规则评价。
- **任务类型：** 规则化多角色集成排序与决策评分（无梯度训练）。
- **目标：** 将阶段4的多模态研判转换为可复现的 BUY/SELL/HOLD 动作、目标仓位和可审计的历史回测。
- **评价指标：**
  - **RankIC：** 每个锚点日内对300只股票计算 `mu_swarm` 与未来40根30分钟bar收益的 Spearman 相关，再对日期等权平均；−1到1，越高越好。
  - **AUC：** `mu_swarm` 对 `label_dir` 的 ROC AUC；0.5为随机，越高越好。
  - **方向准确率：** `mu_swarm>0` 与 `label_dir` 相同的比例；越高越好。
  - **回测：** test 期总收益、年化收益、最大回撤、Sharpe、胜率、相对基准超额；越高或越低按其定义。

## 2. 数据

数据为2026年沪深300（300只股票）的30分钟多模态样本：300只、218个11:30锚点日、65,115行。行情为真实30分钟K线，文本来自东方财富新闻与巨潮公告，KiT 使用官方30分钟模型 `step_market_284M` 的统计或日线代理。

| 数据流 | 采集方法 | 数据处理 |
|---|---|---|
| **30分钟行情** | 300只A股真实30分钟K线；每个锚点取11:30；5个交易日非重叠抽样；187只原生 KiT instrument、113只 raw30m fallback | 每锚点前640根30分钟bar供KiT使用；30分钟特征按锚点前数据构造；锚点后40根仅用于生成标签。113只 fallback 的 `vocab_index=0`、`sector=0`。 |
| **2小时特征** | 同一份30分钟K线；上午/下午各4根30m bar合成一个2小时bar | 在锚点前用 `merge_asof(..., direction=backward)` 匹配已完成2h bar；构造 `h2_ret_4/20`、`h2_vol_20`、`h2_ma20_gap`、`h2_boll_pos`、`h2_macd_norm`、`h2_rsi12`、`h2_volume_ratio`。 |
| **新闻公告** | 东方财富新闻70,170条 + 巨潮公告14,119条，共84,289条；2026年内；`available_at` 可用 | 只取锚点前48小时内的文本；`available_at≤anchor_ts`；相关性≥0.45、去重；规则版和Qwen LoRA文本特征沿用阶段4。 |
| **KiT 覆盖** | 官方 `step_market_284M` 的30分钟统计：K=16、steps=4、未来40根bar；真实统计9,252行/33日 | 缺失日期的代理：`kit_ret_mean=d_mu_ret_20d`、`kit_p_up=d_p_up_20d`、`kit_realized_vol=d_sigma_vol_20d`、`kit_ret_std=d_vol20_ann`、`kit_q25/q75=d_mu_ret_20d±0.5·d_sigma_vol_20d`、`kit_q05/q95=±1.645·d_sigma_vol_20d`；逐行标记 `kit_source=actual/proxy`。 |
| **标签** | 锚点后40根30分钟bar（约5交易日）收盘价相对锚点价收益；`label_fwd_40bar_ret`；`label_dir` 是否大于0 | 只用于评价；不进入任何角色特征。 |

- **数据划分：** train 128日/38,123行（2026-01-05→2026-07-16）、valid 40日/11,993行（2026-07-24→2026-09-17）、test 50日/14,999行（2026-09-28→2026-12-11）；按时间顺序，不随机打乱。真实KiT仅33/218个锚点日。
- **标准化：** 每个锚点日、每个特征做截面 rank 标准化 \(z=2\cdot rank\_pct-1\)；缺失填0；该日非缺失股票少于20只时全部填0。角色权重和阈值只用 train/valid 设定，test 不参与选择。

## 3. 模型结构

本卡模型是 **36角色等权 Swarm 主模型**；角色信誉加权、单角色和不同观察周期子集为同读出对照。36张角色卡分成6个原型、3个观察周期、2个风险档；每个角色使用自己的特征子集和固定权重，互不可见。36个角色中同一原型×观察周期的 LOW/HIGH 两档分数相同（风险只改变阈值和目标上限），因此相关矩阵有18对相关系数为1。

![Pulse 阶段五 Swarm 架构](../figures/pulse-stage5-swarm-architecture.png)

### 3.1 主模型：36角色等权 Swarm

| 模块 | 输入 | 运算 | 输出 |
|---|---|---|---|
| **角色特征标准化** | 300只股票在同一锚点日的行情/文本/KiT特征；各原型和观察周期使用不同特征子集 | 逐日截面 `rank_pct` → \(z=2pct-1\)；缺失/非缺失<20的日期置0；角色按固定权重求 \(s=\sum w_f z_f\) | 每个角色每个股票-锚点一个评分 \(s\in[-1,1]\) |
| **独立投票（36 Role Cards）** | 各角色的评分；风险档阈值 | `BUY` if \(s\ge\theta_{buy}\)；`SELL` if \(s\le\theta_{sell}\)；否则 `HOLD`；`confidence=|s|`；`target_pos=target_cap·(0.5+0.5|s|)`（仅BUY）；记录 `primary_driver`、`driver_z`、`feature_source` | 36张票/股票-锚点；主模型共2,344,140张票 |
| **有效权重聚合** | 活跃角色的 `confidence`、`action`、`target_pos`、`risk` | 有效权重 \(eff=\frac{w_r c_r}{\sum w_r c_r}\)（权重全0时等权）；\(P_{buy},P_{hold},P_{sell}\) 为对应动作的有效权重和；\(\mu=P_{buy}-P_{sell}\)；\(H_{norm}=-\sum P_k\log P_k/\log3\)；\(Polar=4P_{buy}P_{sell}\) | `mu_swarm`、`h_norm`、`polar`、有效角色数；均值按个股-锚点汇总 |
| **仓位与不确定性** | BUY角色的 `target_pos`；有效权重；`kit_realized_vol`、`d_sigma_vol_20d` | BUY角色的加权截尾均值（±10%尾）+B=500 bootstrap 95% CI；\(p_{max}=|\mu|(1-0.5Polar)(1-0.5H)min(1,\sigma^*/\sigma)\)；`sigma*` 为 train 的 `kit_realized_vol` 中位数 | `target_pos_buy`、CI、`p_max`；`target_weight=min(target_pos_buy,p_max,max_position)`（仅BUY） |
| **CIO规则门控** | `mu`、`polar`、`h_norm`、有效角色数、目标仓位、`rule_event_*` | BUY要求 \(\mu\ge0.20\)、Polar≤0.60、H≤0.80、有效角色≥5、目标仓位>0；SELL要求 \(\mu\le-0.20\)；否则HOLD；REGULATION_RISK/SHAREHOLDER_RISK 超阈值时BUY转HOLD（RAG_VETO） | `action`、`gate_reason`、`target_weight`、`stop_loss_pct`；HOLD=当前仓位 null |
| **诊断报告** | 聚合 ticket 的 `action`、`gate_reason`、角色数、`mu`、H、Polar、p_max、驱动特征 | 固定模板，只复述该 ticket；不产生新预测、不改动作 | `diagnostic_report_*.md` / `.json`：结论、证据、主要驱动、风险边界 |
| **组合回测（评价）** | test期Swarm ticket、30分钟开盘价、行业/涨跌停规则、费用配置 | test内每5日调仓；BUY按mu降序取top30等权；13:30开盘执行；买卖费用、滑点、T+1/涨跌停/停牌规则；期末最后一段为部分窗口 | 净值、回撤、trades、收益/风险指标 |

- **可训练参数：** 本主模型无梯度可训练参数；36张角色卡的特征权重、阈值、风险档及门控系数均为规范固定值。等权主模型的 `w_r=1`。角色信誉对照的权重由训练+验证窗的 pooled RankIC 规则化求得，但不是主模型，不参与本卡结果选择。
- **模型输出：** 每个股票-锚点的 `mu_swarm`（−1到1）、`action`（BUY/SELL/HOLD）、`target_weight`（BUY可>0，SELL=0，HOLD=null）、`stop_loss_pct`、`take_profit_pct`、`horizon_bars=40` 以及 gate/驱动解释。输出是研究决策，不是收益保证。

### 3.2 对照模型

- **角色信誉加权 Swarm：** 在训练+验证窗（valid最后5日冷却剔除）按角色 pooled RankIC 得到 \(z\)，\(w_r=\mathrm{clip}(1+0.25z,0.5,1.5)\) 归一化后替换等权；test 不参与权重拟合。
- **最优单角色（按 valid 选）：** `SWARM_REVERSAL_1D_HIGH`；valid RankIC 0.1445、test −0.0032。
- **观察周期子集：** 30M、2H、1D 三组角色分别取均值；test RankIC 分别为 0.1250、0.1152、0.1005（仅消融）。
- **KiT 覆盖子集：** 同一自动聚合结果中取 `kit_source=actual` 与 `proxy` 的 test 子集；test RankIC 分别为0.1811（2,992行/10日）和0.1102（12,007行/44日）。

## 4. 损失函数

本模型**没有梯度训练损失**：角色权重、阈值、风险偏好和目标上限均为规范固定值，未通过反向传播拟合；等权主模型的角色权重为 `w_r=1`。角色信誉对照用训练/验证窗的 pooled RankIC 作为权重分配的启发式，不是损失函数；主模型仍选择等权版本。

主模型不做训练，故没有 \(\mathcal{L}\) 公式、正则项或优化目标；回测中的费用、滑点和约束是交易模拟规则，不是损失。

## 5. 优化与训练配置

- **训练方式：** 无梯度训练；36张角色卡和Aggregator均按固定规则初始化并运行；仅数据预处理（2小时特征、截面标准化、KiT代理）和评价回测是计算流程。
- **优化器 / 学习率 / 计划：** 无（不适用）。角色权重/阈值未学习。
- **batch size / steps / epochs / 早停：** 无（不是神经网络训练）。评价回测固定为 test 10次调仓、每次5日。
- **初始化：** 无预训练权重；角色卡、阈值和门控参数来自固定规范。角色信誉对照的权重可由脚本重算。
- **随机种子 / 重复：** `random_seed=20261225`；仅用于 BUY `target_pos` 的 bootstrap 重采样（B=500）。无训练随机性；单一历史路径。
- **计算环境：** 离线 Python 3.12（numpy/pandas/scipy/scikit-learn/pyarrow）CPU 环境，无 GPU 训练；使用冻结的阶段4行情、文本和KiT统计。
- **选择约束：** 主模型等权 vs 信誉加权按 **valid RankIC** 选择（等权 −0.0704 优于信誉 −0.0796）；test 只评估。阈值/风险档不根据 test 调整。

## 6. 评价

**信号评价（主模型按valid选）：**

| 模型 / 方法 | 实际送入模型 / 读出的特征或处理 | valid RankIC ↑ | test RankIC ↑ | test AUC ↑ | test 方向准确率 ↑ |
|---|---|---:|---:|---:|---:|
| **等权 Swarm（本卡主模型）** | 36个角色等权；6原型×3周期×2风险；`mu_swarm` | **−0.0704** | **0.1112** | **0.5517** | **0.5342** |
| 角色信誉加权 Swarm | 同36角色；valid RankIC 启发式权重 | −0.0796 | 0.1209 | 0.5542 | 0.5368 |
| 最优单角色（按valid选） | `SWARM_REVERSAL_1D_HIGH` | 0.1445 | −0.0032 | 0.5059 | 0.5038 |

**组合回测（test 2026-09-28 → 2026-12-11）：**

| 策略 / 基准 | 总收益 | 年化收益 | 最大回撤 | Sharpe | 相对300等权超额 | 胜率 | 费用拖累 |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Swarm top30 等权（本卡模型）** | **+1.35%** | **6.93%** | **−3.41%** | **0.7893** | **+8.84pp** | **50.33%** | **1.02%** |
| 300只等权 buy&hold | −7.49% | — | — | — | 0 | — | — |

test 50个交易日、10次5日调仓、300笔成交；13:30下一根30分钟bar开盘执行；费用含佣金2.5bp/边、过户费0.1bp/边、印花税5bp仅卖、滑点10bp/边；净值按调仓期期末计量。valid（−0.0704）与test（+0.1112）方向不一致，test仅单段50日；回测未模拟止盈止损，未实现 Walk-Forward、LLM角色、RAG检索和沪深300价格指数基准。

## 附件

- **代码：** `work/deepseek/amis/stage5/`（`data.py`、`swarm.py`、`backtest.py`、`run.py`）；提交 `b6ec394`；服务器薄入口 `code/amis/scripts/stage5_run.py`。
- **数据 / 特征：** 服务器 `/cold_disk/gaolinfei/pulse-stock/data/stage0_full/dataset_model/stage0_samples.csv` 与同目录KiT/事件特征；阶段5覆盖清单与代理口径见 `output/stage5/coverage_report.json`、`protocol.md`。
- **配置 / 指标 / 日志：** `work/deepseek/amis/stage5/config.yaml`；`output/stage5/metrics.json`、`signal_metrics_equal.json`、`signal_metrics_reputation.json`、`ablation.json`、`reputation.json`、`role_cards.json`、`stage5_stats.json`。
- **投票 / 汇总：** `output/stage5/votes.parquet`（2,344,140张投票）、`aggregate.parquet`（65,115张ticket）、`backtest_equity.csv`、`trades.csv`。
- **架构图：** `output/model-cards-20261225/figures/pulse-stage5-swarm-architecture.png`。
- **报告 / 复盘：** `output/stage5/swarm_report.md`、`phase5_review.md`、`protocol.md`、`demo_script.md`、`README.md`。
- **诊断报告示例：** `output/stage5/diagnostic_report_600519.md`（600519，2026-12-11 11:30，HOLD / HIGH_ENTROPY）。
