# KiT 接入 PoC 报告

> 日期：2026-12-21｜范围：KiT 官方代码/权重 + 我们 30m 数据的接入验证
> 结论：**KiT 已成功跑通单 case 与 10 股票小批量**；但官方权重只覆盖我们 300 只中的 **187 只**，且官方代码**没有新闻控制接口**，生成级控制仍需自研控制层。

## 1. 已获取资产

- 官方代码：<https://github.com/Luciferbobo/KiT>，本地 `/cold_disk/gaolinfei/pulse-stock/third_party/KiT`
- 官方权重：`Lucifer744/KiT_model` 的 `step_market_284M` bundle
  - `step_market_284M.pt`：1.1GB，284M 参数，训练截止 2025-12-31；对 2026 年是样本外
  - `instruments.json`：4,830 个标的（其中 A 股 3,914）
  - `stats.json`：ashare/30m 归一化统计
- 代码固定在 `KiT` 仓库 `main`（commit 见仓库），权重路径：
  `third_party/KiT/ckpt/step_market_284M/step_market_284M.pt`

## 2. 数据准备

- 将阶段 0 的 `raw_market/*_30m_full.json` 转成 KiT 需要的 parquet：`datetime/open/high/low/close/volume`
- 数据根：`/cold_disk/gaolinfei/pulse-stock/third_party/KiT/data_stage0/`
  - `ashare/30m/<code>.parquet`：**187 只匹配股票**
  - `instruments.json`、`stats.json`：使用 `step_market_284M` bundle 的同版元数据
  - `trade_dates.csv`：用 demo 日历 + 我们 30m 数据日期扩展到 2026-12-18
- KiT 30m 固定窗口：**历史 640 bars → 未来 40 bars**；我们的 30m 数据约 1,970 bars（2025-12-12 → 2026-12-18）
- 覆盖缺口：
  - 300 只股票中 **187 只**在 KiT 标的中（test 覆盖 9,349 / 14,999 行）
  - **113 只缺失**，包括 000001、000333、600519 等（官方 3,914 只 A 股标的中没有）
  - 因 30m 历史起点为 2025-12-12，约 2026 年上半年之前的早期 anchor 不满足 640 根历史；**test 段 2026-09-28 之后满足**

## 3. 跑通结果

### 单 case

`000063.SZ 30m 2026-10-15 11:30`：

- 历史 640 bars：2026-06-16 13:30 → 2026-10-15 11:30
- 预测未来 40 bars：2026-10-15 13:30 → 2026-10-22 11:30
- K=4，steps=16：约 3.3s
- K=16，steps=32：约 5.0s（模型加载约 17s；GPU2，24GB，bf16）
- 单 case 的预测中位收益 −3.91%，实际 +2.20%；仅验证 pipeline，不作效果结论
- 输出：`third_party/KiT/results/smoke2/`

### 10 股票小批量

同一 anchor `2026-10-15 11:30`，10 只匹配股票，K=4、steps=16：

- 10/10 成功，无报错
- 单 case 生成约 0.5–0.9s（模型加载后）
- 有真实未来 40 bars 对齐检查；实际收益与预测中位收益一一记录
- 输出：`third_party/KiT/results/pilot10/`

## 4. 当前限制

1. **标的不全**：187/300；方案二若要不缩样本，需要处理 113 只缺失 instrument（未知 embedding、同行业代理、或其他模型）——不能假装官方支持全部。
2. **控制接口不存在**：官方代码只有 `cfg_w` / `hist_cfg_w` 的 identity/history CFG，没有“新闻 → 5 类 K 线控制值”的接口；生成级控制需要在 `KlineDiT`/flow sampling 上新增条件控制层并训练/校准。
3. **早期历史不足**：30m 数据从 2025-12-12 开始，早于该日期 640 bars 不足的 anchor 不能跑 KiT；test 段够用。
4. **评测成本**：单 case 5s（K16/S32）；15k test × 多路径不能按 case 直接跑，需要批量/分片并实测吞吐。
5. **尚未做控制实验**：当前只是 KiT 生成基线，不是方案二控制结果。

## 5. 下一步

- 先决定 KiT 的覆盖策略：只做 187 只匹配股票，还是为 113 只补 instrument/代理；
- 写 30m 多股票 batch runner，测 187 股票 × test anchor 的吞吐；
- 在 `KlineDiT` 上设计并实现控制输入（u_bar/AdaLN 或控制模块），再做“无新闻/真实新闻/随机新闻/置换新闻”的对照；
- 与方案一 baseline 做同 test 的 head-to-head。

## 6. 文件

- 代码与权重：`/cold_disk/gaolinfei/pulse-stock/third_party/KiT/`
- 数据根：`/cold_disk/gaolinfei/pulse-stock/third_party/KiT/data_stage0/`
- smoke 单 case：`third_party/KiT/results/smoke2/`
- 10 股票 pilot：`third_party/KiT/results/pilot10/`
- 本机副本：`output/kit_poc/`（summary / meta）
