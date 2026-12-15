# A 股多源行情与场外情报系统（Pulse）

阶段三在阶段一、二的前后端分离看板上接入真实 A 股行情：实时报价、日/周/月 K 线、涨跌停与异常放量标记、资金流向、大盘与行业对比，以及可交互的 ECharts 金融图表。行情与技术指标不再使用 Mock 数据；阶段二的场外情报采集、清洗和持久化能力以独立视图保留。

**公网看板（CloudBase CloudRun）**：<https://pulse-stock-357917-13-1258728681.sh.run.tcloudbase.com>  
**本机看板**：<http://127.0.0.1:8000>

## 作业要求对照

| 作业要求 | 实现位置 | 当前验收证据 |
| --- | --- | --- |
| 接入 A 股真实历史/实时行情 | `backend/app/market.py`：腾讯实时报价、AkShare 日/周/月与分钟 K、腾讯/新浪/东方财富备用源 | 600519 实测：1 年日 K 250 根、分时 242 点、5 日 5 分钟 K 240 根 |
| 后端完成基础量化特征 | `backend/app/indicators.py` + `/kline` 的 `features` / `indicators` | MA、BOLL、MACD、RSI、收益、波动、上涨占比、q05–q95 分位等 |
| 前端渲染规范 K 线与成交量 | `frontend/src/charts/PriceChart.jsx`，ECharts 蜡烛图 + 成交量 + 十字光标 + 缩放 | `artifacts/phase3-dashboard.png`、`artifacts/phase3-tooltip.png` |
| 至少叠加展示 2 个技术指标 | K 线主图 MA/BOLL；副图 MACD、RSI | 页面默认展示 MA + MACD + RSI，BOLL 可开关 |
| 分时行情 | 腾讯 minute 接口 → `frontend/src/charts/IntradayChart.jsx` | `artifacts/phase3-intraday.png` |
| 自由发挥：资金流/大盘板块/异动/图表库 | 资金流、指数与行业对比、板块排名、涨跌停/放量标记、ECharts 5 | 页面资金流/对比/异动/板块面板 |
| 极简交付：代码 + 部署后看板 | 代码仓库本地提交并推送 GitHub + 本机单端口服务 + CloudBase CloudRun 公网部署 + 报告/截图/交付包 | 公网看板 <https://pulse-stock-357917-13-1258728681.sh.run.tcloudbase.com>；本机 <http://127.0.0.1:8000>；`artifacts/phase3-delivery.zip` |

## 阶段三能力

- **真实行情**：实时报价来自腾讯财经，历史 K 线由 AkShare 接入腾讯/新浪数据，并提供东方财富等备用源；接口返回 `source`、`is_stale` 和真实 `is_mock=false`。
- **K 线与成交量**：日 K、周 K、月 K、5 日 5 分钟 K，以及当日 1 分钟分时线；ECharts 蜡烛图 + 成交量柱 + 十字光标 + 缩放。
- **技术指标**：后端计算 MA5/10/20/60、BOLL(20,2)、MACD(12,26,9)、RSI6/12/24、量均线和量比；K 线主图可叠加 MA/BOLL，副图展示 MACD 与 RSI。
- **盘面量化特征**：近 1/5/20/60 日收益、20 日年化波动率、20 日上涨占比、近 20 日价格 q05–q95 分位、60 日最大回撤、5 日均换手率。
- **自动异动标记**：涨停/跌停（主板 10%、创业板/科创板 20%、北交所 30%、ST 5%，结合收盘接近最高/最低价判断）、异常放量、跳空、大幅波动；图表和侧栏均可点击定位。
- **资金流向**：近 60 个交易日主力净流入及超大/大/中/小单结构；主源为 AkShare/东方财富，失败时降级新浪「全单净流入」口径并在界面明确标注。
- **大盘 / 板块对比**：个股与沪深300、上证指数、深证成指、所属行业指数的归一化净值对比；行业指数支持东方财富与同花顺行业指数备用源。
- **板块行情**：行业涨幅领先、领跌与主力净流入排名，带来源标识。
- **阶段二保留**：巨潮公告、东方财富新闻与搜索发现、原文/清洗文对照、双键去重、CloudBase PostgreSQL 与 GitHub Actions 定时任务逻辑不变。

Step 3 PPT 对「行情/交易日历整理」和「收益、波动、上涨占比、价格范围」的要求，已落到 `features` 返回结构与侧栏「盘面量化特征」中；所有指标只使用截至当前 K 线的历史窗口，并显式标注不使用未来数据，为后续与场外文本按时间对齐、训练或融合预测保留数据基础。

## 本地部署（单端口）

需要 Node.js 18+ 与 Python 3.11+（AkShare 1.20.78 要求 Python ≥ 3.11.5）。

先构建前端：

```bash
cd frontend
npm install
npm run build
```

再启动后端：

```bash
cd ../backend
python -m venv .venv
# Windows: .venv\Scripts\activate    Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

访问 <http://127.0.0.1:8000> 即可看到阶段三看板，API 文档位于 <http://127.0.0.1:8000/docs>。生产构建后的页面与 API 由同一个 FastAPI 服务提供，不需要跨域配置。也可以在项目根目录直接运行 `run-local.bat`（Windows）或 `run-local.sh`，脚本会在缺少构建产物或依赖时自动安装。

开发时可在 `frontend` 目录运行 `npm run dev`，Vite 会把 `/api` 代理到 `localhost:8000`。

## API

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| GET | `/api/v1/health` | 数据源状态；`quotes/history` 均为 `live`，`is_mock=false` |
| GET | `/api/v1/stocks/search?q=宁德` | A 股/指数搜索（东方财富 suggest，静态兜底） |
| GET | `/api/v1/stocks/{symbol}/quote` | 实时报价；成交量单位股、成交额单位元、市值单位亿元 |
| GET | `/api/v1/stocks/{symbol}/kline?period=day&range=1Y&adjust=qfq` | K 线 + 指标 + 特征 + 异动；`period` 支持 `day/week/month/1m/5m/15m/30m/60m`，`range` 支持 `1M/3M/6M/1Y/2Y/5Y`（分钟线为 `1D/5D`），`adjust` 支持 `qfq/none/hfq` |
| GET | `/api/v1/stocks/{symbol}/intraday` | 当日 1 分钟分时（价格、均价、分钟成交量/额、涨跌幅） |
| GET | `/api/v1/stocks/{symbol}/moneyflow` | 个股资金流（主力/超大/大/中/小单）与 5/10/20 日汇总 |
| GET | `/api/v1/stocks/{symbol}/comparison?range=6M` | 个股与指数、所属行业指数归一化对比（起点=100） |
| GET | `/api/v1/stocks/{symbol}/profile` | 公司概况、行业分类、行业板块代码、上市日期 |
| GET | `/api/v1/market/overview` | 主要指数实时行情与市场阶段（交易中/午间休市/已收盘/盘前/休市） |
| GET | `/api/v1/market/sectors` | 行业涨幅领先/领跌与资金流入排名 |
| GET | `/api/v1/stocks/{symbol}/history?range=1M` | 阶段一/二旧接口兼容别名，映射到 `/kline` |
| POST | `/api/v1/intel/fetch` | 抓取公告/新闻/搜索并按双键幂等写入 |
| GET | `/api/v1/intel?query=600519` | 读取已保存原文与清洗稿，支持来源过滤和排序 |

代码支持 `600519`、`sh600519`、`600519.SH`、`SH000300`、`SZ399001` 等写法；`000001` 默认按平安银行（深市股票）处理，上证指数请写 `SH000001`。

## 数据源与降级

| 数据 | 首选 | 备用/降级 |
| --- | --- | --- |
| 实时报价 | 腾讯财经 `qt.gtimg.cn` | 东方财富 `ulist.np` |
| 日/周/月 K | AkShare → 腾讯 `stock_zh_a_hist_tx` / `index_zh_daily_tx` | 腾讯 fqkline → 东方财富 K 线 → AkShare 东方财富 |
| 5/15/30/60 分钟 K | AkShare → 新浪 `stock_zh_a_hist_min_sina` | 东方财富分钟 K |
| 当日分时 | 腾讯分时 minute query | AkShare → 新浪 1 分钟线 |
| 个股资金流 | AkShare → 东方财富个股资金流 | 东方财富 fflow → 新浪资金流（全单口径） |
| 行业指数 | 东方财富行业指数 K 线 | AkShare → 同花顺行业指数 |
| 行业板块排名 | 东方财富行业板块 clist | AkShare → 新浪行业 |
| 个股资料 | 东方财富 F10 | 降级为空资料，不影响行情 |
| 搜索 | 东方财富 suggest API | 静态热门/指数兜底 |

所有上游请求都经过内存 + 磁盘缓存，默认目录为 `backend/data/market_cache/`（可用 `MARKET_CACHE_DIR` 覆盖）；上游失败时优先返回最近一次成功快照，并在响应和界面中标注 `is_stale` /「缓存快照」，不会伪造价格。公开行情接口会限流或无预告变更，因此代码对同一数据保留多源回退。

## 指标与异动口径

- **MA**：收盘价简单移动平均 5/10/20/60 日。
- **BOLL(20,2)**：20 日均值为中轨，上下轨为中轨 ± 2 倍总体标准差（`ddof=0`）。
- **MACD(12,26,9)**：`DIF=EMA12-EMA26`、`DEA=DIF` 的 9 日 EMA、柱=`2×(DIF-DEA)`（通达信口径）。
- **RSI(6/12/24)**：Wilder 平滑（等价于通达信 `SMA(X,N,1)`）。
- **成交量**：量均线 MA5/MA10，量比 = 当前成交量 / 前 5 根均量（不包含当前 K 线）。
- **异动**：涨停/跌停按板块涨跌幅限制并检查收盘接近最高/最低价；异常放量 ≥ 2 倍前 5 根均量（分钟线 3 倍）；大幅波动 ≥ 5%；跳空 ≥ 3%。
- **特征**：所有窗口指标均由后端 pandas/numpy 计算，先向历史多取预热数据再切片，确保展示区间起点的 MA60/MACD 等已预热完成。

## 测试与验收

```bash
cd backend
.venv\Scripts\python.exe -m unittest discover -s tests -v   # Windows
# 或 python -m unittest discover -s tests -v
cd ../frontend
npm run build
```

当前 38 项后端单元测试通过（指标、特征、涨跌停规则、行情解析、指数对比、市场阶段、缓存 TTL、阶段二情报）；前端生产构建通过。使用 Edge headless + Puppeteer 对页面做了交互验证：日 K/周 K/月 K/5 日/分时切换、MA/BOLL 开关、十字光标提示、搜索「宁德时代」、切换沪深300 指数、红绿配色切换、异动点击定位、阶段二情报视图、移动端 390px 宽度无横向溢出，浏览器控制台无错误。CloudBase 公网版本 `pulse-stock-010` 已用 600519 验证 `/quote`、`/kline`、`/intraday`、`/moneyflow`、`/comparison`、`/market/sectors` 等接口返回正常，`/api/v1/health` 的 `quotes/history` 均为 `live` 且 `is_mock=false`。

## 阶段二：A 股场外情报

系统提供三类真实来源：巨潮资讯上市公司公告（下载 PDF 并抽取全文）、东方财富财经新闻以及东方财富搜索发现。搜索/新闻源如果只提供摘要，会按摘要标注；页面使用纯文本呈现原文与清洗稿，并保留可核验的来源/PDF 链接。

`POST /api/v1/intel/fetch` 接受 `{ "query":"600519", "limit":10, "sources":["cninfo","eastmoney_news","eastmoney_search"] }`；`GET /api/v1/intel?query=600519&sort=time` 读取已保存记录，支持来源过滤及 `time`、`relevance`、`hot` 排序。热度是可解释的相关性/72 小时新鲜度估算，不代表平台阅读或互动量。

本地默认 SQLite 位于 `backend/data/stock_intel.db`，可用 `STOCK_INTEL_DB_PATH` 改路径。CloudRun 使用 CloudBase PG 持久化，迁移文件位于 `cloudbase/migrations/`；稳定来源指纹 `content_hash` 和按清洗文本计算的 `text_hash` 共同幂等去重。容器本地磁盘不作为持久数据存储。PG 服务密钥仅通过 CloudRun 环境变量 `CLOUDBASE_APIKEY` 注入。Tavily 搜索为可选源，需后端配置 `TAVILY_API_KEY`；当前实时搜索由东方财富 API 提供。

GitHub Actions 工作流 `.github/workflows/intel-scheduled.yml` 每 10 分钟以 HMAC 签名请求 CloudRun；CloudRun watchlist 为 600519，三个来源均启用。页面 `/api/v1/intel/status` 显示启用状态与最近运行结果。阶段二线上验收与截图保存在 `artifacts/phase2-600519-*.png`。

## 云部署

项目使用腾讯云 CloudBase CloudRun 部署：根目录 `cloudbaserc.json` 指定环境 `boring-anaconda-d7f9lwb9dbc8bf41` 与 `pulse-stock` 服务，`Dockerfile` 将 React/Vite 静态页面和 FastAPI API 打包到同一个容器，监听 9000 端口。阶段三已完成一次源码部署，公网服务版本为 `pulse-stock-010`（2026-12-15），原有 CloudBase PostgreSQL 情报持久化、`INTEL_SCHEDULER_SECRET`、watchlist 等环境变量保持不变；部署后 `/api/v1/health` 返回 `quotes/history/intel=live`，阶段三前端静态资源 `index-D80QOFkV.js` 已上线。后续更新可在具备 CloudBase 登录态的环境执行：

```bash
cloudbase cloudrun deploy --env-id boring-anaconda-d7f9lwb9dbc8bf41 \
  --service-name pulse-stock --source . --port 9000 --force --yes --wait
```

`backend/render.yaml` 与 `frontend/vercel.json` 仍保留为备选托管平台配置。

## 交付状态

- **公网看板**：<https://pulse-stock-357917-13-1258728681.sh.run.tcloudbase.com>（阶段三，CloudRun 版本 `pulse-stock-010`）
- **公网 API 文档**：<https://pulse-stock-357917-13-1258728681.sh.run.tcloudbase.com/docs>
- 本机访问：<http://127.0.0.1:8000>（运行服务时可用）
- 本机 API 文档：<http://127.0.0.1:8000/docs>
- GitHub 仓库：[Mumufei/pulse-stock](https://github.com/Mumufei/pulse-stock)
- 阶段三公网部署截图：[`artifacts/phase3-remote.png`](artifacts/phase3-remote.png)
- 阶段三交互式看板截图：[`artifacts/phase3-dashboard.png`](artifacts/phase3-dashboard.png)、[`artifacts/phase3-tooltip.png`](artifacts/phase3-tooltip.png)、[`artifacts/phase3-intraday.png`](artifacts/phase3-intraday.png)、[`artifacts/phase3-index.png`](artifacts/phase3-index.png)、[`artifacts/phase3-intel.png`](artifacts/phase3-intel.png)、[`artifacts/phase3-mobile.png`](artifacts/phase3-mobile.png)
- 阶段三一页报告：[`doc/phase3_final_report.pdf`](doc/phase3_final_report.pdf)，XeLaTeX/Tectonic 源文件为 [`doc/phase3_final_report.tex`](doc/phase3_final_report.tex)；课程字体资源位于 `doc/report_assets/`
- 阶段二报告与证据包：[`doc/phase2_final_report.pdf`](doc/phase2_final_report.pdf)、[`artifacts/phase2-delivery.zip`](artifacts/phase2-delivery.zip)
- GitHub Actions 十分钟任务：[运行记录](https://github.com/Mumufei/pulse-stock/actions/runs/48059139982)
