# A 股多源场外情报系统

阶段二在 React/Vite + FastAPI 股票看板上接入真实 A 股场外信息：巨潮资讯公告全文、东方财富财经新闻与搜索发现，支持文本清洗、双键去重、CloudBase PostgreSQL 持久化、原文/清洗文对照和每 10 分钟自动采集。行情报价与历史 OHLCV 仍是明确标注的 Mock 数据；情报接口来自真实数据源。系统在线运行于 [CloudBase CloudRun](https://pulse-stock-357917-13-1258728681.sh.run.tcloudbase.com)。

## 本地部署（单端口）

需要 Node.js 18+ 与 Python 3.10+。先构建前端：

```bash
cd frontend
npm install
npm run build
```

再启动本地服务：

```bash
cd ../backend
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

访问 <http://127.0.0.1:8000>，API 文档位于 <http://127.0.0.1:8000/docs>。生产构建后的页面和 API 由同一个 FastAPI 服务提供，不需要单独配置跨域。开发时也可在 `frontend` 目录运行 `npm run dev`，Vite 会把 `/api` 请求代理到 `localhost:8000`。内置 SZ399001、SH000001、AAPL、NVDA、TSLA、00700.HK；未收录的代码也会生成稳定的 Mock 行情。

## API

- `GET /api/v1/health`，返回 `{ "data_source": { "quotes":"mock", "intel":"live" } }`
- `GET /api/v1/stocks/search?q=AAPL`
- `GET /api/v1/stocks/{symbol}/quote`
- `GET /api/v1/stocks/{symbol}/history?range=1M`（周期：1D、5D、1M、1Y）
- `POST /api/v1/intel/fetch`，JSON 可指定 `sources`，抓取选定信息源并按 `INTEL_STORE` 配置幂等写入 SQLite/CloudBase PG
- `GET /api/v1/intel?query=600519`，读取已保存原文和清洗稿

## 阶段二：A 股场外情报

系统提供三类真实来源：巨潮资讯上市公司公告（下载 PDF 并抽取全文）、东方财富财经新闻以及东方财富搜索发现。搜索/新闻源如果只提供摘要，会按摘要标注；页面使用纯文本呈现原文与清洗稿，并保留可核验的来源/PDF 链接。搜索关键词可输入 6 位代码或公司名称。抓取源故障会独立显示，不会生成 Mock 情报。

运行本地服务后，可在“场外情报”面板查询和抓取，也可用命令行核验巨潮公告原文：

```bash
cd backend
python -m app.intel 600519 --limit 10 --save-raw tests/fixtures/cninfo_600519.json
```

`POST /api/v1/intel/fetch` 接受 `{ "query":"600519", "limit":10, "sources":["cninfo","eastmoney_news","eastmoney_search"] }`；`GET /api/v1/intel?query=600519&sort=time` 读取已保存记录，支持来源过滤及 `time`、`relevance`、`hot` 排序。热度是可解释的相关性/72 小时新鲜度估算，不代表平台阅读或互动量。

本地默认 SQLite 位于 `backend/data/stock_intel.db`，可用 `STOCK_INTEL_DB_PATH` 改路径。CloudRun 使用 CloudBase PG 持久化，迁移文件位于 `cloudbase/migrations/`；稳定来源指纹 `content_hash` 和按清洗文本计算的 `text_hash` 共同幂等去重。容器本地磁盘不作为持久数据存储。PG 服务密钥仅通过 CloudRun 环境变量 `CLOUDBASE_APIKEY` 注入。Tavily 搜索为可选源，需后端配置 `TAVILY_API_KEY`；当前实时搜索由东方财富 API 提供。

GitHub Actions 工作流 `.github/workflows/intel-scheduled.yml` 每 10 分钟以 HMAC 签名请求 CloudRun；CloudRun watchlist 为 600519，三个来源均启用。所需密钥已分别写入 CloudRun 环境变量和 GitHub Actions Secrets。页面 `/api/v1/intel/status` 显示启用状态与最近运行结果。

阶段二线上验收使用 600519 实际抓取公告、财经新闻和搜索发现各 10 条；首次写入 30 条，后续重复抓取新增 0 条、跳过 30 条。CloudBase PG 读取、双键去重、Asia/Shanghai 发布时间断言、CloudRun 部署与 GitHub Actions 定时工作流均已验证，工作流每 10 分钟运行并通过手动触发测试。17 项后端测试通过。截图：[东方财富新闻清洗稿](artifacts/phase2-600519-clean.png)，[原始文本](artifacts/phase2-600519-raw.png)。本地验收运行 `cd backend && python -m unittest discover -s tests -v` 与 `cd frontend && npm run build`；[定时任务运行记录](https://github.com/Mumufei/pulse-stock/actions/runs/48059139982)。

## 后续云部署配置

项目部署在腾讯云 CloudBase CloudRun：根目录 `cloudbaserc.json` 固定环境 ID 与服务名，`Dockerfile` 将 React/Vite 静态页面和 FastAPI API 打包到同一个容器，监听 9000 端口。页面和 API 使用同一域名，不需要额外配置 CORS 域名。实例采用按请求扩缩（最小实例数 0），空闲时可能缩容，首次访问有冷启动延时。

`backend/render.yaml` 与 `frontend/vercel.json` 仍保留为备选托管平台配置。

## 交付状态

- 本地访问：<http://127.0.0.1:8000>（运行服务时可用）
- 本地 API 文档：<http://127.0.0.1:8000/docs>
- GitHub 仓库：[Mumufei/pulse-stock](https://github.com/Mumufei/pulse-stock)
- CloudBase 在线访问：<https://pulse-stock-357917-13-1258728681.sh.run.tcloudbase.com>
- CloudBase API 文档：<https://pulse-stock-357917-13-1258728681.sh.run.tcloudbase.com/docs>
- 阶段二一页报告：[`doc/phase2_final_report.pdf`](doc/phase2_final_report.pdf)，XeLaTeX 源文件为 [`doc/phase2_final_report.tex`](doc/phase2_final_report.tex)；课程字体资源位于 `doc/report_assets/`
- 阶段二代码与证据包：[`artifacts/phase2-delivery.zip`](artifacts/phase2-delivery.zip)；线上原始/清洗截图见 [`artifacts/`](artifacts/)
- GitHub Actions 十分钟任务：[运行记录](https://github.com/Mumufei/pulse-stock/actions/runs/48059139982)
