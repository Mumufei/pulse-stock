# Pulse 股票行情看板

一个 Mock-first 的前后端分离行情演示项目：React + Vite 前端调用 FastAPI，输入股票代码后并行获取报价和历史 OHLCV，并展示暗黑行情页。当前行情为演示数据，不构成投资建议。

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

- `GET /api/v1/health`
- `GET /api/v1/stocks/search?q=AAPL`
- `GET /api/v1/stocks/{symbol}/quote`
- `GET /api/v1/stocks/{symbol}/history?range=1M`（周期：1D、5D、1M、1Y）

## 后续云部署配置

项目部署在腾讯云 CloudBase CloudRun：根目录 `cloudbaserc.json` 固定环境 ID 与服务名，`Dockerfile` 将 React/Vite 静态页面和 FastAPI API 打包到同一个容器，监听 9000 端口。页面和 API 使用同一域名，不需要额外配置 CORS 域名。实例采用按请求扩缩（最小实例数 0），空闲时可能缩容，首次访问有冷启动延时。

`backend/render.yaml` 与 `frontend/vercel.json` 仍保留为备选托管平台配置。

## 交付状态

- 本地访问：<http://127.0.0.1:8000>（运行服务时可用）
- 本地 API 文档：<http://127.0.0.1:8000/docs>
- GitHub 仓库：[Mumufei/pulse-stock](https://github.com/Mumufei/pulse-stock)
- CloudBase 在线访问：<https://pulse-stock-357917-13-1258728681.sh.run.tcloudbase.com>
- CloudBase API 文档：<https://pulse-stock-357917-13-1258728681.sh.run.tcloudbase.com/docs>
- 模板格式一页报告：[`doc/phase1_final_report.pdf`](doc/phase1_final_report.pdf)，XeLaTeX 源文件为 [`doc/phase1_final_report.tex`](doc/phase1_final_report.tex)；字体资源位于 `doc/report_assets/`
