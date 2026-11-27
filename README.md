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

仓库保留 `backend/render.yaml` 和 `frontend/vercel.json` 作为后续部署配置；当前阶段只完成本机部署，尚未发布至云平台。

## 交付状态

- 本地访问：<http://127.0.0.1:8000>（运行服务时可用）
- 本地 API 文档：<http://127.0.0.1:8000/docs>
- GitHub 仓库与云端访问：后续阶段处理
- 一页报告：[`doc/phase1_report.pdf`](doc/phase1_report.pdf)，源文件为 [`doc/phase1_report.tex`](doc/phase1_report.tex)
