# Pulse 股票行情看板

一个 Mock-first 的前后端分离行情演示项目：React + Vite 前端调用 FastAPI，输入股票代码后并行获取报价和历史 OHLCV，并展示暗黑行情页。当前行情为演示数据，不构成投资建议。

## 本地运行

需要 Node.js 18+ 与 Python 3.10+。分别在两个终端启动：

```bash
cd backend
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```

```bash
cd frontend
npm install
npm run dev
```

访问 <http://localhost:5173>。FastAPI 文档位于 <http://localhost:8000/docs>。Vite 开发服务器将 `/api` 转发到本机后端。内置 SZ399001、SH000001、AAPL、NVDA、TSLA、00700.HK；未收录的代码也会生成稳定的 Mock 行情。

## API

- `GET /api/v1/health`
- `GET /api/v1/stocks/search?q=AAPL`
- `GET /api/v1/stocks/{symbol}/quote`
- `GET /api/v1/stocks/{symbol}/history?range=1M`（周期：1D、5D、1M、1Y）

## 部署

仓库含 `backend/render.yaml` 和 `frontend/vercel.json`。Render 使用 Blueprint 部署 FastAPI；Vercel 项目根目录设为 `frontend`，构建命令 `npm run build`，输出目录 `dist`，并将 `VITE_API_BASE_URL` 设为 Render 后端 URL（不要带末尾斜杠）。后端 `CORS_ORIGINS` 设为 Vercel 前端域名。部署后用 `/api/v1/health` 检查后端，再从页面搜索 AAPL 验证跨域请求。

## 交付状态

- 代码仓库：本地仓库（尚未关联远端）
- 在线访问：尚未部署
- 一页报告：[`doc/phase1_report.tex`](doc/phase1_report.tex)
