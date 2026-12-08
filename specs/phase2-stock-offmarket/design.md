# 阶段二设计：A 股场外信息聚合

## 1. 架构

```text
React 页面
  ├─ POST /api/v1/intel/fetch       手动抓取公告、新闻及搜索发现
  ├─ GET  /api/v1/intel              列表、筛选、排序
  └─ POST /api/v1/intel/scheduled    定时增量抓取（HMAC 验证）
                 │
FastAPI 服务
  ├─ CNINFO 适配器：公告索引 + PDF 原件下载 + pypdf 正文抽取
  ├─ Eastmoney 新闻适配器：公开 JSONP 搜索接口，摘要/原文类型明确标注
  ├─ Eastmoney 搜索适配器：实时新闻/研报检索结果
  ├─ 清洗、规范化、去重指纹、相关性/热度估分
  └─ IntelStore：开发环境 SQLite；CloudRun 环境 CloudBase PG REST
                 │
CloudBase PostgreSQL（持久化）

GitHub Actions schedule（*/10 * * * *） ──HMAC──> 定时抓取接口
```

## 2. 来源与适配器

- **巨潮资讯 CNINFO 公告**：以股票代码/名称查询公告列表；用 `adjunctUrl` 下载 PDF 并通过 `pypdf` 抽取完整正文。保存 CNINFO 公告详情 URL 和 PDF URL。错误、加密 PDF 或无可抽文本时保留元数据并报告源记录不可读，不伪造正文。
- **东方财富新闻**：沿用已实测的 `search-api-web.eastmoney.com/search/jsonp`，用股票代码/名称搜索新闻。返回的 `content` 作为 `summary` 保存，`content_kind=summary`，不声称是全文。
- **搜索发现**：由独立 EastmoneySearchAdapter 调同一公开新闻检索 API，扩大关键词（公司名+公告/研报/业绩/风险等），保存搜索发现时间和原始结果 URL；搜索片段标记为 `search_snippet`。这样阶段二不依赖外部付费搜索 Key，后续可加 Bocha/Tavily 插件。

每个 adapter 统一返回 `IntelItem`，包括代码、名称、source、标题、原文/摘要、正文类型、链接、发布时间、来源唯一键和可选热度元数据。各源设置 15 秒请求超时、并发不超过 3、有限重试；来源失败局部记录，不中断其余来源。

## 3. 清洗、指纹和排序

- HTML 解析优先使用 BeautifulSoup；公告 PDF 抽取文本不做 HTML 清洗。
- 保留 `raw_content` 原始响应文本，生成 `clean_content`：去标签/脚本、HTML 实体解码、空白折叠、来源噪声模板移除。
- 指纹为 SHA-256(`stock_code|source|canonical_url_or_title|published_date`)；PG 唯一约束 `content_hash` 负责并发幂等，SQLite 本地使用同一约束。
- 相关性分数是可解释估分：代码命中、名称命中、标题命中权重相加并归一化。
- 热度估分不伪造阅读/评论数：以时效性和相关性组合，字段和 UI 显示为“系统估算”；若来源以后提供真实互动量，再单独保存真实字段。
- 排序支持时间倒序、相关性分数、估算热度分数；过滤支持 source/source_type。

## 4. 持久化与接口

CloudBase 环境已有共享型 PostgreSQL。新增 `public.stock_intel` 表，通过带专用服务端 API Key 的 CloudBase PG REST API 存取；Key 只在 CloudRun `CLOUDBASE_APIKEY` 环境变量，禁止进入前端、Git、日志或响应。每个服务一把可单独吊销的 Key。开发和测试默认 SQLite，`INTEL_STORE=sqlite|cloudbase_pg` 显式选后端；线上选 PG。

核心字段：`id`, `stock_code`, `stock_name`, `source`, `source_type`, `title`, `raw_content`, `clean_content`, `content_kind`, `url`, `original_pdf_url`, `published_at`, `fetched_at`, `content_hash`, `relevance_score`, `heat_score`, `source_metadata`。

- `POST /api/v1/intel/fetch`：body `{query, limit, sources[]}`；返回每源 fetched/inserted/skipped/failed 和记录。
- `GET /api/v1/intel`：`query`, `source`, `sort=time|relevance|hot`, `limit`, `offset`。
- `POST /api/v1/intel/scheduled`：仅接收带时间戳和 HMAC-SHA256 签名的定时请求；读取 `INTEL_WATCHLIST`，默认只抓增量元数据，不执行宽泛全网搜索。

## 5. 定时任务

当前 CloudBase 环境函数底座为 CBF，官方能力说明当前不支持 timer trigger；CloudRun 最小实例为 0 时进程内 APScheduler 不可靠。因此采用仓库内 GitHub Actions cron，每 10 分钟调用 HMAC 保护的 CloudRun 定时接口。HMAC secret 同时配置为 GitHub Actions secret 和 CloudRun 环境变量；定时 workflow 不包含 CloudBase API Key。配置失败时人工抓取仍可用。GitHub schedule 可能排队延迟，UI 显示最近完成时间并提供手动刷新。

## 6. 安全、失败处理与测试

- HMAC 使用恒定时间比较；拒绝过期时间戳；日志只记录来源、状态、数量和 request id，不记录密钥/完整 headers。
- 搜索词长度、查询条数、并发和每 IP 手动抓取间隔有限制。
- 外来 HTML 和搜索摘要均以纯文本节点渲染，不使用 `innerHTML`。
- 单测覆盖规范化、PDF 正文快照、清洗、指纹幂等、排序、HMAC；接口测试覆盖单源失败和缺 Key 状态。
- 本地 E2E：输入 `600519` → 抓取 → 新增/跳过统计 → 原始/清洗文本切换 → 原文链接。
- 云端 E2E：迁移后写 PG、读回、重复写冲突跳过、重启后读回；定时请求无效签名 401，有效签名成功。
