import React, { useEffect, useState } from 'react'
import { ExternalLink, FileText, Newspaper, RefreshCw } from 'lucide-react'
import { api } from '../../lib/api'
import { useAsync } from '../../hooks/useAsync'
import { useSymbol } from '../../context/SymbolContext'
import PageHeader from '../../components/PageHeader'
import { Panel } from '../../components/Panel'
import { Badge, Button, Segmented } from '../../components/ui'
import { EmptyBlock, ErrorBlock, LoadingBlock } from '../../components/StateBlock'
import { fmtDateTime } from '../../lib/format'

const ALL_SOURCES = [
  ['cninfo', '巨潮公告'],
  ['eastmoney_news', '财经新闻'],
  ['eastmoney_search', '东方财富搜索'],
  ['tavily', 'Tavily 搜索 API'],
]
const SOURCE_FILTERS = [
  ['all', '全部'],
  ['cninfo', '巨潮公告'],
  ['eastmoney_news', '财经新闻'],
  ['eastmoney_search', '东方财富搜索'],
  ['tavily', 'Tavily 搜索'],
]
const SORTS = [
  ['time', '按时间'],
  ['relevance', '按相关性'],
  ['hot', '按热度估算'],
]

export default function IntelView() {
  const { symbol, selectSymbol } = useSymbol()
  const [query, setQuery] = useState(symbol)
  const [sourceFilter, setSourceFilter] = useState('all')
  const [sort, setSort] = useState('time')
  const [sources, setSources] = useState(['cninfo', 'eastmoney_news', 'eastmoney_search'])
  const [selectedUrl, setSelectedUrl] = useState('')
  const [reader, setReader] = useState('clean')
  const [busy, setBusy] = useState(false)
  const [stats, setStats] = useState(null)
  const [fetchError, setFetchError] = useState(null)

  // The view always shows the globally selected stock.
  useEffect(() => {
    setQuery(symbol)
  }, [symbol])

  const intel = useAsync(({ signal }) => api.intel(symbol, { source: sourceFilter, sort, signal }), [symbol, sourceFilter, sort], {
    cacheKey: `intel:${symbol}:${sourceFilter}:${sort}`,
  })
  const schedule = useAsync(({ signal }) => api.intelStatus({ signal }), [], {
    cacheKey: 'intel:status',
    refreshMs: 60000,
  })

  const items = intel.data?.items || []
  useEffect(() => {
    setSelectedUrl(current => (items.some(item => item.url === current) ? current : items[0]?.url || ''))
  }, [items])
  const selected = items.find(item => item.url === selectedUrl) || items[0]

  const toggleSource = source =>
    setSources(current => (current.includes(source) ? current.filter(value => value !== source) : [...current, source]))

  const fetchIntel = async event => {
    event?.preventDefault()
    const target = query.trim()
    if (!target) return
    setBusy(true)
    setFetchError(null)
    setStats(null)
    try {
      const result = await api.fetchIntel(target, 10, sources)
      setStats(result)
      const failed = Object.entries(result.sources || {}).filter(([, value]) => value.failed)
      if (failed.length) setFetchError(failed.map(([name, value]) => `${name}: ${value.error}`).join('；'))
      if (result.stock_code) {
        setQuery(result.stock_code)
        await selectSymbol(result.stock_code)
        intel.reload()
      }
      schedule.reload()
    } catch (error) {
      setFetchError(error)
    } finally {
      setBusy(false)
    }
  }

  return (
    <div className="page intel-page">
      <PageHeader
        kicker="场外情报 · 阶段二"
        title="场外情报"
        subtitle="巨潮资讯公告 · 东方财富新闻与搜索 · 原文/清洗对照 · 结构化持久化"
        badges={
          <>
            <Badge>{items.length} 条</Badge>
            <Badge tone={schedule.data?.enabled ? 'ok' : undefined}>
              {schedule.data?.enabled ? '10 分钟自动更新已配置' : '自动更新待配置'}
            </Badge>
            <Badge>
              {schedule.data?.last_run?.completed_at
                ? `最近完成 ${fmtDateTime(schedule.data.last_run.completed_at)}`
                : '暂无自动任务记录'}
            </Badge>
          </>
        }
      />

      <Panel className="intel-panel">
        <form className="intel-toolbar" onSubmit={fetchIntel}>
          <label className="field intel-query">
            <span>股票代码或名称</span>
            <input
              value={query}
              onChange={event => setQuery(event.target.value)}
              placeholder="例如 600519 / 贵州茅台"
            />
          </label>
          <Button type="submit" variant="primary" icon={RefreshCw} className={busy ? 'is-busy' : ''} disabled={busy}>
            {busy ? '正在抓取…' : '立即抓取'}
          </Button>
          <fieldset className="intel-sources">
            <legend>抓取来源</legend>
            {ALL_SOURCES.map(([key, label]) => (
              <label className="chip-check" key={key}>
                <input type="checkbox" checked={sources.includes(key)} onChange={() => toggleSource(key)} />
                <span>{label}</span>
              </label>
            ))}
          </fieldset>
          <label className="field">
            <span>来源</span>
            <select value={sourceFilter} onChange={event => setSourceFilter(event.target.value)}>
              {SOURCE_FILTERS.map(([value, label]) => (
                <option key={value} value={value}>
                  {label}
                </option>
              ))}
            </select>
          </label>
          <label className="field">
            <span>排序</span>
            <select value={sort} onChange={event => setSort(event.target.value)}>
              {SORTS.map(([value, label]) => (
                <option key={value} value={value}>
                  {label}
                </option>
              ))}
            </select>
          </label>
        </form>

        {stats && (
          <div className="intel-stats">
            本次抓回 <b>{stats.fetched}</b> 条 · 新增 <b>{stats.inserted}</b> 条 · 去重跳过 <b>{stats.skipped}</b> 条
            {Object.entries(stats.sources || {}).map(([key, value]) =>
              value.failed ? (
                <span className="intel-stats-fail" key={key}>
                  {' '}
                  · {value.name}暂不可用
                </span>
              ) : null,
            )}
          </div>
        )}
        <ErrorBlock error={fetchError || intel.error} onRetry={intel.reload} />

        <div className="intel-reader" data-ready={!intel.loading && !intel.error ? 'intel' : undefined}>
          <div className="intel-list" role="listbox" aria-label="情报列表">
            {intel.loading && !items.length ? (
              <LoadingBlock rows={5} text="正在读取情报…" />
            ) : items.length ? (
              items.map(item => (
                <button
                  key={item.content_hash}
                  type="button"
                  role="option"
                  aria-selected={selected?.url === item.url}
                  className={`intel-item${selected?.url === item.url ? ' is-active' : ''}`}
                  onClick={() => setSelectedUrl(item.url)}
                >
                  <span className="intel-item-title">{item.title}</span>
                  <span className="intel-item-meta">
                    {item.stock_code} · {item.source_type} · {item.published_at ? fmtDateTime(item.published_at) : '时间未知'}
                  </span>
                  <span className="intel-item-score">
                    相关 {Math.round((item.relevance_score || 0) * 100)} · 热度估算 {Math.round((item.heat_score || 0) * 100)}
                  </span>
                </button>
              ))
            ) : (
              <EmptyBlock icon={Newspaper}>尚无场外情报。输入股票代码并抓取公告、财经新闻和热点搜索。</EmptyBlock>
            )}
          </div>

          {selected && (
            <article className="intel-body">
              <header className="intel-body-head">
                <div>
                  <span className="kicker">{selected.source}</span>
                  <h3>{selected.title}</h3>
                  <p>
                    {selected.stock_name} · {selected.published_at ? fmtDateTime(selected.published_at) : '时间未知'} ·{' '}
                    {selected.content_kind === 'full_text'
                      ? '原文全文'
                      : selected.content_kind === 'summary'
                        ? '来源摘要'
                        : '搜索摘要'}
                  </p>
                </div>
                <a
                  href={selected.url}
                  target="_blank"
                  rel="noreferrer"
                  aria-label="打开来源原文"
                  className="btn btn-ghost btn-icon"
                >
                  <ExternalLink size={15} />
                </a>
              </header>
              <div className="intel-body-actions">
                <Segmented tabs options={[['clean', '清洗后'], ['raw', '原始原文']]} value={reader} onChange={setReader} label="正文版本" />
                {selected.original_pdf_url && (
                  <a href={selected.original_pdf_url} target="_blank" rel="noreferrer" className="intel-pdf">
                    PDF 原件 <ExternalLink size={12} />
                  </a>
                )}
              </div>
              <pre className="intel-text">{reader === 'raw' ? selected.raw_content : selected.clean_content}</pre>
            </article>
          )}
        </div>

        <footer className="panel-foot">
          “热度”由系统依据相关性与 72 小时指数衰减估算，不代表平台阅读量或评论量。Tavily 搜索需服务端配置
          TAVILY_API_KEY；定时更新由 GitHub Actions 每 10 分钟触发。阶段二情报接口与持久化逻辑保持不变，下一阶段将与盘面数据做时间对齐融合。
        </footer>
      </Panel>

      <p className="intel-caption">
        <FileText size={13} /> 阶段二能力保留：真实场外文本源、清洗、去重与持久化
      </p>
    </div>
  )
}
