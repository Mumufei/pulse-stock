import React, { useEffect, useRef, useState } from 'react'
import { ExternalLink, FileText, Newspaper, RefreshCw } from 'lucide-react'
import { api } from '../api'
import { fmtDateTime } from '../format'

const ALL_SOURCES = [
  ['cninfo', '巨潮公告'],
  ['eastmoney_news', '财经新闻'],
  ['eastmoney_search', '东方财富搜索'],
  ['tavily', 'Tavily 搜索 API'],
]

export default function IntelPanel() {
  const [query, setQuery] = useState('600519')
  const [items, setItems] = useState([])
  const [selectedUrl, setSelectedUrl] = useState('')
  const [view, setView] = useState('clean')
  const [busy, setBusy] = useState(false)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')
  const [stats, setStats] = useState(null)
  const [sourceFilter, setSourceFilter] = useState('all')
  const [sort, setSort] = useState('time')
  const [sources, setSources] = useState(['cninfo', 'eastmoney_news', 'eastmoney_search'])
  const [schedule, setSchedule] = useState(null)
  const didMount = useRef(false)

  const loadIntel = async target => {
    setLoading(true)
    setError('')
    try {
      const response = await api.intel(target, { source: sourceFilter, sort })
      setItems(response.items || [])
      setQuery(response.stock_code)
      setSelectedUrl(current => (response.items?.some(item => item.url === current) ? current : response.items?.[0]?.url || ''))
    } catch (err) {
      setError(err.message || '情报列表读取失败')
    } finally {
      setLoading(false)
    }
  }

  useEffect(() => {
    loadIntel('600519')
    api.intelStatus().then(setSchedule).catch(() => {})
    const timer = setInterval(() => api.intelStatus().then(setSchedule).catch(() => {}), 60000)
    return () => clearInterval(timer)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])

  useEffect(() => {
    if (!didMount.current) {
      didMount.current = true
      return
    }
    loadIntel(query)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [sourceFilter, sort])

  const fetchIntel = async event => {
    event?.preventDefault()
    if (!query.trim()) return
    setBusy(true)
    setError('')
    setStats(null)
    try {
      const result = await api.fetchIntel(query, 10, sources)
      setQuery(result.stock_code)
      setStats(result)
      const sourceErrors = Object.entries(result.sources || {}).filter(([, value]) => value.failed)
      if (sourceErrors.length) setError(sourceErrors.map(([name, value]) => `${name}: ${value.error}`).join('；'))
      await loadIntel(result.stock_code)
      api.intelStatus().then(setSchedule).catch(() => {})
    } catch (err) {
      setError(err.message || '公告抓取失败')
    } finally {
      setBusy(false)
    }
  }

  const toggleSource = source =>
    setSources(current => (current.includes(source) ? current.filter(value => value !== source) : [...current, source]))

  const selected = items.find(item => item.url === selectedUrl) || items[0]

  return (
    <section className="intel-page">
      <div className="panel intel-hero">
        <div>
          <span className="eyebrow">OFF-MARKET INTELLIGENCE · PHASE 2</span>
          <h1>场外情报</h1>
          <p>巨潮资讯公告 · 东方财富新闻与搜索 · 原文/清洗对照 · 结构化持久化</p>
        </div>
        <div className="intel-count">
          <span>{items.length} 条</span>
          <small>{schedule?.enabled ? '10 分钟自动更新已配置' : '自动更新待配置'}</small>
          <small>{schedule?.last_run?.completed_at ? `最近完成 ${fmtDateTime(schedule.last_run.completed_at)}` : '暂无自动任务记录'}</small>
        </div>
      </div>

      <div className="panel intel-main">
        <form className="intel-search" onSubmit={fetchIntel}>
          <label htmlFor="intel-query">股票代码或名称</label>
          <input
            id="intel-query"
            value={query}
            onChange={event => setQuery(event.target.value)}
            placeholder="例如 600519 / 贵州茅台"
          />
          <button type="submit" disabled={busy}>{busy ? '正在抓取…' : '立即抓取'}</button>
        </form>

        <div className="intel-controls">
          <div className="intel-source-select">
            {ALL_SOURCES.map(([key, label]) => (
              <label key={key}>
                <input type="checkbox" checked={sources.includes(key)} onChange={() => toggleSource(key)} />
                {label}
              </label>
            ))}
          </div>
          <label className="intel-select-label">
            来源
            <select value={sourceFilter} onChange={event => setSourceFilter(event.target.value)}>
              <option value="all">全部</option>
              <option value="cninfo">巨潮公告</option>
              <option value="eastmoney_news">财经新闻</option>
              <option value="eastmoney_search">东方财富搜索</option>
              <option value="tavily">Tavily 搜索</option>
            </select>
          </label>
          <label className="intel-select-label">
            排序
            <select value={sort} onChange={event => setSort(event.target.value)}>
              <option value="time">按时间</option>
              <option value="relevance">按相关性</option>
              <option value="hot">按热度估算</option>
            </select>
          </label>
        </div>

        {stats && (
          <div className="intel-stats">
            本次抓回 <b>{stats.fetched}</b> 条 · 新增 <b>{stats.inserted}</b> 条 · 去重跳过 <b>{stats.skipped}</b> 条
            {Object.entries(stats.sources || {}).map(([key, value]) =>
              value.failed ? <span className="source-failure" key={key}> · {value.name}暂不可用</span> : null,
            )}
          </div>
        )}
        {error && <div className="intel-error">{error}</div>}

        <div className="intel-reader">
          <div className="intel-list">
            {loading && !items.length ? (
              <div className="intel-empty"><RefreshCw size={16} className="spin" /><span>正在读取情报…</span></div>
            ) : items.length ? (
              items.map(item => (
                <button
                  className={`intel-item ${selected?.url === item.url ? 'active' : ''}`}
                  key={item.content_hash}
                  onClick={() => setSelectedUrl(item.url)}
                >
                  <span className="intel-item-title">{item.title}</span>
                  <span className="intel-item-meta">
                    {item.stock_code} · {item.source_type} · {item.published_at ? fmtDateTime(item.published_at) : '时间未知'}
                  </span>
                  <span className="intel-score">
                    相关 {Math.round((item.relevance_score || 0) * 100)} · 热度估算 {Math.round((item.heat_score || 0) * 100)}
                  </span>
                </button>
              ))
            ) : (
              <div className="intel-empty"><Newspaper size={18} /><span>尚无场外情报。输入股票代码并抓取公告、财经新闻和热点搜索。</span></div>
            )}
          </div>
          {selected && (
            <article className="intel-body">
              <header>
                <div>
                  <span className="eyebrow">{selected.source}</span>
                  <h3>{selected.title}</h3>
                  <p>
                    {selected.stock_name} · {selected.published_at ? fmtDateTime(selected.published_at) : '时间未知'} ·{' '}
                    {selected.content_kind === 'full_text' ? '原文全文' : selected.content_kind === 'summary' ? '来源摘要' : '搜索摘要'}
                  </p>
                </div>
                <a href={selected.url} target="_blank" rel="noreferrer" aria-label="打开来源原文"><ExternalLink size={15} /></a>
              </header>
              <div className="intel-body-actions">
                <div className="intel-tabs">
                  <button type="button" className={view === 'clean' ? 'selected' : ''} onClick={() => setView('clean')}>清洗后</button>
                  <button type="button" className={view === 'raw' ? 'selected' : ''} onClick={() => setView('raw')}>原始原文</button>
                </div>
                {selected.original_pdf_url && (
                  <a href={selected.original_pdf_url} target="_blank" rel="noreferrer">PDF 原件 <ExternalLink size={12} /></a>
                )}
              </div>
              <pre className="intel-text">{view === 'raw' ? selected.raw_content : selected.clean_content}</pre>
            </article>
          )}
        </div>

        <p className="panel-note">
          “热度”由系统依据相关性与 72 小时指数衰减估算，不代表平台阅读量或评论量。Tavily 搜索需服务端配置 TAVILY_API_KEY；
          定时更新由 GitHub Actions 每 10 分钟触发。阶段二情报接口与持久化逻辑保持不变，下一阶段将与盘面数据做时间对齐融合。
        </p>
      </div>
      <div className="intel-caption"><FileText size={13} /> 阶段二能力保留：真实场外文本源、清洗、去重与持久化</div>
    </section>
  )
}
