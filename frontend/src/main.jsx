import React, { useCallback, useEffect, useMemo, useState } from 'react'
import { createRoot } from 'react-dom/client'
import { Activity, ArrowDownRight, ArrowUpRight, Check, ChevronDown, Command, ExternalLink, FileText, Search, TrendingUp, Wifi, WifiOff } from 'lucide-react'
import { api } from './api'
import './style.css'

const PERIODS = ['1D', '5D', '1M', '1Y']
const fmt = (n, digits = 2) => Number(n).toLocaleString('en-US', { minimumFractionDigits: digits, maximumFractionDigits: digits })

function Chart({ points, positive, candleMode, onToggle }) {
  const [hover, setHover] = useState(null)
  const series = useMemo(() => {
    if (!points?.length) return []
    const values = points.map(p => p.close)
    const min = Math.min(...points.map(p => p.low)); const max = Math.max(...points.map(p => p.high))
    const pad = (max - min) * .08 || 1
    const y = value => 276 - ((value - (min - pad)) / (max - min + 2 * pad)) * 244
    const x = i => 24 + i * 952 / Math.max(1, points.length - 1)
    return points.map((p, i) => ({ ...p, x: x(i), y: y(p.close), highY: y(p.high), lowY: y(p.low), openY: y(p.open) }))
  }, [points])
  const path = series.map((p, i) => `${i ? 'L' : 'M'} ${p.x} ${p.y}`).join(' ')
  const area = `${path} L ${series.at(-1)?.x || 0} 300 L ${series[0]?.x || 0} 300 Z`
  const color = positive ? 'var(--up)' : 'var(--down)'
  return <div className="chart-wrap">
    <div className="chart-topline"><div className="chart-legend"><span className="legend-line" style={{ background: color }} />收盘价 <span className="legend-muted">· Mock 行情</span></div><button className="chart-toggle" onClick={onToggle}>{candleMode ? '蜡烛图' : '面积线'} <ChevronDown size={13}/></button></div>
    <div className="chart-canvas" onMouseLeave={() => setHover(null)}>
      <svg viewBox="0 0 1000 320" preserveAspectRatio="none" role="img" aria-label="股票历史行情图">
        <defs><linearGradient id="fill" x1="0" x2="0" y1="0" y2="1"><stop offset="0%" stopColor={color} stopOpacity=".23"/><stop offset="100%" stopColor={color} stopOpacity="0"/></linearGradient></defs>
        {[52, 112, 172, 232, 292].map(y => <line key={y} x1="24" x2="980" y1={y} y2={y} className="grid-line"/>)}
        {[24, 264, 503, 742, 980].map(x => <line key={x} x1={x} x2={x} y1="28" y2="300" className="grid-line vertical"/>)}
        {!candleMode && <><path d={area} fill="url(#fill)"/><path d={path} fill="none" stroke={color} strokeWidth="2.2" vectorEffect="non-scaling-stroke"/></>}
        {candleMode && series.map((p, i) => { const up = p.close >= p.open; const c = up ? 'var(--up)' : 'var(--down)'; return <g key={i} stroke={c} fill={c}><line x1={p.x} x2={p.x} y1={p.highY} y2={p.lowY} strokeWidth="1" vectorEffect="non-scaling-stroke"/><rect x={p.x - 2.8} y={Math.min(p.y,p.openY)} width="5.6" height={Math.max(2,Math.abs(p.y-p.openY))} opacity=".86"/></g> })}
        {series.map((p,i) => <rect key={i} x={p.x-2} y={300-(p.volume/Math.max(...series.map(v=>v.volume)))*30} width="4" height={(p.volume/Math.max(...series.map(v=>v.volume)))*30} fill={p.close>=p.open?'var(--up)':'var(--down)'} opacity=".36"/>)}
        {hover && <><line x1={hover.x} x2={hover.x} y1="20" y2="300" className="crosshair"/><circle cx={hover.x} cy={hover.y} r="4" fill={color} stroke="#000" strokeWidth="2"/></>}
        <rect x="24" y="20" width="956" height="280" fill="transparent" onMouseMove={e => {const box=e.currentTarget.ownerSVGElement.getBoundingClientRect(); const x=(e.clientX-box.left)/box.width*1000; const p=series.reduce((a,b)=>Math.abs(b.x-x)<Math.abs(a.x-x)?b:a,series[0]); setHover(p)}}/>
      </svg>
      {hover && <div className="chart-tooltip" style={{ left: `${Math.min(76,Math.max(4,hover.x/10))}%` }}><strong>{fmt(hover.close)}</strong><span>{new Date(hover.time).toLocaleDateString('zh-CN')}</span></div>}
    </div>
    <div className="chart-axis"><span>{points?.[0] ? new Date(points[0].time).toLocaleDateString('zh-CN') : '—'}</span><span>成交量</span><span>{points?.at(-1) ? new Date(points.at(-1).time).toLocaleDateString('zh-CN') : '—'}</span></div>
  </div>
}

function App() {
  const [symbol, setSymbol] = useState('SZ399001')
  const [input, setInput] = useState('SZ399001')
  const [quote, setQuote] = useState(null)
  const [history, setHistory] = useState(null)
  const [period, setPeriod] = useState('1M')
  const [suggestions, setSuggestions] = useState([])
  const [status, setStatus] = useState('connecting')
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')
  const [candleMode, setCandleMode] = useState(false)
  const [redUp, setRedUp] = useState(true)
  const [intelQuery, setIntelQuery] = useState('600519')
  const [intelItems, setIntelItems] = useState([])
  const [selectedIntelUrl, setSelectedIntelUrl] = useState('')
  const [intelView, setIntelView] = useState('clean')
  const [intelBusy, setIntelBusy] = useState(false)
  const [intelError, setIntelError] = useState('')
  const [intelStats, setIntelStats] = useState(null)
  const [intelSourceFilter, setIntelSourceFilter] = useState('all')
  const [intelSort, setIntelSort] = useState('time')
  const [intelSources, setIntelSources] = useState(['cninfo', 'eastmoney_news', 'eastmoney_search'])
  const [intelScheduleStatus, setIntelScheduleStatus] = useState(null)

  const load = useCallback(async (nextSymbol = symbol, nextPeriod = period) => {
    const code = nextSymbol.trim().toUpperCase()
    if (!code) return
    setLoading(true); setError(''); setSuggestions([])
    try {
      const [q, h] = await Promise.all([api.quote(code), api.history(code, nextPeriod)])
      setQuote(q); setHistory(h); setSymbol(q.symbol); setInput(q.symbol); setStatus('online')
    } catch (e) { setStatus('offline'); setError(e.message || '行情服务暂时不可用') }
    finally { setLoading(false) }
  }, [symbol, period])

  useEffect(() => { api.health().then(() => setStatus('online')).catch(() => setStatus('offline')); load('SZ399001','1M') }, [])
  useEffect(() => {
    loadIntel('600519')
    api.intelStatus().then(setIntelScheduleStatus).catch(() => {})
    const timer = setInterval(() => api.intelStatus().then(setIntelScheduleStatus).catch(() => {}), 60000)
    return () => clearInterval(timer)
  }, [])
  useEffect(() => { loadIntel(intelQuery) }, [intelSourceFilter, intelSort])
  useEffect(() => { if (quote && period !== history?.range) load(symbol, period) }, [period])
  useEffect(() => {
    if (!input.trim() || input.toUpperCase() === symbol) { setSuggestions([]); return }
    const timer = setTimeout(() => api.search(input).then(setSuggestions).catch(() => setSuggestions([])), 180)
    return () => clearTimeout(timer)
  }, [input, symbol])

  const rising = (quote?.change ?? 0) >= 0
  const signal = rising === redUp ? 'up' : 'down'
  const metrics = quote ? [
    ['今开', quote.open], ['昨收', quote.prev_close], ['最高', quote.high], ['最低', quote.low],
    ['成交量', `${(quote.volume/1e6).toFixed(2)}M`], ['成交额', `${fmt(quote.turnover)} 亿`], ['市盈率', fmt(quote.pe)], ['总市值', `${fmt(quote.market_cap)} 亿`],
  ] : []
  const doSearch = e => { e?.preventDefault(); load(input) }
  const loadIntel = async query => {
    try {
      const response = await api.intel(query, { source: intelSourceFilter, sort: intelSort })
      setIntelItems(response.items || [])
      setSelectedIntelUrl(current => response.items?.some(item => item.url === current) ? current : (response.items?.[0]?.url || ''))
    } catch (err) { setIntelError(err.message || '情报列表读取失败') }
  }
  const fetchIntel = async e => {
    e?.preventDefault()
    if (!intelQuery.trim()) return
    setIntelBusy(true); setIntelError(''); setIntelStats(null)
    try {
      const result = await api.fetchIntel(intelQuery, 10, intelSources)
      setIntelQuery(result.stock_code)
      setIntelStats(result)
      const sourceErrors = Object.entries(result.sources || {}).filter(([, value]) => value.failed)
      if (sourceErrors.length) setIntelError(sourceErrors.map(([name, value]) => `${name}: ${value.error}`).join('；'))
      await loadIntel(result.stock_code)
      api.intelStatus().then(setIntelScheduleStatus).catch(() => {})
    } catch (err) { setIntelError(err.message || '公告抓取失败') }
    finally { setIntelBusy(false) }
  }
  const toggleIntelSource = source => setIntelSources(current => current.includes(source) ? current.filter(value => value !== source) : [...current, source])
  const selectedIntel = intelItems.find(item => item.url === selectedIntelUrl) || intelItems[0]

  return <main className={`app-shell ${redUp ? '' : 'green-up'}`}>
    <header className="topbar"><a className="brand" href="#"><span className="brand-mark"><Activity size={17}/></span>pulse<span className="brand-dot">.</span></a>
      <div className="search-area"><form className="search-box" onSubmit={doSearch}><Search size={17}/><input aria-label="股票代码" value={input} onChange={e=>setInput(e.target.value)} placeholder="搜索股票代码或名称"/><kbd>↵</kbd></form>
        {!!suggestions.length && <div className="suggestions">{suggestions.map(item=><button key={item.symbol} onClick={()=>load(item.symbol)}><span><b>{item.symbol}</b><small>{item.name}</small></span><span className="suggest-market">{item.exchange}</span></button>)}</div>}
      </div>
      <button className="color-mode" onClick={()=>setRedUp(!redUp)} title="切换涨跌颜色"><span className="mode-dot"/>红涨绿跌 <span className="mode-swap">⇄</span></button>
    </header>
    <section className="market-context"><span>MARKET OVERVIEW</span><div className="connection"><i className={status==='online'?'connected':''}/>{status==='online'?'API 已连接':'连接中'} <span className="context-divider">·</span> MOCK DATA</div></section>
    {error && <div className="error-banner"><WifiOff size={15}/>{error}<button onClick={()=>load()}>重试</button></div>}
    <section className="hero">
      <div className="instrument"><div><h1>{quote?.name || '加载行情…'}</h1><div className="instrument-meta"><span>{quote?.symbol || symbol}</span><span className="meta-sep">/</span><span>{quote?.exchange || '—'}</span><span className="market-badge">{quote?.market || '—'}</span></div></div><span className="live-tag"><i/>模拟行情</span></div>
      <div className="price-row"><div className="price">{quote ? fmt(quote.price) : '——'}</div><div className={`change ${signal}`}>{signal==='up'?<ArrowUpRight size={18}/>:<ArrowDownRight size={18}/>}<span>{quote ? `${quote.change >= 0?'+':''}${fmt(quote.change)} (${quote.change_pct>=0?'+':''}${fmt(quote.change_pct)}%)` : '—'}</span></div></div>
      <p className="market-note">行情数据为演示用 Mock 数据，不构成投资建议 <span>·</span> 更新于 {quote ? new Date(quote.timestamp).toLocaleTimeString('zh-CN',{hour:'2-digit',minute:'2-digit'}) : '—'}</p>
    </section>
    <section className="chart-section"><div className="section-heading"><div><span className="eyebrow">PRICE ACTION</span><h2>价格走势</h2></div><div className="periods">{PERIODS.map(p=><button key={p} className={period===p?'selected':''} onClick={()=>setPeriod(p)}>{p}</button>)}</div></div>
      {loading && !history ? <div className="chart-loading">正在载入行情…</div> : history && <Chart points={history.points} positive={signal==='up'} candleMode={candleMode} onToggle={()=>setCandleMode(!candleMode)}/>}
      <div className="chart-foot"><span><i className="volume-dot"/>成交量</span><span>{history?.points.length || 0} 个数据点</span></div>
    </section>
    <section className="metrics-section"><div className="section-heading metric-head"><div><span className="eyebrow">KEY STATISTICS</span><h2>关键指标</h2></div><button className="expand-btn">详细数据 <ChevronDown size={14}/></button></div><div className="metrics-grid">{metrics.map(([label,value])=><div className="metric" key={label}><span>{label}</span><strong>{typeof value==='number'?fmt(value):value}</strong></div>)}</div></section>
    <section className="intel-section">
      <div className="section-heading intel-heading"><div><span className="eyebrow">OFF-MARKET INTELLIGENCE</span><h2>场外情报</h2><p>巨潮资讯公告 · 东方财富新闻与搜索 · 原文/清洗对照</p></div><div className="intel-count">{intelItems.length} 条 · {intelScheduleStatus?.enabled ? '10 分钟自动更新已配置' : '自动更新待配置'}<br/>{intelScheduleStatus?.last_run?.completed_at ? `最近完成 ${new Date(intelScheduleStatus.last_run.completed_at).toLocaleString('zh-CN')}` : '暂无自动任务记录'}</div></div>
      <form className="intel-search" onSubmit={fetchIntel}><label htmlFor="intel-query">股票代码或名称</label><input id="intel-query" value={intelQuery} onChange={e=>setIntelQuery(e.target.value)} placeholder="例如 600519 / 贵州茅台"/><button type="submit" disabled={intelBusy}>{intelBusy ? '正在抓取…' : '立即抓取'}</button></form>
      <div className="intel-controls"><div className="intel-source-select">{[['cninfo','公告'],['eastmoney_news','财经新闻'],['eastmoney_search','东方财富搜索'],['tavily','Tavily 搜索 API']].map(([key,label])=><label key={key}><input type="checkbox" checked={intelSources.includes(key)} onChange={()=>toggleIntelSource(key)}/>{label}</label>)}</div><label className="intel-select-label">来源<select value={intelSourceFilter} onChange={e=>setIntelSourceFilter(e.target.value)}><option value="all">全部</option><option value="cninfo">巨潮公告</option><option value="eastmoney_news">财经新闻</option><option value="eastmoney_search">东方财富搜索</option><option value="tavily">Tavily 搜索</option></select></label><label className="intel-select-label">排序<select value={intelSort} onChange={e=>setIntelSort(e.target.value)}><option value="time">按时间</option><option value="relevance">按相关性</option><option value="hot">按热度估算</option></select></label></div>
      {intelStats && <div className="intel-stats">本次抓回 <b>{intelStats.fetched}</b> 条 · 新增 <b>{intelStats.inserted}</b> 条 · 去重跳过 <b>{intelStats.skipped}</b> 条{Object.entries(intelStats.sources || {}).map(([key,value])=>value.failed?<span className="source-failure" key={key}> · {value.name}暂不可用</span>:null)}</div>}
      {intelError && <div className="intel-error">{intelError}</div>}
      <div className="intel-reader">
        <div className="intel-list">{intelItems.length ? intelItems.map(item=><button className={`intel-item ${selectedIntel?.url===item.url?'active':''}`} key={item.content_hash} onClick={()=>setSelectedIntelUrl(item.url)}><span className="intel-item-title">{item.title}</span><span className="intel-item-meta">{item.stock_code} · {item.source_type} · {item.published_at ? new Date(item.published_at).toLocaleString('zh-CN') : '时间未知'}</span><span className="intel-score">相关 {Math.round((item.relevance_score||0)*100)} · 热度估算 {Math.round((item.heat_score||0)*100)}</span></button>) : <div className="intel-empty"><FileText size={18}/><span>尚无场外情报。输入股票代码并抓取公告、财经新闻和热点搜索。</span></div>}</div>
        {selectedIntel && <article className="intel-body"><header><div><span className="eyebrow">{selectedIntel.source}</span><h3>{selectedIntel.title}</h3><p>{selectedIntel.stock_name} · {selectedIntel.published_at ? new Date(selectedIntel.published_at).toLocaleString('zh-CN') : '时间未知'} · {selectedIntel.content_kind === 'full_text' ? '原文全文' : selectedIntel.content_kind === 'summary' ? '来源摘要' : '搜索摘要'}</p></div><a href={selectedIntel.url} target="_blank" rel="noreferrer" aria-label="打开来源原文"><ExternalLink size={15}/></a></header>
          <div className="intel-body-actions"><div className="intel-tabs"><button type="button" className={intelView==='clean'?'selected':''} onClick={()=>setIntelView('clean')}>清洗后</button><button type="button" className={intelView==='raw'?'selected':''} onClick={()=>setIntelView('raw')}>原始原文</button></div>{selectedIntel.original_pdf_url && <a href={selectedIntel.original_pdf_url} target="_blank" rel="noreferrer">PDF 原件 <ExternalLink size={12}/></a>}</div>
          <pre className="intel-text">{intelView==='raw' ? selectedIntel.raw_content : selectedIntel.clean_content}</pre>
        </article>}
      </div>
      <div className="intel-footnote">“热度”由系统依据相关性与 72 小时指数衰减估算，不代表平台阅读量或评论量。Tavily 搜索需服务端配置 TAVILY_API_KEY；定时更新由 GitHub Actions 每 10 分钟触发，部署后需配置仓库密钥，页面显示最近完成时间。</div>
    </section>
    <section className="watchlist"><div><span className="eyebrow">QUICK ACCESS</span><h2>关注列表</h2></div><div className="watch-items">{[['SZ399001','深证成指'],['AAPL','Apple'],['NVDA','NVIDIA'],['00700.HK','腾讯控股']].map(([code,name])=><button key={code} className={symbol===code?'active':''} onClick={()=>load(code)}><span>{code}</span><small>{name}</small>{symbol===code&&<Check size={13}/>}</button>)}</div></section>
    <footer><span>© 2026 PULSE MARKET</span><span><Wifi size={12}/> API 正常 <span className="footer-dot">·</span> 演示数据</span><span>为信息而设计 <TrendingUp size={12}/></span></footer>
  </main>
}

createRoot(document.getElementById('root')).render(<React.StrictMode><App /></React.StrictMode>)
