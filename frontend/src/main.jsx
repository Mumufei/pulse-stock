import React, { useCallback, useEffect, useMemo, useState } from 'react'
import { createRoot } from 'react-dom/client'
import { Activity, ArrowDownRight, ArrowUpRight, Check, ChevronDown, Command, Search, TrendingUp, Wifi, WifiOff } from 'lucide-react'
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
    <section className="watchlist"><div><span className="eyebrow">QUICK ACCESS</span><h2>关注列表</h2></div><div className="watch-items">{[['SZ399001','深证成指'],['AAPL','Apple'],['NVDA','NVIDIA'],['00700.HK','腾讯控股']].map(([code,name])=><button key={code} className={symbol===code?'active':''} onClick={()=>load(code)}><span>{code}</span><small>{name}</small>{symbol===code&&<Check size={13}/>}</button>)}</div></section>
    <footer><span>© 2026 PULSE MARKET</span><span><Wifi size={12}/> API 正常 <span className="footer-dot">·</span> 演示数据</span><span>为信息而设计 <TrendingUp size={12}/></span></footer>
  </main>
}

createRoot(document.getElementById('root')).render(<React.StrictMode><App /></React.StrictMode>)
